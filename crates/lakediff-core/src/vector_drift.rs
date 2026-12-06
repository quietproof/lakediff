//! Streaming vector diff metrics, certified Sliced Wasserstein-2 (`sw2_64_rademacher`),
//! and cross-modal stitching drift (`arXiv:2609.22149`).

use std::collections::BTreeMap;

use arrow_array::types::Float16Type;
use arrow_array::{
    Array, ArrowPrimitiveType, BinaryArray, BinaryViewArray, FixedSizeBinaryArray,
    FixedSizeListArray, Float16Array, Float32Array, Float64Array, LargeBinaryArray, LargeListArray,
    ListArray,
};
use arrow_schema::DataType;
use serde::{Deserialize, Serialize};

use crate::drift::WelfordState;
use crate::error::{LakeDiffError, Result};

/// Number of fixed Rademacher projection directions for `sw2_64_rademacher`.
const SW2_DIRECTIONS: usize = 64;
/// Number of contiguous value cells per projection direction.
const SW2_CELLS: usize = 128;
/// Floor below which near-zero `SW2` estimates snap to `0.0`.
const SW2_ZERO_FLOOR: f64 = 1e-12;
/// Maximum warmup projections buffered for single-pass baseline edge calibration.
const SW2_CALIBRATION_CAP: usize = 4096;

/// Number of SimHash bits for cross-modal vector bucketing (`2^6 = 64` buckets).
const STITCHING_SIMHASH_BITS: usize = 6;
/// Number of vector SimHash buckets (`64`).
const STITCHING_VEC_BUCKETS: usize = 1 << STITCHING_SIMHASH_BITS;
/// Maximum number of paired low-cardinality tabular columns.
pub const STITCHING_MAX_TAB_COLS: usize = 8;
/// Maximum number of buckets per tabular column.
const STITCHING_MAX_TAB_BUCKETS: usize = 256;
/// Minimum Left `MI_corr` (in bits) required for reliable stitching drift.
const STITCHING_MIN_MI_BITS: f64 = 1e-3;

type F16 = <Float16Type as ArrowPrimitiveType>::Native;

/// Physical binary encoding for vector columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VectorEncoding {
    #[default]
    Auto,
    F16Le,
    F32Le,
    F64Le,
}

impl VectorEncoding {
    /// Byte width of one scalar element for fixed-width binary encodings (`None` for `Auto`).
    #[must_use]
    const fn elem_bytes(self) -> Option<usize> {
        match self {
            Self::Auto => None,
            Self::F16Le => Some(2),
            Self::F32Le => Some(4),
            Self::F64Le => Some(8),
        }
    }
}

/// Parsed `--vector-col` specification (`"col"`, `"col:f16le"`, `"col:f32le"`, `"col:f64le"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorSpec {
    pub column: String,
    pub encoding: VectorEncoding,
}

impl VectorSpec {
    /// Parse a `--vector-col` argument.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(LakeDiffError::InvalidContract(
                "vector column specification cannot be empty".to_owned(),
            ));
        }

        if let Some((col, enc_str)) = trimmed.rsplit_once(':') {
            let col = col.trim();
            if col.is_empty() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "vector specification `{raw}` is missing a column name"
                )));
            }
            let encoding = match enc_str.trim().to_ascii_lowercase().as_str() {
                "auto" => VectorEncoding::Auto,
                "f16le" => VectorEncoding::F16Le,
                "f32le" => VectorEncoding::F32Le,
                "f64le" => VectorEncoding::F64Le,
                other => {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "unsupported vector encoding `{other}` in `{raw}` (expected f16le, f32le, f64le, or auto)"
                    )));
                }
            };
            Ok(Self {
                column: col.to_owned(),
                encoding,
            })
        } else {
            Ok(Self {
                column: trimmed.to_owned(),
                encoding: VectorEncoding::Auto,
            })
        }
    }
}

/// Errors encountered while decoding a single vector row from an Arrow array.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum VectorRowError {
    #[error("vector dimension mismatch")]
    DimMismatch,
    #[error("vector row index {row_idx} out of bounds for length {len}")]
    OutOfBounds { row_idx: usize, len: usize },
    #[error("explicit vector encoding (f16le/f32le/f64le) is required for binary vector columns")]
    EncodingRequired,
    #[error("unsupported Arrow vector array type: {0}")]
    UnsupportedArrayType(String),
}

fn downcast_vec<T: 'static>(arr: &dyn Array) -> std::result::Result<&T, VectorRowError> {
    arr.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| VectorRowError::UnsupportedArrayType(format!("{:?}", arr.data_type())))
}

/// Decode a single row from an Arrow vector array into `Vec<f64>`.
///
/// Supports `FixedSizeList<Float16|Float32|Float64>`, `List<...>`, `LargeList<...>`,
/// and `Binary`, `LargeBinary`, `BinaryView`, `FixedSizeBinary` with `F16Le`/`F32Le`/`F64Le`.
/// Enforces `len == D * width` on every row; mismatch returns `Err(VectorRowError::DimMismatch)`.
pub fn decode_vector_row(
    array: &dyn Array,
    row_idx: usize,
    encoding: VectorEncoding,
    expected_dim: &mut Option<usize>,
) -> std::result::Result<Option<Vec<f64>>, VectorRowError> {
    if row_idx >= array.len() {
        return Err(VectorRowError::OutOfBounds {
            row_idx,
            len: array.len(),
        });
    }
    if array.is_null(row_idx) {
        return Ok(None);
    }

    match array.data_type() {
        DataType::FixedSizeList(_, _) => {
            let arr = downcast_vec::<FixedSizeListArray>(array)?;
            let values = arr.value(row_idx);
            decode_float_list_values(values.as_ref(), expected_dim).map(Some)
        }
        DataType::List(_) => {
            let arr = downcast_vec::<ListArray>(array)?;
            let values = arr.value(row_idx);
            decode_float_list_values(values.as_ref(), expected_dim).map(Some)
        }
        DataType::LargeList(_) => {
            let arr = downcast_vec::<LargeListArray>(array)?;
            let values = arr.value(row_idx);
            decode_float_list_values(values.as_ref(), expected_dim).map(Some)
        }
        DataType::Binary => {
            let arr = downcast_vec::<BinaryArray>(array)?;
            decode_binary_bytes(arr.value(row_idx), encoding, expected_dim).map(Some)
        }
        DataType::LargeBinary => {
            let arr = downcast_vec::<LargeBinaryArray>(array)?;
            decode_binary_bytes(arr.value(row_idx), encoding, expected_dim).map(Some)
        }
        DataType::BinaryView => {
            let arr = downcast_vec::<BinaryViewArray>(array)?;
            decode_binary_bytes(arr.value(row_idx), encoding, expected_dim).map(Some)
        }
        DataType::FixedSizeBinary(_) => {
            let arr = downcast_vec::<FixedSizeBinaryArray>(array)?;
            decode_binary_bytes(arr.value(row_idx), encoding, expected_dim).map(Some)
        }
        other => Err(VectorRowError::UnsupportedArrayType(format!("{other:?}"))),
    }
}

fn check_and_record_dim(
    dim: usize,
    expected_dim: &mut Option<usize>,
) -> std::result::Result<(), VectorRowError> {
    match *expected_dim {
        Some(d) if d != dim => Err(VectorRowError::DimMismatch),
        Some(_) => Ok(()),
        None => {
            *expected_dim = Some(dim);
            Ok(())
        }
    }
}

fn decode_float_list_values(
    values: &dyn Array,
    expected_dim: &mut Option<usize>,
) -> std::result::Result<Vec<f64>, VectorRowError> {
    let dim = values.len();
    check_and_record_dim(dim, expected_dim)?;

    let mut out = Vec::with_capacity(dim);
    match values.data_type() {
        DataType::Float16 => {
            let arr = downcast_vec::<Float16Array>(values)?;
            for i in 0..dim {
                if arr.is_null(i) {
                    out.push(f64::NAN);
                } else {
                    out.push(f64::from(arr.value(i)));
                }
            }
        }
        DataType::Float32 => {
            let arr = downcast_vec::<Float32Array>(values)?;
            for i in 0..dim {
                if arr.is_null(i) {
                    out.push(f64::NAN);
                } else {
                    out.push(f64::from(arr.value(i)));
                }
            }
        }
        DataType::Float64 => {
            let arr = downcast_vec::<Float64Array>(values)?;
            for i in 0..dim {
                if arr.is_null(i) {
                    out.push(f64::NAN);
                } else {
                    out.push(arr.value(i));
                }
            }
        }
        other => {
            return Err(VectorRowError::UnsupportedArrayType(format!("{other:?}")));
        }
    }
    Ok(out)
}

fn decode_binary_bytes(
    bytes: &[u8],
    encoding: VectorEncoding,
    expected_dim: &mut Option<usize>,
) -> std::result::Result<Vec<f64>, VectorRowError> {
    let width = encoding
        .elem_bytes()
        .ok_or(VectorRowError::EncodingRequired)?;
    if !bytes.len().is_multiple_of(width) {
        return Err(VectorRowError::DimMismatch);
    }
    let dim = bytes.len() / width;
    check_and_record_dim(dim, expected_dim)?;

    let mut out = Vec::with_capacity(dim);
    match encoding {
        VectorEncoding::F16Le => {
            for chunk in bytes.as_chunks::<2>().0 {
                let val = F16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f64::from(val));
            }
        }
        VectorEncoding::F32Le => {
            for chunk in bytes.as_chunks::<4>().0 {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(f64::from(val));
            }
        }
        VectorEncoding::F64Le => {
            for chunk in bytes.as_chunks::<8>().0 {
                let val = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(val);
            }
        }
        VectorEncoding::Auto => return Err(VectorRowError::EncodingRequired),
    }
    Ok(out)
}

/// Pairwise vector comparison metrics for a matched row.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VectorPairMetrics {
    pub cosine_sim: f64,
    pub cosine_distance: f64,
    pub norm_left: f64,
    pub norm_right: f64,
    pub norm_rel_delta: f64,
    pub zero_vector: bool,
    pub nan_vector: bool,
}

impl VectorPairMetrics {
    /// Compute pairwise cosine similarity, cosine distance, and L2 norm delta.
    #[must_use]
    pub fn compute(left: &[f64], right: &[f64]) -> Self {
        if left.len() != right.len() {
            return Self {
                cosine_sim: 0.0,
                cosine_distance: 1.0,
                norm_left: 0.0,
                norm_right: 0.0,
                norm_rel_delta: 1.0,
                zero_vector: false,
                nan_vector: true,
            };
        }

        let has_non_finite =
            left.iter().any(|x| !x.is_finite()) || right.iter().any(|x| !x.is_finite());
        if has_non_finite {
            return Self {
                cosine_sim: 0.0,
                cosine_distance: 1.0,
                norm_left: f64::NAN,
                norm_right: f64::NAN,
                norm_rel_delta: f64::NAN,
                zero_vector: false,
                nan_vector: true,
            };
        }

        let mut dot = 0.0_f64;
        let mut sq_l = 0.0_f64;
        let mut sq_r = 0.0_f64;
        for (&a, &b) in left.iter().zip(right.iter()) {
            dot += a * b;
            sq_l += a * a;
            sq_r += b * b;
        }
        let norm_left = sq_l.sqrt();
        let norm_right = sq_r.sqrt();

        if !norm_left.is_finite() || !norm_right.is_finite() || !dot.is_finite() {
            return Self {
                cosine_sim: 0.0,
                cosine_distance: 1.0,
                norm_left,
                norm_right,
                norm_rel_delta: 1.0,
                zero_vector: false,
                nan_vector: true,
            };
        }

        if norm_left == 0.0 || norm_right == 0.0 {
            let max_n = norm_left.max(norm_right);
            let norm_rel_delta = if max_n == 0.0 {
                0.0
            } else {
                (norm_left - norm_right).abs() / max_n
            };
            return Self {
                cosine_sim: 0.0,
                cosine_distance: 1.0,
                norm_left,
                norm_right,
                norm_rel_delta,
                zero_vector: true,
                nan_vector: false,
            };
        }

        let cosine_sim = (dot / (norm_left * norm_right)).clamp(-1.0, 1.0);
        let cosine_distance = (1.0 - cosine_sim).max(0.0);
        let norm_rel_delta = (norm_left - norm_right).abs() / norm_left.max(norm_right);

        Self {
            cosine_sim,
            cosine_distance,
            norm_left,
            norm_right,
            norm_rel_delta,
            zero_vector: false,
            nan_vector: false,
        }
    }

    /// Returns `true` iff both vectors are finite, non-zero, and satisfy both cosine and norm tolerances.
    #[must_use]
    pub fn is_within_tolerance(&self, min_cosine: f64, norm_tol: f64) -> bool {
        !self.zero_vector
            && !self.nan_vector
            && self.cosine_sim >= min_cosine
            && self.norm_rel_delta <= norm_tol
    }
}

#[inline]
const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn rademacher_dot(vec: &[f64], dir_idx: usize) -> f64 {
    let mut rng =
        0xD1B5_4A32_D192_ED03_u64 ^ ((dir_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut sum = 0.0_f64;
    let mut word = 0_u64;
    for (j, &x) in vec.iter().enumerate() {
        let bit_idx = j & 63;
        if bit_idx == 0 {
            word = splitmix64(&mut rng);
        }
        if ((word >> bit_idx) & 1) == 1 {
            sum += x;
        } else {
            sum -= x;
        }
    }
    sum
}

#[must_use]
fn rademacher_project_64(vec: &[f64]) -> [f64; SW2_DIRECTIONS] {
    let dim = vec.len();
    if dim == 0 {
        return [0.0; SW2_DIRECTIONS];
    }
    let inv_sqrt_d = 1.0 / (dim as f64).sqrt();
    let mut out = [0.0_f64; SW2_DIRECTIONS];

    for (dir_idx, slot) in out.iter_mut().enumerate() {
        *slot = rademacher_dot(vec, dir_idx) * inv_sqrt_d;
    }

    out
}

#[must_use]
fn rademacher_simhash_6(vec: &[f64]) -> u8 {
    if vec.is_empty() {
        return 0;
    }
    let mut code = 0_u8;
    for dir_idx in 0..STITCHING_SIMHASH_BITS {
        if rademacher_dot(vec, dir_idx) >= 0.0 {
            code |= 1 << dir_idx;
        }
    }
    code
}

/// Single Welford cell `(count, mean, m2)` inside one `SW2` direction histogram.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Sw2Cell {
    pub count: u64,
    pub mean: f64,
    pub m2: f64,
}

impl Sw2Cell {
    #[inline]
    fn update(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }
}

/// Certified `sw2_64_rademacher` report with triangle-inequality bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sw2Report {
    pub metric_name: String,
    pub directions: usize,
    pub cells_per_direction: usize,
    pub estimate: f64,
    pub lower_bound: f64,
    pub upper_bound: f64,
}

/// Histogram of `SW2_DIRECTIONS = 64` directions × `SW2_CELLS = 128` Welford cells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sw2Histogram {
    pub dim: usize,
    /// `64` directions, each with `127` sorted boundary edges.
    pub edges: Vec<Vec<f64>>,
    /// `64` directions, each with `128` Welford cells.
    pub cells: Vec<Vec<Sw2Cell>>,
}

impl Sw2Histogram {
    /// Create a histogram with fixed boundary edges (`64` vectors of `127` edges).
    fn new(dim: usize, edges: Vec<Vec<f64>>) -> Result<Self> {
        if edges.len() != SW2_DIRECTIONS {
            return Err(LakeDiffError::InvalidContract(format!(
                "sw2_64_rademacher requires {SW2_DIRECTIONS} direction edge lists, got {}",
                edges.len()
            )));
        }
        for (l, e) in edges.iter().enumerate() {
            if e.len() != SW2_CELLS - 1 {
                return Err(LakeDiffError::InvalidContract(format!(
                    "sw2_64_rademacher direction {l} requires {} edges, got {}",
                    SW2_CELLS - 1,
                    e.len()
                )));
            }
        }
        Ok(Self {
            dim,
            edges,
            cells: vec![vec![Sw2Cell::default(); SW2_CELLS]; SW2_DIRECTIONS],
        })
    }

    /// Update all 64 direction histograms with pre-computed projections.
    #[inline]
    fn update_projections(&mut self, projs: &[f64; SW2_DIRECTIONS]) {
        for (l, &z) in projs.iter().enumerate() {
            if !z.is_finite() {
                continue;
            }
            let cell_idx = self.edges[l].partition_point(|&e| e < z);
            self.cells[l][cell_idx].update(z);
        }
    }
}

#[must_use]
fn calibrate_sw2_edges(samples: &[[f64; SW2_DIRECTIONS]]) -> Vec<Vec<f64>> {
    if samples.is_empty() {
        return vec![vec![0.0; SW2_CELLS - 1]; SW2_DIRECTIONS];
    }
    let mut all_edges = Vec::with_capacity(SW2_DIRECTIONS);
    let mut col = Vec::with_capacity(samples.len());
    for l in 0..SW2_DIRECTIONS {
        col.clear();
        for row in samples {
            if row[l].is_finite() {
                col.push(row[l]);
            }
        }
        if col.is_empty() {
            all_edges.push(vec![0.0; SW2_CELLS - 1]);
            continue;
        }
        col.sort_by(f64::total_cmp);
        let n = col.len();
        let mut edges = Vec::with_capacity(SW2_CELLS - 1);
        for c in 1..SW2_CELLS {
            let idx = ((c * (n - 1)) / SW2_CELLS).min(n - 1);
            edges.push(col[idx]);
        }
        all_edges.push(edges);
    }
    all_edges
}

#[must_use]
fn exact_1d_w2_sq(mu: &[(f64, u64)], n_mu: u64, nu: &[(f64, u64)], n_nu: u64) -> f64 {
    if mu.is_empty() || nu.is_empty() || n_mu == 0 || n_nu == 0 {
        return 0.0;
    }
    let inv_mu = 1.0 / (n_mu as f64);
    let inv_nu = 1.0 / (n_nu as f64);

    let mut i = 0usize;
    let mut j = 0usize;
    let mut rem_p = (mu[0].1 as f64) * inv_mu;
    let mut rem_q = (nu[0].1 as f64) * inv_nu;
    let mut w2_sq = 0.0_f64;

    while i < mu.len() && j < nu.len() {
        let diff = mu[i].0 - nu[j].0;
        if rem_p < rem_q {
            w2_sq += rem_p * diff * diff;
            rem_q -= rem_p;
            i += 1;
            if i < mu.len() {
                rem_p = (mu[i].1 as f64) * inv_mu;
            }
        } else if rem_q < rem_p {
            w2_sq += rem_q * diff * diff;
            rem_p -= rem_q;
            j += 1;
            if j < nu.len() {
                rem_q = (nu[j].1 as f64) * inv_nu;
            }
        } else {
            w2_sq += rem_p * diff * diff;
            i += 1;
            j += 1;
            if i < mu.len() {
                rem_p = (mu[i].1 as f64) * inv_mu;
            }
            if j < nu.len() {
                rem_q = (nu[j].1 as f64) * inv_nu;
            }
        }
    }
    w2_sq.max(0.0)
}

/// Compute certified `sw2_64_rademacher` between two histograms built on identical edges.
pub fn compute_sw2(left: &Sw2Histogram, right: &Sw2Histogram) -> Result<Sw2Report> {
    if left.dim != right.dim {
        return Err(LakeDiffError::InvalidContract(format!(
            "sw2 dimension mismatch: left={}, right={}",
            left.dim, right.dim
        )));
    }
    if left.edges != right.edges {
        return Err(LakeDiffError::InvalidContract(
            "sw2_64_rademacher requires identical cell edges on both sides".to_owned(),
        ));
    }
    if left.edges.len() != SW2_DIRECTIONS {
        return Err(LakeDiffError::InvalidContract(format!(
            "sw2_64_rademacher requires {SW2_DIRECTIONS} direction edge lists, got {}",
            left.edges.len()
        )));
    }
    if left.cells.len() != SW2_DIRECTIONS || right.cells.len() != SW2_DIRECTIONS {
        return Err(LakeDiffError::InvalidContract(format!(
            "sw2_64_rademacher requires {SW2_DIRECTIONS} direction cell lists, got left={}, right={}",
            left.cells.len(),
            right.cells.len()
        )));
    }
    for l in 0..SW2_DIRECTIONS {
        if left.cells[l].len() != SW2_CELLS || right.cells[l].len() != SW2_CELLS {
            return Err(LakeDiffError::InvalidContract(format!(
                "sw2_64_rademacher direction {l} requires {SW2_CELLS} cells, got left={}, right={}",
                left.cells[l].len(),
                right.cells[l].len()
            )));
        }
    }

    let mut sum_est_sq = 0.0_f64;
    let mut sum_lo_sq = 0.0_f64;
    let mut sum_hi_sq = 0.0_f64;

    for l in 0..SW2_DIRECTIONS {
        let mut mu_atoms: Vec<(f64, u64)> = left.cells[l]
            .iter()
            .filter(|c| c.count > 0)
            .map(|c| (c.mean, c.count))
            .collect();
        let mut nu_atoms: Vec<(f64, u64)> = right.cells[l]
            .iter()
            .filter(|c| c.count > 0)
            .map(|c| (c.mean, c.count))
            .collect();

        mu_atoms.sort_by(|a, b| a.0.total_cmp(&b.0));
        nu_atoms.sort_by(|a, b| a.0.total_cmp(&b.0));

        let n_mu: u64 = left.cells[l].iter().map(|c| c.count).sum();
        let n_nu: u64 = right.cells[l].iter().map(|c| c.count).sum();
        if n_mu == 0 || n_nu == 0 {
            return Err(LakeDiffError::InvalidContract(format!(
                "sw2_64_rademacher requires at least one finite observation on both sides (direction {l}: n_left={n_mu}, n_right={n_nu})"
            )));
        }

        let w2_hat = exact_1d_w2_sq(&mu_atoms, n_mu, &nu_atoms, n_nu).sqrt();
        let r_mu = left.cells[l].iter().map(|c| c.m2).sum::<f64>() / (n_mu as f64);
        let r_nu = right.cells[l].iter().map(|c| c.m2).sum::<f64>() / (n_nu as f64);
        let eps = r_mu.max(0.0).sqrt() + r_nu.max(0.0).sqrt();

        let lo = (w2_hat - eps).max(0.0);
        let hi = w2_hat + eps;

        sum_est_sq += w2_hat * w2_hat;
        sum_lo_sq += lo * lo;
        sum_hi_sq += hi * hi;
    }

    let inv_l = 1.0 / (SW2_DIRECTIONS as f64);
    let mut estimate = (sum_est_sq * inv_l).sqrt();
    let mut lower_bound = (sum_lo_sq * inv_l).sqrt();
    let upper_bound = (sum_hi_sq * inv_l).sqrt();

    if estimate < SW2_ZERO_FLOOR {
        estimate = 0.0;
    }
    if lower_bound < SW2_ZERO_FLOOR {
        lower_bound = 0.0;
    }

    Ok(Sw2Report {
        metric_name: "sw2_64_rademacher".to_owned(),
        directions: SW2_DIRECTIONS,
        cells_per_direction: SW2_CELLS,
        estimate,
        lower_bound,
        upper_bound,
    })
}

/// Streaming single-pass profiler for a vector column (norms + `sw2_64_rademacher`).
#[derive(Debug, Clone)]
pub struct VectorColumnProfiler {
    dim: usize,
    null_count: u64,
    zero_count: u64,
    nan_count: u64,
    total_count: u64,
    norm_welford: WelfordState,
    warmup: Vec<[f64; SW2_DIRECTIONS]>,
    hist: Option<Sw2Histogram>,
}

impl VectorColumnProfiler {
    /// Create a new profiler that calibrates `SW2` edges from the first `4096` finite vectors.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            null_count: 0,
            zero_count: 0,
            nan_count: 0,
            total_count: 0,
            norm_welford: WelfordState::default(),
            warmup: Vec::new(),
            hist: None,
        }
    }

    /// Create a profiler using pre-calibrated `SW2` edges (e.g. from a baseline profile).
    pub fn with_edges(dim: usize, edges: Vec<Vec<f64>>) -> Result<Self> {
        let hist = Sw2Histogram::new(dim, edges)?;
        Ok(Self {
            dim,
            null_count: 0,
            zero_count: 0,
            nan_count: 0,
            total_count: 0,
            norm_welford: WelfordState::default(),
            warmup: Vec::new(),
            hist: Some(hist),
        })
    }

    /// Record a null vector observation.
    pub fn inc_null(&mut self) {
        self.null_count += 1;
        self.total_count += 1;
        self.norm_welford.inc_null();
    }

    /// Record a decoded vector row.
    pub fn update(&mut self, vec: &[f64]) -> Result<()> {
        if vec.len() != self.dim {
            return Err(LakeDiffError::InvalidContract(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.dim,
                vec.len()
            )));
        }
        self.total_count += 1;
        if vec.iter().any(|x| !x.is_finite()) {
            self.nan_count += 1;
            self.norm_welford.update(f64::NAN);
            return Ok(());
        }
        let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !norm.is_finite() {
            self.nan_count += 1;
            self.norm_welford.update(f64::NAN);
            return Ok(());
        }
        if norm == 0.0 {
            self.zero_count += 1;
        }
        self.norm_welford.update(norm);

        let projs = rademacher_project_64(vec);
        if let Some(hist) = &mut self.hist {
            hist.update_projections(&projs);
        } else {
            self.warmup.push(projs);
            if self.warmup.len() >= SW2_CALIBRATION_CAP {
                self.freeze_edges()?;
            }
        }
        Ok(())
    }

    fn freeze_edges(&mut self) -> Result<()> {
        if self.hist.is_some() {
            return Ok(());
        }
        let edges = calibrate_sw2_edges(&self.warmup);
        let mut hist = Sw2Histogram::new(self.dim, edges)?;
        for projs in &self.warmup {
            hist.update_projections(projs);
        }
        self.warmup.clear();
        self.hist = Some(hist);
        Ok(())
    }

    /// Finalize and export a serializable [`VectorColumnProfile`].
    pub fn to_profile(&mut self) -> Result<VectorColumnProfile> {
        self.freeze_edges()?;
        let sw2 = self.hist.clone().ok_or_else(|| {
            LakeDiffError::External("missing SW2 histogram after edge freeze".to_owned())
        })?;
        Ok(VectorColumnProfile {
            dim: self.dim,
            null_count: self.null_count,
            zero_count: self.zero_count,
            nan_count: self.nan_count,
            total_count: self.total_count,
            norm_welford: self.norm_welford.clone(),
            sw2,
        })
    }
}

/// Serializable vector column profile stored in `TableProfile`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorColumnProfile {
    pub dim: usize,
    pub null_count: u64,
    pub zero_count: u64,
    pub nan_count: u64,
    pub total_count: u64,
    pub norm_welford: WelfordState,
    pub sw2: Sw2Histogram,
}

/// Status of cross-modal stitching drift evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StitchingStatus {
    Ok,
    Unknown,
}

/// Cross-modal stitching drift report (`arXiv:2609.22149`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchingReport {
    pub status: StitchingStatus,
    pub cjsd_bits: f64,
    pub mi_corr_left: f64,
    pub mi_corr_right: f64,
    pub n_left: u64,
    pub n_right: u64,
    pub active_cells: usize,
    pub reason: Option<String>,
}

/// Serializable joint contingency table between a 6-bit vector SimHash (`64` buckets) and a
/// low-cardinality tabular column (up to `256` buckets).
mod serde_pair_map {
    use serde::de::Deserializer;
    use serde::ser::Serializer;
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeMap;

    pub(super) fn serialize<S>(
        map: &BTreeMap<(u8, u8), u64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let entries: Vec<(u8, u8, u64)> = map.iter().map(|(&(a, b), &c)| (a, b, c)).collect();
        entries.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<BTreeMap<(u8, u8), u64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let entries = Vec::<(u8, u8, u64)>::deserialize(deserializer)?;
        Ok(entries.into_iter().map(|(a, b, c)| ((a, b), c)).collect())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StitchingProfile {
    pub vector_column: String,
    pub tabular_column: String,
    pub total_count: u64,
    #[serde(default)]
    pub overflowed: bool,
    /// Tabular category label -> bucket index `0..256`.
    pub tab_buckets: BTreeMap<String, usize>,
    /// Joint counts indexed as `(vec_bucket, tab_bucket)`.
    #[serde(with = "serde_pair_map")]
    pub counts: BTreeMap<(u8, u8), u64>,
}

/// Streaming accumulator for cross-modal stitching drift.
#[derive(Debug, Clone)]
pub struct StitchingProfiler {
    vector_column: String,
    tabular_column: String,
    total_count: u64,
    overflowed: bool,
    tab_buckets: BTreeMap<String, u8>,
    counts: BTreeMap<(u8, u8), u64>,
}

impl StitchingProfiler {
    /// Create a new cross-modal stitching profiler for `(vector_column, tabular_column)`.
    #[must_use]
    pub fn new(vector_column: impl Into<String>, tabular_column: impl Into<String>) -> Self {
        Self {
            vector_column: vector_column.into(),
            tabular_column: tabular_column.into(),
            total_count: 0,
            overflowed: false,
            tab_buckets: BTreeMap::new(),
            counts: BTreeMap::new(),
        }
    }

    /// Pre-seed tabular bucket mapping from a baseline profile so Left and Right share bucket IDs.
    pub fn with_shared_buckets(mut self, buckets: &BTreeMap<String, usize>) -> Self {
        for (k, &v) in buckets {
            if v < STITCHING_MAX_TAB_BUCKETS {
                self.tab_buckets.insert(k.clone(), v as u8);
            }
        }
        self
    }

    /// Record a `(vector, tabular_category)` observation.
    /// Returns `false` if tabular cardinality exceeds `256` buckets (overflows into bucket `255`).
    pub fn update(&mut self, vec: &[f64], tab_value: Option<&str>) -> bool {
        if vec.iter().any(|x| !x.is_finite()) {
            return true;
        }
        let vec_bucket = rademacher_simhash_6(vec);
        let key = tab_value.unwrap_or("<NULL>");
        let (tab_bucket, within_cap) = if let Some(&idx) = self.tab_buckets.get(key) {
            (idx, true)
        } else if self.tab_buckets.len() < STITCHING_MAX_TAB_BUCKETS {
            let idx = self.tab_buckets.len() as u8;
            self.tab_buckets.insert(key.to_owned(), idx);
            (idx, true)
        } else {
            self.overflowed = true;
            ((STITCHING_MAX_TAB_BUCKETS - 1) as u8, false)
        };

        self.total_count += 1;
        *self.counts.entry((vec_bucket, tab_bucket)).or_insert(0) += 1;
        within_cap
    }

    /// Export a serializable [`StitchingProfile`].
    #[must_use]
    pub fn to_profile(&self) -> StitchingProfile {
        StitchingProfile {
            vector_column: self.vector_column.clone(),
            tabular_column: self.tabular_column.clone(),
            total_count: self.total_count,
            overflowed: self.overflowed,
            tab_buckets: self
                .tab_buckets
                .iter()
                .map(|(k, &v)| (k.clone(), usize::from(v)))
                .collect(),
            counts: self.counts.clone(),
        }
    }
}

fn compute_mi_and_dims(counts: &BTreeMap<(u8, u8), u64>, n: u64) -> (f64, usize, usize) {
    if n == 0 || counts.is_empty() {
        return (0.0, 0, 0);
    }
    let mut row_sums = [0_u64; STITCHING_VEC_BUCKETS];
    let mut col_sums = [0_u64; STITCHING_MAX_TAB_BUCKETS];
    let mut active_rows = 0usize;
    let mut active_cols = 0usize;

    for (&(r, c), &cnt) in counts {
        if cnt > 0 {
            let ri = usize::from(r);
            let ci = usize::from(c);
            if ri < STITCHING_VEC_BUCKETS && ci < STITCHING_MAX_TAB_BUCKETS {
                if row_sums[ri] == 0 {
                    active_rows += 1;
                }
                if col_sums[ci] == 0 {
                    active_cols += 1;
                }
                row_sums[ri] += cnt;
                col_sums[ci] += cnt;
            }
        }
    }

    let n_f = n as f64;
    let mut mi = 0.0_f64;
    for (&(r, c), &cnt) in counts {
        if cnt == 0 {
            continue;
        }
        let ri = usize::from(r);
        let ci = usize::from(c);
        if ri >= STITCHING_VEC_BUCKETS || ci >= STITCHING_MAX_TAB_BUCKETS {
            continue;
        }
        let p_rc = (cnt as f64) / n_f;
        let p_r = (row_sums[ri] as f64) / n_f;
        let p_c = (col_sums[ci] as f64) / n_f;
        if p_rc > 0.0 && p_r > 0.0 && p_c > 0.0 {
            mi += p_rc * (p_rc / (p_r * p_c)).log2();
        }
    }

    let dof = active_rows.saturating_sub(1) * active_cols.saturating_sub(1);
    let mi_corr = mi - (dof as f64) / (2.0 * n_f * std::f64::consts::LN_2);
    (mi_corr, active_rows, active_cols)
}

/// Compute Cross-Modal Stitching Drift (`cJSD` base 2 and bias-corrected `MI_corr`).
///
/// Returns [`StitchingStatus::Unknown`] when `n < 5 * active_cells` or Left's `MI_corr <= 1e-3` bits.
#[must_use]
pub fn compute_stitching_drift(
    left: &StitchingProfile,
    right: &StitchingProfile,
) -> StitchingReport {
    let n_l = left.total_count;
    let n_r = right.total_count;
    if left.overflowed || right.overflowed {
        return StitchingReport {
            status: StitchingStatus::Unknown,
            cjsd_bits: 0.0,
            mi_corr_left: 0.0,
            mi_corr_right: 0.0,
            n_left: n_l,
            n_right: n_r,
            active_cells: 0,
            reason: Some(format!(
                "tabular cardinality exceeded {STITCHING_MAX_TAB_BUCKETS} buckets"
            )),
        };
    }
    if n_l == 0 || n_r == 0 {
        return StitchingReport {
            status: StitchingStatus::Unknown,
            cjsd_bits: 0.0,
            mi_corr_left: 0.0,
            mi_corr_right: 0.0,
            n_left: n_l,
            n_right: n_r,
            active_cells: 0,
            reason: Some("empty stitching sample".to_owned()),
        };
    }

    let (mi_corr_left, r_l, c_l) = compute_mi_and_dims(&left.counts, n_l);
    let (mi_corr_right, r_r, c_r) = compute_mi_and_dims(&right.counts, n_r);

    let r_union = r_l.max(r_r).max(1);
    let c_union = c_l.max(c_r).max(1);
    let active_cells = r_union * c_union;

    let aligned_right_counts: BTreeMap<(u8, u8), u64> = if left.tab_buckets == right.tab_buckets {
        right.counts.clone()
    } else {
        let mut right_id_to_name: BTreeMap<u8, &str> = BTreeMap::new();
        for (name, &id) in &right.tab_buckets {
            if let Ok(id_u8) = u8::try_from(id) {
                right_id_to_name.insert(id_u8, name.as_str());
            }
        }
        let mut next_id = left
            .tab_buckets
            .values()
            .copied()
            .max()
            .map_or(0, |m| m + 1);
        let mut name_to_aligned: BTreeMap<&str, u8> = left
            .tab_buckets
            .iter()
            .filter_map(|(k, &v)| u8::try_from(v).ok().map(|b| (k.as_str(), b)))
            .collect();
        let mut remapped = BTreeMap::new();
        for (&(vec_b, tab_b), &cnt) in &right.counts {
            let aligned_tab = if let Some(&name) = right_id_to_name.get(&tab_b) {
                if let Some(&mapped) = name_to_aligned.get(name) {
                    mapped
                } else {
                    let assigned = u8::try_from(next_id.min(STITCHING_MAX_TAB_BUCKETS - 1))
                        .unwrap_or((STITCHING_MAX_TAB_BUCKETS - 1) as u8);
                    next_id += 1;
                    name_to_aligned.insert(name, assigned);
                    assigned
                }
            } else {
                tab_b
            };
            *remapped.entry((vec_b, aligned_tab)).or_insert(0) += cnt;
        }
        remapped
    };

    let mut keys: Vec<(u8, u8)> = left
        .counts
        .keys()
        .chain(aligned_right_counts.keys())
        .copied()
        .collect();
    keys.sort_unstable();
    keys.dedup();

    let n_lf = n_l as f64;
    let n_rf = n_r as f64;
    let mut jsd = 0.0_f64;
    for k in keys {
        let p = (*left.counts.get(&k).unwrap_or(&0) as f64) / n_lf;
        let q = (*aligned_right_counts.get(&k).unwrap_or(&0) as f64) / n_rf;
        let m = 0.5 * (p + q);
        if p > 0.0 && m > 0.0 {
            jsd += 0.5 * p * (p / m).log2();
        }
        if q > 0.0 && m > 0.0 {
            jsd += 0.5 * q * (q / m).log2();
        }
    }
    let cjsd_bits = jsd.max(0.0);

    if (n_l as usize) < 5 * active_cells || (n_r as usize) < 5 * active_cells {
        return StitchingReport {
            status: StitchingStatus::Unknown,
            cjsd_bits,
            mi_corr_left,
            mi_corr_right,
            n_left: n_l,
            n_right: n_r,
            active_cells,
            reason: Some(format!(
                "insufficient sample size (n_left={n_l}, n_right={n_r}, required >= {})",
                5 * active_cells
            )),
        };
    }

    if mi_corr_left <= STITCHING_MIN_MI_BITS {
        return StitchingReport {
            status: StitchingStatus::Unknown,
            cjsd_bits,
            mi_corr_left,
            mi_corr_right,
            n_left: n_l,
            n_right: n_r,
            active_cells,
            reason: Some(format!(
                "baseline MI_corr ({mi_corr_left:.6} bits) <= {STITCHING_MIN_MI_BITS} bits"
            )),
        };
    }

    StitchingReport {
        status: StitchingStatus::Ok,
        cjsd_bits,
        mi_corr_left,
        mi_corr_right,
        n_left: n_l,
        n_right: n_r,
        active_cells,
        reason: None,
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::sync::Arc;

    use arrow_array::builder::{FixedSizeListBuilder, Float32Builder, ListBuilder};
    use arrow_array::{BinaryArray, FixedSizeBinaryArray};
    use arrow_schema::Field;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn vector_spec_parses_encodings() {
        assert_eq!(
            VectorSpec::parse("emb").unwrap(),
            VectorSpec {
                column: "emb".to_owned(),
                encoding: VectorEncoding::Auto,
            }
        );
        assert_eq!(
            VectorSpec::parse("emb:f16le").unwrap(),
            VectorSpec {
                column: "emb".to_owned(),
                encoding: VectorEncoding::F16Le,
            }
        );
        assert_eq!(
            VectorSpec::parse("emb:f32le").unwrap(),
            VectorSpec {
                column: "emb".to_owned(),
                encoding: VectorEncoding::F32Le,
            }
        );
        assert_eq!(
            VectorSpec::parse("emb:f64le").unwrap(),
            VectorSpec {
                column: "emb".to_owned(),
                encoding: VectorEncoding::F64Le,
            }
        );
        assert!(VectorSpec::parse("").is_err());
        assert!(VectorSpec::parse(":f32le").is_err());
        assert!(VectorSpec::parse("emb:bf16").is_err());
    }

    #[test]
    fn decode_list_and_binary_enforces_dim_mismatch() {
        let mut fsl = FixedSizeListBuilder::new(Float32Builder::new(), 3);
        fsl.values().append_slice(&[1.0, 2.0, 3.0]);
        fsl.append(true);
        let fsl_arr = fsl.finish();
        let mut dim = None;
        let row = decode_vector_row(&fsl_arr, 0, VectorEncoding::Auto, &mut dim).unwrap();
        assert_eq!(row, Some(vec![1.0, 2.0, 3.0]));
        assert_eq!(dim, Some(3));

        let mut lb = ListBuilder::new(Float32Builder::new());
        lb.values().append_slice(&[1.0, 2.0, 3.0]);
        lb.append(true);
        lb.values().append_slice(&[1.0, 2.0]);
        lb.append(true);
        let list_arr = lb.finish();
        let mut dim2 = None;
        assert!(decode_vector_row(&list_arr, 0, VectorEncoding::Auto, &mut dim2).is_ok());
        assert_eq!(
            decode_vector_row(&list_arr, 1, VectorEncoding::Auto, &mut dim2),
            Err(VectorRowError::DimMismatch)
        );

        let f16_bytes: Vec<u8> = [1.5_f32, -2.0_f32]
            .iter()
            .flat_map(|&v| F16::from_f32(v).to_le_bytes())
            .collect();
        let unaligned_bytes = vec![0u8; 3];
        let bin_arr = BinaryArray::from_iter_values([f16_bytes.as_slice(), &unaligned_bytes]);
        let mut dim_b = None;
        let dec = decode_vector_row(&bin_arr, 0, VectorEncoding::F16Le, &mut dim_b)
            .unwrap()
            .unwrap();
        assert_eq!(dec, vec![1.5, -2.0]);
        assert_eq!(
            decode_vector_row(&bin_arr, 1, VectorEncoding::F16Le, &mut dim_b),
            Err(VectorRowError::DimMismatch)
        );

        let fsb_bytes: Vec<u8> = [0.25_f32, 0.75_f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let fsb =
            FixedSizeBinaryArray::try_from_iter(std::iter::once(fsb_bytes.as_slice())).unwrap();
        let mut dim_fsb = None;
        let dec_fsb = decode_vector_row(&fsb, 0, VectorEncoding::F32Le, &mut dim_fsb)
            .unwrap()
            .unwrap();
        assert_eq!(dec_fsb, vec![0.25, 0.75]);

        let _ = Arc::new(Field::new("v", DataType::Binary, true));
    }

    #[test]
    fn min_cosine_and_norm_tol_reject_u_vs_2u_and_degenerate_vectors() {
        let u = [1.0, 2.0, 3.0];
        let two_u = [2.0, 4.0, 6.0];
        let m = VectorPairMetrics::compute(&u, &two_u);
        assert!((m.cosine_sim - 1.0).abs() < 1e-12);
        assert!(m.norm_rel_delta >= 0.5);
        assert!(!m.is_within_tolerance(0.99, 0.1));

        let z = [0.0, 0.0, 0.0];
        let mz = VectorPairMetrics::compute(&z, &z);
        assert!(mz.zero_vector);
        assert!(!mz.is_within_tolerance(0.0, 10.0));

        let nan_v = [1.0, f64::NAN, 3.0];
        let mn = VectorPairMetrics::compute(&u, &nan_v);
        assert!(mn.nan_vector);
        assert!(!mn.is_within_tolerance(-1.0, 10.0));
    }

    #[test]
    fn sw2_identical_reordered_is_zero_and_bounds_contain_true_sw2() {
        let dim = 8;
        let n = 300;
        let mut left_vecs = Vec::with_capacity(n);
        let mut right_vecs = Vec::with_capacity(n);
        for i in 0..n {
            let v: Vec<f64> = (0..dim)
                .map(|j| ((i * 7 + j * 13) % 97) as f64 / 50.0 - 1.0)
                .collect();
            left_vecs.push(v);
        }
        for v in left_vecs.iter().rev() {
            right_vecs.push(v.clone());
        }

        let mut prof_l = VectorColumnProfiler::new(dim);
        for v in &left_vecs {
            prof_l.update(v).unwrap();
        }
        let pl = prof_l.to_profile().unwrap();

        let mut prof_r = VectorColumnProfiler::with_edges(dim, pl.sw2.edges.clone()).unwrap();
        for v in &right_vecs {
            prof_r.update(v).unwrap();
        }
        let pr = prof_r.to_profile().unwrap();

        let rep = compute_sw2(&pl.sw2, &pr.sw2).unwrap();
        assert_eq!(rep.metric_name, "sw2_64_rademacher");
        assert_eq!(rep.directions, 64);
        assert_eq!(rep.cells_per_direction, 128);
        assert_eq!(rep.estimate, 0.0);
        assert_eq!(rep.lower_bound, 0.0);
        assert!(rep.upper_bound >= 0.0);
    }

    #[test]
    fn cross_modal_stitching_permutation_test() {
        let n = 4000;
        let mut prof_l = StitchingProfiler::new("emb", "cat");
        let mut prof_r_same = StitchingProfiler::new("emb", "cat");
        let mut prof_r_perm = StitchingProfiler::new("emb", "cat");

        for i in 0..n {
            let is_a = i % 2 == 0;
            let cat = if is_a { "A" } else { "B" };
            let vec = if is_a {
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            } else {
                [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
            };
            prof_l.update(&vec, Some(cat));
            prof_r_same.update(&vec, Some(cat));

            let perm_cat = if is_a { "B" } else { "A" };
            prof_r_perm.update(&vec, Some(perm_cat));
        }

        let p_l = prof_l.to_profile();
        let p_same = prof_r_same.to_profile();
        let p_perm = prof_r_perm.to_profile();

        let rep_same = compute_stitching_drift(&p_l, &p_same);
        assert_eq!(rep_same.status, StitchingStatus::Ok);
        assert!(rep_same.mi_corr_left > 0.5);
        assert!(rep_same.cjsd_bits < 1e-9);

        let rep_perm = compute_stitching_drift(&p_l, &p_perm);
        assert_eq!(rep_perm.status, StitchingStatus::Ok);
        assert!(
            rep_perm.cjsd_bits > 0.9,
            "expected cJSD spike on permuted pairing, got {}",
            rep_perm.cjsd_bits
        );
    }

    #[test]
    fn sw2_rejects_all_nan_or_zero_finite_vectors() {
        let dim = 3;
        let mut prof_l = VectorColumnProfiler::new(dim);
        prof_l.update(&[f64::NAN, 1.0, 2.0]).unwrap();
        let pl = prof_l.to_profile().unwrap();

        let mut prof_r = VectorColumnProfiler::with_edges(dim, pl.sw2.edges.clone()).unwrap();
        prof_r.update(&[1.0, 2.0, 3.0]).unwrap();
        let pr = prof_r.to_profile().unwrap();

        assert!(compute_sw2(&pl.sw2, &pr.sw2).is_err());
        assert!(compute_sw2(&pr.sw2, &pl.sw2).is_err());
        assert!(compute_sw2(&pl.sw2, &pl.sw2).is_err());
    }

    #[test]
    fn sw2_rejects_malformed_cell_dimensions_without_panicking() {
        let edges = vec![vec![0.0; SW2_CELLS - 1]; SW2_DIRECTIONS];
        let valid = Sw2Histogram::new(2, edges.clone()).unwrap();

        let bad_dirs = Sw2Histogram {
            dim: 2,
            edges: edges.clone(),
            cells: Vec::new(),
        };
        assert!(compute_sw2(&bad_dirs, &valid).is_err());
        assert!(compute_sw2(&valid, &bad_dirs).is_err());

        let mut bad_cells = valid.clone();
        bad_cells.cells[0].pop();
        assert!(compute_sw2(&bad_cells, &valid).is_err());
        assert!(compute_sw2(&valid, &bad_cells).is_err());
    }

    #[test]
    fn stitching_overflow_marks_profile_and_returns_unknown() {
        let mut prof_l = StitchingProfiler::new("emb", "cat");
        let mut prof_r = StitchingProfiler::new("emb", "cat");

        for i in 0..=STITCHING_MAX_TAB_BUCKETS {
            let cat = format!("cat_{i}");
            let vec = if i % 2 == 0 {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [-1.0, -1.0, -1.0, -1.0]
            };
            let within = prof_l.update(&vec, Some(&cat));
            if i < STITCHING_MAX_TAB_BUCKETS {
                assert!(within);
            } else {
                assert!(!within);
            }
            prof_r.update(&vec, Some(&cat));
        }

        let pl = prof_l.to_profile();
        let pr = prof_r.to_profile();
        assert!(pl.overflowed);
        assert!(pr.overflowed);

        let rep = compute_stitching_drift(&pl, &pr);
        assert_eq!(rep.status, StitchingStatus::Unknown);
    }

    proptest! {
        #[test]
        fn prop_sw2_bounds_bracket_exact_oracle(
            shift in -5.0_f64..5.0_f64,
            scale in 0.5_f64..3.0_f64,
            n in 20usize..120usize,
        ) {
            let dim = 4;
            let mut left_vecs = Vec::with_capacity(n);
            let mut right_vecs = Vec::with_capacity(n);
            for i in 0..n {
                let t = (i as f64) / (n as f64);
                left_vecs.push(vec![t, t * 2.0, -t, 0.5 * t]);
                right_vecs.push(vec![
                    t * scale + shift,
                    (t * 2.0) * scale - shift,
                    (-t) * scale + 0.5 * shift,
                    (0.5 * t) * scale,
                ]);
            }

            let mut prof_l = VectorColumnProfiler::new(dim);
            for v in &left_vecs {
                prof_l.update(v).unwrap();
            }
            let pl = prof_l.to_profile().unwrap();

            let mut prof_r = VectorColumnProfiler::with_edges(dim, pl.sw2.edges.clone()).unwrap();
            for v in &right_vecs {
                prof_r.update(v).unwrap();
            }
            let pr = prof_r.to_profile().unwrap();

            let rep = compute_sw2(&pl.sw2, &pr.sw2).unwrap();

            let mut true_sum_sq = 0.0_f64;
            for l in 0..SW2_DIRECTIONS {
                let mut mu: Vec<f64> = left_vecs.iter().map(|v| rademacher_project_64(v)[l]).collect();
                let mut nu: Vec<f64> = right_vecs.iter().map(|v| rademacher_project_64(v)[l]).collect();
                mu.sort_by(f64::total_cmp);
                nu.sort_by(f64::total_cmp);
                let w2_sq: f64 = mu.iter().zip(nu.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / (n as f64);
                true_sum_sq += w2_sq;
            }
            let true_sw = (true_sum_sq / (SW2_DIRECTIONS as f64)).sqrt();

            prop_assert!(
                true_sw + 1e-11 >= rep.lower_bound && true_sw <= rep.upper_bound + 1e-11,
                "true_sw={true_sw} outside [{}, {}]",
                rep.lower_bound,
                rep.upper_bound
            );
        }
    }
}
