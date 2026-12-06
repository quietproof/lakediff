use std::collections::BTreeMap;
use std::fmt::Write as _;

use datasketches::common::SearchCriteria;
use datasketches::cpc::{CpcSketch, CpcUnion};
use datasketches::kll::{KllFloat, KllSketch};
use serde::{Deserialize, Serialize};

use crate::error::{LakeDiffError, Result};
use crate::vector_drift::{StitchingProfile, VectorColumnProfile};

/// Default KLL sketch accuracy parameter `K`.
pub const KLL_K: u16 = 200;
/// Default CPC sketch accuracy parameter `lg_k`.
pub const CPC_LG_K: u8 = 11;
/// Minimum finite sample count required to compute drift metrics.
pub const MIN_DRIFT_SAMPLES: u64 = 10;
/// Laplace smoothing floor for PSI bin probabilities.
const PSI_EPSILON: f64 = 1e-6;

/// Shewchuk exact floating-point expansion accumulator (`math.fsum` algorithm).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExactFloatSum {
    partials: Vec<f64>,
}

impl PartialEq for ExactFloatSum {
    fn eq(&self, other: &Self) -> bool {
        self.total().to_bits() == other.total().to_bits()
    }
}

impl ExactFloatSum {
    /// Add a finite floating-point value into the exact expansion.
    pub fn add(&mut self, mut x: f64) {
        if !x.is_finite() || x == 0.0 {
            return;
        }
        let mut i = 0usize;
        for j in 0..self.partials.len() {
            let mut y = self.partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                self.partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        self.partials.truncate(i);
        if x != 0.0 {
            self.partials.push(x);
        }
    }

    /// Merge another [`ExactFloatSum`] into `self`.
    pub fn merge(&mut self, other: &Self) {
        for &p in &other.partials {
            self.add(p);
        }
    }

    /// Return the correctly rounded IEEE-754 `f64` sum.
    #[must_use]
    pub fn total(&self) -> f64 {
        let n = self.partials.len();
        if n == 0 {
            return 0.0;
        }
        let mut i = n - 1;
        let mut hi = self.partials[i];
        if i == 0 {
            return hi;
        }
        let mut lo = 0.0_f64;
        while i > 0 {
            i -= 1;
            let x = hi;
            let y = self.partials[i];
            hi = x + y;
            lo = y - (hi - x);
            if lo != 0.0 {
                break;
            }
        }
        if i > 0
            && ((lo < 0.0 && self.partials[i - 1] < 0.0)
                || (lo > 0.0 && self.partials[i - 1] > 0.0))
        {
            let y = lo * 2.0;
            let x = hi + y;
            let yr = x - hi;
            if y == yr {
                hi = x;
            }
        }
        hi
    }
}

/// Streaming Welford state for single-pass mean, variance, min, max, NaN, and null counts.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct WelfordState {
    pub count: u64,
    pub nan_count: u64,
    pub null_count: u64,
    pub mean: f64,
    pub m2: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exact_sum: Option<ExactFloatSum>,
}

impl WelfordState {
    /// Updates the running statistics with a floating-point observation.
    /// Non-finite values (`NaN`, `±inf`) increment `nan_count` without altering mean/m2.
    pub fn update(&mut self, value: f64) {
        if !value.is_finite() {
            self.nan_count += 1;
            return;
        }
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
        self.min = Some(match self.min {
            Some(m) => m.min(value),
            None => value,
        });
        self.max = Some(match self.max {
            Some(m) => m.max(value),
            None => value,
        });
        self.exact_sum
            .get_or_insert_with(ExactFloatSum::default)
            .add(value);
    }

    /// Increments the null observation counter.
    pub fn inc_null(&mut self) {
        self.null_count += 1;
    }

    /// Merges another `WelfordState` into `self` using Chan's parallel variance formula.
    pub fn merge(&mut self, other: &Self) {
        self.nan_count += other.nan_count;
        self.null_count += other.null_count;
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            self.count = other.count;
            self.mean = other.mean;
            self.m2 = other.m2;
            self.min = other.min;
            self.max = other.max;
            self.exact_sum = other.exact_sum.clone();
            return;
        }
        let mut merged_sum = match &self.exact_sum {
            Some(s) => s.clone(),
            None => {
                let mut s = ExactFloatSum::default();
                s.add((self.count as f64) * self.mean);
                s
            }
        };
        match &other.exact_sum {
            Some(o) => merged_sum.merge(o),
            None => merged_sum.add((other.count as f64) * other.mean),
        }
        let n_a = self.count as f64;
        let n_b = other.count as f64;
        let n = n_a + n_b;
        let delta = other.mean - self.mean;
        self.mean += delta * (n_b / n);
        self.m2 += other.m2 + delta * delta * (n_a * n_b / n);
        self.count += other.count;
        self.min = match (self.min, other.min) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.max = match (self.max, other.max) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        self.exact_sum = Some(merged_sum);
    }

    /// Returns the order-independent exact sum of finite observations (`0.0` if `count == 0`).
    #[must_use]
    pub fn exact_sum(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else if let Some(ref s) = self.exact_sum {
            s.total()
        } else {
            (self.count as f64) * self.mean
        }
    }

    /// Returns the exact mean derived from [`Self::exact_sum`] (`0.0` if `count == 0`).
    #[must_use]
    pub fn exact_mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.exact_sum() / (self.count as f64)
        }
    }

    /// Returns the unbiased sample variance (`0.0` if `count < 2`).
    #[must_use]
    pub fn variance(&self) -> f64 {
        if self.count < 2 {
            0.0
        } else {
            (self.m2 / ((self.count - 1) as f64)).max(0.0)
        }
    }

    /// Returns the sample standard deviation (`0.0` if `count < 2`).
    #[must_use]
    pub fn stddev(&self) -> f64 {
        self.variance().sqrt()
    }
}

/// Streaming profiler for numeric columns combining Welford statistics and a KLL sketch (`K = 200`).
#[derive(Debug, Clone)]
pub struct NumericColumnProfiler {
    welford: WelfordState,
    kll: KllSketch<KllFloat<f64>>,
}

impl Default for NumericColumnProfiler {
    fn default() -> Self {
        Self::new()
    }
}

impl NumericColumnProfiler {
    /// Creates a new `NumericColumnProfiler` with `K = 200`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            welford: WelfordState::default(),
            kll: KllSketch::default(),
        }
    }

    /// Records a numeric value. Non-finite/NaN values increment `nan_count` and are NOT fed to KLL.
    pub fn update(&mut self, value: f64) {
        self.welford.update(value);
        if value.is_finite()
            && let Ok(kf) = KllFloat::<f64>::new(value)
        {
            self.kll.update(kf);
        }
    }

    /// Records a null observation.
    pub fn inc_null(&mut self) {
        self.welford.inc_null();
    }

    /// Merges another `NumericColumnProfiler` into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.welford.merge(&other.welford);
        self.kll.merge(&other.kll);
    }

    #[must_use]
    pub fn welford(&self) -> &WelfordState {
        &self.welford
    }

    #[must_use]
    pub fn kll(&self) -> &KllSketch<KllFloat<f64>> {
        &self.kll
    }

    /// Exports a serializable `NumericProfile` snapshot.
    #[must_use]
    pub fn to_profile(&self) -> NumericProfile {
        NumericProfile::from_profiler(self)
    }
}

/// Streaming profiler for categorical/string columns using a CPC sketch (`lg_k = 11`).
#[derive(Debug, Clone)]
pub struct CategoricalColumnProfiler {
    null_count: u64,
    total_count: u64,
    cpc: CpcSketch,
}

impl Default for CategoricalColumnProfiler {
    fn default() -> Self {
        Self::new()
    }
}

impl CategoricalColumnProfiler {
    /// Creates a new `CategoricalColumnProfiler` with `lg_k = 11`.
    #[must_use]
    pub fn new() -> Self {
        let cpc = match CpcSketch::new(CPC_LG_K) {
            Ok(sketch) => sketch,
            Err(_) => unreachable!("CPC_LG_K=11 is within [4, 26]"),
        };
        Self {
            null_count: 0,
            total_count: 0,
            cpc,
        }
    }

    /// Records a string observation.
    pub fn update_str(&mut self, value: &str) {
        self.total_count += 1;
        self.cpc.update(value);
    }

    /// Records an arbitrary byte-slice observation.
    pub fn update_bytes(&mut self, value: &[u8]) {
        self.total_count += 1;
        self.cpc.update(value);
    }

    /// Records a null observation.
    pub fn inc_null(&mut self) {
        self.null_count += 1;
        self.total_count += 1;
    }

    /// Merges another `CategoricalColumnProfiler` into `self` via `CpcUnion`.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        let mut union = CpcUnion::new(self.cpc.lg_k())
            .map_err(|err| LakeDiffError::External(format!("cpc union init error: {err}")))?;
        union
            .update(&self.cpc)
            .map_err(|err| LakeDiffError::External(format!("cpc union update error: {err}")))?;
        union
            .update(&other.cpc)
            .map_err(|err| LakeDiffError::External(format!("cpc union update error: {err}")))?;
        self.cpc = union.to_sketch();
        self.null_count += other.null_count;
        self.total_count += other.total_count;
        Ok(())
    }

    #[must_use]
    pub const fn null_count(&self) -> u64 {
        self.null_count
    }

    #[must_use]
    pub const fn total_count(&self) -> u64 {
        self.total_count
    }

    #[must_use]
    pub fn estimate(&self) -> f64 {
        self.cpc.estimate()
    }

    /// Exports a serializable `CategoricalProfile` snapshot.
    #[must_use]
    pub fn to_profile(&self) -> CategoricalProfile {
        CategoricalProfile::from_profiler(self)
    }
}

/// Serializable profile for a full table (used for `--save-profile` / `--baseline`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TableProfile {
    pub row_count: u64,
    pub columns: BTreeMap<String, ColumnProfile>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub vector_profiles: BTreeMap<String, VectorColumnProfile>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stitching_profiles: BTreeMap<String, StitchingProfile>,
}

/// Serializable per-column profile.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ColumnProfile {
    Numeric(NumericProfile),
    Categorical(CategoricalProfile),
}

/// Serializable numeric column profile.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NumericProfile {
    pub welford: WelfordState,
    pub kll_bytes_hex: String,
    pub decile_edges: Vec<f64>,
}

impl NumericProfile {
    /// Builds a `NumericProfile` from a `NumericColumnProfiler`.
    #[must_use]
    pub fn from_profiler(profiler: &NumericColumnProfiler) -> Self {
        let kll_bytes = profiler.kll.serialize();
        let decile_edges = compute_decile_edges(&profiler.kll);
        Self {
            welford: profiler.welford.clone(),
            kll_bytes_hex: encode_hex(&kll_bytes),
            decile_edges,
        }
    }

    /// Decodes the serialized KLL sketch bytes.
    pub fn decode_kll(&self) -> Result<KllSketch<KllFloat<f64>>> {
        let bytes = decode_hex(&self.kll_bytes_hex)?;
        KllSketch::<KllFloat<f64>>::deserialize(&bytes)
            .map_err(|err| LakeDiffError::External(format!("failed to decode KLL sketch: {err}")))
    }
}

/// Serializable categorical column profile.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CategoricalProfile {
    pub null_count: u64,
    pub total_count: u64,
    pub cpc_bytes_hex: String,
    pub ndv_estimate: f64,
}

impl CategoricalProfile {
    /// Builds a `CategoricalProfile` from a `CategoricalColumnProfiler`.
    #[must_use]
    pub fn from_profiler(profiler: &CategoricalColumnProfiler) -> Self {
        let cpc_bytes = profiler.cpc.serialize();
        Self {
            null_count: profiler.null_count,
            total_count: profiler.total_count,
            cpc_bytes_hex: encode_hex(&cpc_bytes),
            ndv_estimate: profiler.cpc.estimate(),
        }
    }

    /// Decodes the serialized CPC sketch bytes.
    pub fn decode_cpc(&self) -> Result<CpcSketch> {
        let bytes = decode_hex(&self.cpc_bytes_hex)?;
        CpcSketch::deserialize(&bytes)
            .map_err(|err| LakeDiffError::External(format!("failed to decode CPC sketch: {err}")))
    }
}

/// Outcome status for distribution drift computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriftStatus {
    Ok,
    Drifted,
    Unknown,
}

/// Numeric distribution drift metrics comparing a baseline profile to a current profile.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NumericDriftMetrics {
    pub status: DriftStatus,
    pub baseline_p50: Option<f64>,
    pub baseline_p95: Option<f64>,
    pub baseline_p99: Option<f64>,
    pub current_p50: Option<f64>,
    pub current_p95: Option<f64>,
    pub current_p99: Option<f64>,
    pub psi: Option<f64>,
    pub ks_stat: Option<f64>,
    pub w1_over_sigma: Option<f64>,
    pub reason: Option<String>,
}

/// Computes KS statistic, normalized Wasserstein-1 (`W1 / sigma_A`), and non-leaky PSI
/// between a baseline and current `NumericProfile`.
#[must_use]
pub fn compute_numeric_drift(
    baseline: &NumericProfile,
    current: &NumericProfile,
) -> NumericDriftMetrics {
    let Ok(kll_a) = baseline.decode_kll() else {
        return unknown_metrics(None, None, "failed to decode baseline KLL sketch");
    };
    let Ok(kll_b) = current.decode_kll() else {
        return unknown_metrics(None, None, "failed to decode current KLL sketch");
    };

    let base_q = query_summary_quantiles(&kll_a);
    let curr_q = query_summary_quantiles(&kll_b);

    if baseline.welford.count < MIN_DRIFT_SAMPLES || current.welford.count < MIN_DRIFT_SAMPLES {
        return unknown_metrics(
            base_q,
            curr_q,
            "insufficient finite samples (< 10) for drift computation",
        );
    }

    let Some(grid) = build_union_grid(&kll_a, &kll_b) else {
        return unknown_metrics(base_q, curr_q, "empty KLL quantile grid");
    };

    let (Ok(Some(cdf_a)), Ok(Some(cdf_b))) = (
        kll_a.cdf(&grid, SearchCriteria::Inclusive),
        kll_b.cdf(&grid, SearchCriteria::Inclusive),
    ) else {
        return unknown_metrics(base_q, curr_q, "failed to evaluate KLL CDF");
    };

    let ks_stat = cdf_a
        .iter()
        .zip(cdf_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let mut w1 = 0.0_f64;
    for i in 0..grid.len().saturating_sub(1) {
        let width = grid[i + 1].into_inner() - grid[i].into_inner();
        w1 += (cdf_a[i] - cdf_b[i]).abs() * width;
    }

    let psi = compute_psi(&kll_a, &kll_b, &baseline.decile_edges);

    let sigma_a = baseline.welford.stddev();
    if sigma_a == 0.0 {
        if w1 == 0.0 {
            return NumericDriftMetrics {
                status: DriftStatus::Ok,
                baseline_p50: base_q.map(|q| q[0]),
                baseline_p95: base_q.map(|q| q[1]),
                baseline_p99: base_q.map(|q| q[2]),
                current_p50: curr_q.map(|q| q[0]),
                current_p95: curr_q.map(|q| q[1]),
                current_p99: curr_q.map(|q| q[2]),
                psi,
                ks_stat: Some(ks_stat),
                w1_over_sigma: Some(0.0),
                reason: None,
            };
        }
        return NumericDriftMetrics {
            status: DriftStatus::Unknown,
            baseline_p50: base_q.map(|q| q[0]),
            baseline_p95: base_q.map(|q| q[1]),
            baseline_p99: base_q.map(|q| q[2]),
            current_p50: curr_q.map(|q| q[0]),
            current_p95: curr_q.map(|q| q[1]),
            current_p99: curr_q.map(|q| q[2]),
            psi,
            ks_stat: Some(ks_stat),
            w1_over_sigma: None,
            reason: Some("baseline standard deviation is zero".to_owned()),
        };
    }

    NumericDriftMetrics {
        status: DriftStatus::Ok,
        baseline_p50: base_q.map(|q| q[0]),
        baseline_p95: base_q.map(|q| q[1]),
        baseline_p99: base_q.map(|q| q[2]),
        current_p50: curr_q.map(|q| q[0]),
        current_p95: curr_q.map(|q| q[1]),
        current_p99: curr_q.map(|q| q[2]),
        psi,
        ks_stat: Some(ks_stat),
        w1_over_sigma: Some(w1 / sigma_a),
        reason: None,
    }
}

/// Computes percentage NDV change `|current - baseline| / baseline * 100.0`.
#[must_use]
pub fn compute_ndv_drift(baseline_ndv: f64, current_ndv: f64) -> Option<f64> {
    if !baseline_ndv.is_finite() || !current_ndv.is_finite() || baseline_ndv < 0.0 {
        return None;
    }
    if baseline_ndv == 0.0 {
        return if current_ndv == 0.0 { Some(0.0) } else { None };
    }
    Some(((current_ndv - baseline_ndv).abs() / baseline_ndv) * 100.0)
}

fn unknown_metrics(
    base_q: Option<[f64; 3]>,
    curr_q: Option<[f64; 3]>,
    reason: &str,
) -> NumericDriftMetrics {
    NumericDriftMetrics {
        status: DriftStatus::Unknown,
        baseline_p50: base_q.map(|q| q[0]),
        baseline_p95: base_q.map(|q| q[1]),
        baseline_p99: base_q.map(|q| q[2]),
        current_p50: curr_q.map(|q| q[0]),
        current_p95: curr_q.map(|q| q[1]),
        current_p99: curr_q.map(|q| q[2]),
        psi: None,
        ks_stat: None,
        w1_over_sigma: None,
        reason: Some(reason.to_owned()),
    }
}

fn query_summary_quantiles(kll: &KllSketch<KllFloat<f64>>) -> Option<[f64; 3]> {
    let qs = kll
        .quantiles(&[0.50, 0.95, 0.99], SearchCriteria::Inclusive)
        .ok()??;
    if qs.len() == 3 {
        Some([qs[0].into_inner(), qs[1].into_inner(), qs[2].into_inner()])
    } else {
        None
    }
}

fn compute_decile_edges(kll: &KllSketch<KllFloat<f64>>) -> Vec<f64> {
    if kll.is_empty() {
        return Vec::new();
    }
    let ranks = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    let Ok(Some(qs)) = kll.quantiles(&ranks, SearchCriteria::Inclusive) else {
        return Vec::new();
    };
    let mut edges: Vec<f64> = qs.into_iter().map(KllFloat::into_inner).collect();
    edges.sort_by(f64::total_cmp);
    edges.dedup();
    edges
}

fn build_union_grid(
    kll_a: &KllSketch<KllFloat<f64>>,
    kll_b: &KllSketch<KllFloat<f64>>,
) -> Option<Vec<KllFloat<f64>>> {
    const STEPS: usize = 200;
    let ranks: Vec<f64> = (0..=STEPS).map(|i| (i as f64) / (STEPS as f64)).collect();
    let qa = kll_a.quantiles(&ranks, SearchCriteria::Inclusive).ok()??;
    let qb = kll_b.quantiles(&ranks, SearchCriteria::Inclusive).ok()??;
    let mut grid = Vec::with_capacity(qa.len() + qb.len());
    grid.extend(qa);
    grid.extend(qb);
    grid.sort();
    grid.dedup();
    if grid.is_empty() { None } else { Some(grid) }
}

fn compute_psi(
    kll_a: &KllSketch<KllFloat<f64>>,
    kll_b: &KllSketch<KllFloat<f64>>,
    baseline_edges: &[f64],
) -> Option<f64> {
    let raw_edges = if baseline_edges.is_empty() {
        compute_decile_edges(kll_a)
    } else {
        baseline_edges.to_vec()
    };

    let mut edges: Vec<KllFloat<f64>> = raw_edges
        .into_iter()
        .filter(|v| v.is_finite())
        .filter_map(|v| KllFloat::<f64>::new(v).ok())
        .collect();
    edges.sort();
    edges.dedup();

    let pmf_a = kll_a.pmf(&edges, SearchCriteria::Inclusive).ok()??;
    let pmf_b = kll_b.pmf(&edges, SearchCriteria::Inclusive).ok()??;

    let mut psi = 0.0_f64;
    for (pa, pb) in pmf_a.iter().zip(pmf_b.iter()) {
        let a = pa.max(PSI_EPSILON);
        let b = pb.max(PSI_EPSILON);
        psi += (b - a) * (b / a).ln();
    }
    Some(psi.max(0.0))
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn decode_hex(hex: &str) -> Result<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return Err(LakeDiffError::External(
            "invalid hex string: odd length".to_owned(),
        ));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for chunk in hex.as_bytes().as_chunks::<2>().0 {
        let s = std::str::from_utf8(chunk)
            .map_err(|err| LakeDiffError::External(format!("invalid hex UTF-8: {err}")))?;
        let byte = u8::from_str_radix(s, 16)
            .map_err(|err| LakeDiffError::External(format!("invalid hex byte `{s}`: {err}")))?;
        out.push(byte);
    }
    Ok(out)
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn profile_from_slice(values: &[f64]) -> NumericProfile {
        let mut profiler = NumericColumnProfiler::new();
        for &v in values {
            profiler.update(v);
        }
        profiler.to_profile()
    }

    #[test]
    fn welford_nan_and_merge() {
        let mut a = WelfordState::default();
        let mut b = WelfordState::default();
        for v in [1.0, 2.0, 3.0, f64::NAN, f64::INFINITY] {
            a.update(v);
        }
        a.inc_null();
        for v in [4.0, 5.0, 6.0] {
            b.update(v);
        }
        a.merge(&b);
        assert_eq!(a.count, 6);
        assert_eq!(a.nan_count, 2);
        assert_eq!(a.null_count, 1);
        assert!((a.mean - 3.5).abs() < 1e-12);
        assert!((a.variance() - 3.5).abs() < 1e-12);
        assert_eq!(a.min, Some(1.0));
        assert_eq!(a.max, Some(6.0));
    }

    #[test]
    fn identical_vs_shifted_distribution_drift() {
        let base_vals: Vec<f64> = (0..1000).map(|i| (i as f64) / 100.0).collect();
        let sigma = {
            let mut w = WelfordState::default();
            for &v in &base_vals {
                w.update(v);
            }
            w.stddev()
        };
        let shifted_vals: Vec<f64> = base_vals.iter().map(|v| v + sigma).collect();

        let base_prof = profile_from_slice(&base_vals);
        let same_prof = profile_from_slice(&base_vals);
        let shift_prof = profile_from_slice(&shifted_vals);

        let self_metrics = compute_numeric_drift(&base_prof, &base_prof);
        assert_eq!(self_metrics.status, DriftStatus::Ok);
        assert!(self_metrics.psi.unwrap() < 1e-6);
        assert!(self_metrics.ks_stat.unwrap() < 1e-6);
        assert!(self_metrics.w1_over_sigma.unwrap() < 1e-6);

        let same_metrics = compute_numeric_drift(&base_prof, &same_prof);
        assert_eq!(same_metrics.status, DriftStatus::Ok);
        assert!(same_metrics.psi.unwrap() < 0.02);
        assert!(same_metrics.ks_stat.unwrap() < 0.035);
        assert!(same_metrics.w1_over_sigma.unwrap() < 0.05);

        let shift_metrics = compute_numeric_drift(&base_prof, &shift_prof);
        assert_eq!(shift_metrics.status, DriftStatus::Ok);
        assert!(shift_metrics.psi.unwrap() > 0.5);
        assert!(shift_metrics.ks_stat.unwrap() > 0.2);
        assert!((shift_metrics.w1_over_sigma.unwrap() - 1.0).abs() < 0.05);
    }

    #[test]
    fn unknown_when_insufficient_samples_or_zero_sigma() {
        let small = profile_from_slice(&[1.0, 2.0, 3.0]);
        let large = profile_from_slice(&(0..20).map(f64::from).collect::<Vec<_>>());
        let m1 = compute_numeric_drift(&small, &large);
        assert_eq!(m1.status, DriftStatus::Unknown);
        assert!(m1.psi.is_none());

        let const_a = profile_from_slice(&vec![5.0; 50]);
        let non_const_b = profile_from_slice(&(0..50).map(f64::from).collect::<Vec<_>>());
        let m2 = compute_numeric_drift(&const_a, &non_const_b);
        assert_eq!(m2.status, DriftStatus::Unknown);
        assert!(m2.w1_over_sigma.is_none());

        let const_b = profile_from_slice(&vec![5.0; 50]);
        let m3 = compute_numeric_drift(&const_a, &const_b);
        assert_eq!(m3.status, DriftStatus::Ok);
        assert_eq!(m3.w1_over_sigma, Some(0.0));
    }

    #[test]
    fn table_profile_json_round_trip() {
        let mut num = NumericColumnProfiler::new();
        for i in 0..100 {
            num.update(f64::from(i));
        }
        let mut cat = CategoricalColumnProfiler::new();
        for i in 0..50 {
            cat.update_str(&format!("val_{}", i % 10));
        }
        cat.inc_null();

        let mut columns = BTreeMap::new();
        columns.insert(
            "amount".to_owned(),
            ColumnProfile::Numeric(num.to_profile()),
        );
        columns.insert(
            "status".to_owned(),
            ColumnProfile::Categorical(cat.to_profile()),
        );
        let profile = TableProfile {
            row_count: 100,
            columns,
            ..Default::default()
        };

        let json = serde_json::to_string_pretty(&profile).unwrap();
        let decoded: TableProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(profile, decoded);

        if let ColumnProfile::Categorical(c) = &decoded.columns["status"] {
            let cpc = c.decode_cpc().unwrap();
            assert!((cpc.estimate() - 10.0).abs() <= 2.0);
        } else {
            panic!("expected categorical profile");
        }
    }

    #[test]
    fn ndv_drift_computation() {
        assert_eq!(compute_ndv_drift(100.0, 125.0), Some(25.0));
        assert_eq!(compute_ndv_drift(0.0, 0.0), Some(0.0));
        assert_eq!(compute_ndv_drift(0.0, 10.0), None);
    }

    proptest! {
        #[test]
        fn prop_welford_merge_matches_single_pass(
            xs in prop::collection::vec(-1e4f64..1e4f64, 1..100),
            ys in prop::collection::vec(-1e4f64..1e4f64, 1..100),
        ) {
            let mut combined = WelfordState::default();
            let mut left = WelfordState::default();
            let mut right = WelfordState::default();
            for &x in &xs {
                combined.update(x);
                left.update(x);
            }
            for &y in &ys {
                combined.update(y);
                right.update(y);
            }
            left.merge(&right);
            prop_assert_eq!(left.count, combined.count);
            prop_assert!((left.mean - combined.mean).abs() < 1e-9);
            prop_assert!((left.variance() - combined.variance()).abs() < 1e-6);
        }
    }

    #[test]
    fn exact_float_sum_is_permutation_invariant_across_catastrophic_cancellation() {
        let mut forward = WelfordState::default();
        let mut reversed = WelfordState::default();
        let mut vals = vec![1e16_f64];
        vals.extend(std::iter::repeat_n(1.0_f64, 16));
        vals.push(-1e16_f64);
        for &v in &vals {
            forward.update(v);
        }
        for &v in vals.iter().rev() {
            reversed.update(v);
        }
        assert_eq!(forward.exact_sum(), 16.0);
        assert_eq!(reversed.exact_sum(), 16.0);
        assert_eq!(
            forward.exact_sum().to_bits(),
            reversed.exact_sum().to_bits()
        );
    }
}
