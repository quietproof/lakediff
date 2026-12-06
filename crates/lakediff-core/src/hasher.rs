use std::collections::HashMap;
use std::sync::{Arc, Weak};

use arrow_array::types::{
    ArrowDictionaryKeyType, ArrowPrimitiveType, Int8Type, Int16Type, Int32Type, Int64Type,
    RunEndIndexType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array, Decimal32Array,
    Decimal64Array, Decimal128Array, Decimal256Array, DictionaryArray, DurationMicrosecondArray,
    DurationMillisecondArray, DurationNanosecondArray, DurationSecondArray, FixedSizeBinaryArray,
    FixedSizeListArray, Float16Array, Float32Array, Float64Array, GenericListArray,
    GenericListViewArray, Int8Array, Int16Array, Int32Array, Int64Array, IntervalDayTimeArray,
    IntervalMonthDayNanoArray, IntervalYearMonthArray, LargeBinaryArray, LargeListArray,
    LargeListViewArray, LargeStringArray, ListArray, ListViewArray, MapArray, OffsetSizeTrait,
    PrimitiveArray, RecordBatch, RunArray, StringArray, StringViewArray, StructArray,
    Time32MillisecondArray, Time32SecondArray, Time64MicrosecondArray, Time64NanosecondArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_buffer::{ArrowNativeType, i256};
use arrow_schema::{DataType, Field, IntervalUnit, TimeUnit};
use twox_hash::xxhash3_128::Hasher as Xxh3_128;

use crate::canonical::{
    IntervalValue, TzKind, canonical_date_ms, canonical_decimal_parts, canonical_decimal128_parts,
    canonical_duration_ns, canonical_f64_bits_counted, canonical_interval_parts, canonical_time_ns,
    canonical_timestamp_ns, classify_tz, is_variant_field,
};
use crate::error::{LakeDiffError, Result};
use crate::schema::{AlignedColumn, ColumnAlignSource, SchemaAlignmentPlan};
use crate::spill::{InFlightRecord, RowLoc, RowOffsetOrigin};

/// Initial 128-bit seed for column-major row and key hash accumulators.
pub const ROW_INIT_SEED: u128 = 0x517c_c1b7_2722_0a95_9e37_79b9_7f4a_7c15;
const K_ACC: u128 = 0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835;
const NULL_SEED: u128 = 0x243f_6a88_85a3_08d3_1319_8a2e_0370_7344;

const TYPE_TAG_BOOL: u128 = 0x1000_0000_0000_0001_0000_0000_0000_0001;
const TYPE_TAG_INT: u128 = 0x1000_0000_0000_0002_0000_0000_0000_0002;
const TYPE_TAG_F64: u128 = 0x1000_0000_0000_0004_0000_0000_0000_0004;
const TYPE_TAG_DATE: u128 = 0x1000_0000_0000_0005_0000_0000_0000_0005;
const TYPE_TAG_TS: u128 = 0x1000_0000_0000_0006_0000_0000_0000_0006;
const TYPE_TAG_LIST: u128 = 0x1000_0000_0000_0007_0000_0000_0000_0007;
const TYPE_TAG_STRUCT: u128 = 0x1000_0000_0000_0008_0000_0000_0000_0008;
const TYPE_TAG_MAP: u128 = 0x1000_0000_0000_0009_0000_0000_0000_0009;
const TYPE_TAG_TIME: u128 = 0x1000_0000_0000_000a_0000_0000_0000_000a;
const TYPE_TAG_DURATION: u128 = 0x1000_0000_0000_000b_0000_0000_0000_000b;
const TYPE_TAG_INTERVAL: u128 = 0x1000_0000_0000_000c_0000_0000_0000_000c;
const TYPE_TAG_VARIANT_NULL: u128 = 0x1000_0000_0000_000d_0000_0000_0000_000d;
const TYPE_TAG_VARIANT_OBJ: u64 = 0x2000_0000_0000_0005;
const TYPE_TAG_VARIANT_ARR: u64 = 0x2000_0000_0000_0006;
const TYPE_TAG_VARIANT_UUID: u64 = 0x2000_0000_0000_0007;
const MAX_VARIANT_DEPTH: usize = 128;

const TYPE_TAG_STR_64: u64 = 0x2000_0000_0000_0001;
const TYPE_TAG_BIN_64: u64 = 0x2000_0000_0000_0002;
const TYPE_TAG_DEC_64: u64 = 0x2000_0000_0000_0003;
const TYPE_TAG_INTERVAL_64: u64 = 0x2000_0000_0000_0004;

const DICT_MEMO_CAP: usize = 16;

#[derive(Debug)]
struct DictMemoEntry {
    weak: Weak<dyn Array>,
    hashes: Vec<u128>,
    canon: Vec<u8>,
}

/// Bounded dictionary-page hash cache keyed by `(values_ptr, values_len, col_ordinal_seed)`.
#[derive(Debug, Default)]
pub struct DictMemo(HashMap<(usize, usize, u128), DictMemoEntry>);

impl DictMemo {
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

const LIST_ELEM_SALT: u128 = 0x6a09_e667_f3bc_c908_bb67_ae85_84ca_a73b;
const MAP_KEY_SALT: u128 = 0x3c6e_f372_fe94_f82b_a54f_f53a_5f1d_36f1;
const MAP_VAL_SALT: u128 = 0x510e_527f_ade6_82d1_9b05_688c_2b3e_6c1f;

/// Branchless 128-bit bijective mixer.
#[must_use]
#[inline]
pub const fn mix128(mut x: u128) -> u128 {
    x ^= x >> 64;
    x = x.wrapping_mul(0xd6e8_feb8_6659_fd93_9e37_79b9_7f4a_7c15);
    x ^= x >> 64;
    x = x.wrapping_mul(0xa076_1d64_78bd_642f_bf58_476d_1ce4_e5b9);
    x ^= x >> 64;
    x
}

/// Fold a 128-bit canonical row hash into a deterministic 64-bit value hash.
///
/// Combines `(lo, hi)` asymmetrically via golden-ratio multiplication followed by Stafford's
/// Mix13 finalizer so upper/lower bits never cancel algebraically.
#[must_use]
#[inline]
pub const fn fold_u128_to_u64(h: u128) -> u64 {
    let lo = h as u64;
    let hi = (h >> 64) as u64;
    let mut z = lo.wrapping_add(hi.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Canonical scalar representation for missing-column / `initial_default` hashing.
///
/// Each variant hashes bit-for-bit identically to its corresponding Arrow array element
/// under [`hash_array_into`].
#[derive(Debug, Clone, PartialEq)]
pub enum DefaultScalar {
    Null,
    Bool(bool),
    Int(i128),
    UInt(u128),
    Float32(f32),
    Float64(f64),
    Decimal { unscaled: i256, scale: i8 },
    String(String),
    Binary(Vec<u8>),
    DateDays(i64),
    TimestampNs { nanos: i128, tz: TzKind },
    List(Vec<DefaultScalar>),
    Struct(Vec<(String, DefaultScalar)>),
    Map(Vec<(DefaultScalar, DefaultScalar)>),
}

impl DefaultScalar {
    /// Construct a canonical decimal scalar from a 128-bit unscaled value and scale.
    #[must_use]
    pub fn decimal128(unscaled: i128, scale: i8) -> Self {
        Self::Decimal {
            unscaled: i256::from_i128(unscaled),
            scale,
        }
    }

    /// Construct a canonical timestamp scalar from a value, [`TimeUnit`], and [`TzKind`].
    #[must_use]
    pub fn timestamp_from_unit(value: i64, unit: TimeUnit, tz: TzKind) -> Self {
        Self::TimestampNs {
            nanos: canonical_timestamp_ns(value, unit),
            tz,
        }
    }
}

/// Source for one logical column in [`ColumnarHasher::hash_columns_with_defaults`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColumnInput<'a> {
    BatchCol(usize),
    Default(&'a DefaultScalar),
}

/// Canonical column hash specification pairing a canonical name with either a batch column or default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColumnHashSpec<'a> {
    pub canonical_name: &'a str,
    pub input: ColumnInput<'a>,
}

/// Source specification for one compiled column in a [`CompiledHashPlan`].
#[derive(Debug, Clone, PartialEq)]
pub enum CompiledColumnSource {
    Column {
        source_name: String,
        missing_fallback: Option<DefaultScalar>,
    },
    Default(DefaultScalar),
}

/// Pre-sorted column entry with precomputed `col_ordinal_seed` for column-major hashing.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledHashColumn {
    pub canonical_name: String,
    pub col_ordinal_seed: u128,
    pub source: CompiledColumnSource,
}

/// Precompiled key and value column plans sorted canonically once per diff/snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledHashPlan {
    pub key_columns: Vec<CompiledHashColumn>,
    pub value_columns: Vec<CompiledHashColumn>,
}

fn compile_aligned_columns(
    cols: &[AlignedColumn],
    use_left: bool,
    missing_fallback: Option<DefaultScalar>,
) -> Vec<CompiledHashColumn> {
    let mut order: Vec<(usize, &AlignedColumn)> = cols.iter().enumerate().collect();
    order.sort_unstable_by(|a, b| {
        a.1.canonical_name
            .cmp(&b.1.canonical_name)
            .then(a.0.cmp(&b.0))
    });
    order
        .into_iter()
        .enumerate()
        .map(|(ordinal, (_, col))| {
            let col_ordinal_seed = mix128(Xxh3_128::oneshot_with_seed(
                ordinal as u64,
                col.canonical_name.as_bytes(),
            ));
            let src = if use_left { &col.left } else { &col.right };
            let source = match src {
                ColumnAlignSource::Present { field_name, .. } => CompiledColumnSource::Column {
                    source_name: field_name.clone(),
                    missing_fallback: missing_fallback.clone(),
                },
                ColumnAlignSource::Default(scalar) => CompiledColumnSource::Default(scalar.clone()),
            };
            CompiledHashColumn {
                canonical_name: col.canonical_name.clone(),
                col_ordinal_seed,
                source,
            }
        })
        .collect()
}

fn compile_snapshot_columns(cols: &[String]) -> Vec<CompiledHashColumn> {
    let mut order: Vec<(usize, &str)> = cols
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s.as_str()))
        .collect();
    order.sort_unstable_by(|a, b| a.1.cmp(b.1).then(a.0.cmp(&b.0)));
    order
        .into_iter()
        .enumerate()
        .map(|(ordinal, (_, name))| {
            let col_ordinal_seed =
                mix128(Xxh3_128::oneshot_with_seed(ordinal as u64, name.as_bytes()));
            CompiledHashColumn {
                canonical_name: name.to_owned(),
                col_ordinal_seed,
                source: CompiledColumnSource::Column {
                    source_name: name.to_owned(),
                    missing_fallback: None,
                },
            }
        })
        .collect()
}

impl CompiledHashPlan {
    /// Compile a reusable [`CompiledHashPlan`] from a [`SchemaAlignmentPlan`].
    ///
    /// Key columns require physical presence (`missing_fallback: None`), whereas aligned
    /// non-key value columns missing from an individual part file fall back to `DefaultScalar::Null`.
    #[must_use]
    pub fn from_alignment(plan: &SchemaAlignmentPlan, use_left: bool) -> Self {
        Self {
            key_columns: compile_aligned_columns(&plan.key_columns, use_left, None),
            value_columns: compile_aligned_columns(
                &plan.value_columns,
                use_left,
                Some(DefaultScalar::Null),
            ),
        }
    }

    /// Compile a reusable [`CompiledHashPlan`] for `lakediff snapshot` scans.
    #[must_use]
    pub fn for_snapshot(key_cols: &[String], value_cols: &[String]) -> Self {
        Self {
            key_columns: compile_snapshot_columns(key_cols),
            value_columns: compile_snapshot_columns(value_cols),
        }
    }
}

#[inline]
fn mix_col_into_acc(acc: &mut [u128], col_hashes: &[u128], col_ordinal_seed: u128) {
    let n = acc.len().min(col_hashes.len());
    let mut acc_chunks = acc[..n].chunks_exact_mut(4);
    let mut col_chunks = col_hashes[..n].chunks_exact(4);
    for (a, c) in acc_chunks.by_ref().zip(col_chunks.by_ref()) {
        a[0] = mix128(a[0].wrapping_mul(K_ACC) ^ c[0].wrapping_add(col_ordinal_seed));
        a[1] = mix128(a[1].wrapping_mul(K_ACC) ^ c[1].wrapping_add(col_ordinal_seed));
        a[2] = mix128(a[2].wrapping_mul(K_ACC) ^ c[2].wrapping_add(col_ordinal_seed));
        a[3] = mix128(a[3].wrapping_mul(K_ACC) ^ c[3].wrapping_add(col_ordinal_seed));
    }
    for (a, &c) in acc_chunks
        .into_remainder()
        .iter_mut()
        .zip(col_chunks.remainder())
    {
        *a = mix128(a.wrapping_mul(K_ACC) ^ c.wrapping_add(col_ordinal_seed));
    }
}

#[inline]
fn mix_scalar_into_acc(acc: &mut [u128], folded_scalar: u128) {
    let mut chunks = acc.chunks_exact_mut(4);
    for a in chunks.by_ref() {
        a[0] = mix128(a[0].wrapping_mul(K_ACC) ^ folded_scalar);
        a[1] = mix128(a[1].wrapping_mul(K_ACC) ^ folded_scalar);
        a[2] = mix128(a[2].wrapping_mul(K_ACC) ^ folded_scalar);
        a[3] = mix128(a[3].wrapping_mul(K_ACC) ^ folded_scalar);
    }
    for a in chunks.into_remainder() {
        *a = mix128(a.wrapping_mul(K_ACC) ^ folded_scalar);
    }
}

/// Reusable column-major hasher accumulator for both Path A batch hashing and Path B 1-col scans.
#[derive(Debug, Default)]
pub struct ColumnMajorAccumulator {
    pk_hashes: Vec<u128>,
    val_acc: Vec<u128>,
    col_scratch: Vec<u128>,
    canonicalized_float_count: u64,
    dict_memo: DictMemo,
}

impl ColumnMajorAccumulator {
    /// Fold one physical Arrow array column into `acc` using explicit disjoint buffers.
    pub(crate) fn fold_array_with(
        col_scratch: &mut Vec<u128>,
        dict_memo: &mut DictMemo,
        canon_count: &mut u64,
        acc: &mut [u128],
        array: &dyn Array,
        col_ordinal_seed: u128,
    ) -> Result<()> {
        if array.len() != acc.len() {
            return Err(LakeDiffError::InvalidContract(format!(
                "column array length ({}) != accumulator length ({})",
                array.len(),
                acc.len()
            )));
        }
        if acc.is_empty() {
            return Ok(());
        }
        col_scratch.resize(acc.len(), 0);
        hash_array_into_inner(
            array,
            &mut col_scratch[..acc.len()],
            col_ordinal_seed,
            None,
            canon_count,
            Some(dict_memo),
        )?;
        mix_col_into_acc(acc, &col_scratch[..acc.len()], col_ordinal_seed);
        Ok(())
    }

    /// Fold one physical Arrow array column into `acc`.
    pub fn fold_array_into(
        &mut self,
        acc: &mut [u128],
        array: &dyn Array,
        col_ordinal_seed: u128,
    ) -> Result<()> {
        Self::fold_array_with(
            &mut self.col_scratch,
            &mut self.dict_memo,
            &mut self.canonicalized_float_count,
            acc,
            array,
            col_ordinal_seed,
        )
    }

    /// Fold a constant [`DefaultScalar`] column across every row in `acc`.
    pub fn fold_default_into(
        acc: &mut [u128],
        scalar: &DefaultScalar,
        col_ordinal_seed: u128,
        canon_count: &mut u64,
    ) {
        if acc.is_empty() {
            return;
        }
        let mut per_row_canon = 0u64;
        let scalar_hash = hash_scalar_128_counted(scalar, col_ordinal_seed, &mut per_row_canon);
        *canon_count = canon_count.saturating_add(per_row_canon.saturating_mul(acc.len() as u64));
        let folded_scalar = scalar_hash.wrapping_add(col_ordinal_seed);
        mix_scalar_into_acc(acc, folded_scalar);
    }

    /// Hash a 1-element Arrow array (DuckLake Path B constant-array parity, P2-2) and broadcast across `acc`.
    pub fn fold_single_element_array_into(
        acc: &mut [u128],
        single_elem_array: &dyn Array,
        col_ordinal_seed: u128,
        canon_count: &mut u64,
    ) -> Result<()> {
        if single_elem_array.len() != 1 {
            return Err(LakeDiffError::InvalidContract(format!(
                "fold_single_element_array_into requires a 1-element array, got {}",
                single_elem_array.len()
            )));
        }
        if acc.is_empty() {
            return Ok(());
        }
        let mut single = [0u128; 1];
        let mut per_row_canon = 0u64;
        hash_array_into_inner(
            single_elem_array,
            &mut single,
            col_ordinal_seed,
            None,
            &mut per_row_canon,
            None,
        )?;
        *canon_count = canon_count.saturating_add(per_row_canon.saturating_mul(acc.len() as u64));
        let folded = single[0].wrapping_add(col_ordinal_seed);
        mix_scalar_into_acc(acc, folded);
        Ok(())
    }

    /// Drain and reset the canonicalized float count accumulated since the last call.
    #[must_use]
    pub fn take_canonicalized_float_count(&mut self) -> u64 {
        std::mem::take(&mut self.canonicalized_float_count)
    }

    fn hash_field_array_into(
        field: &arrow_schema::Field,
        array: &dyn Array,
        out: &mut [u128],
        col_ordinal_seed: u128,
        canon_count: &mut u64,
        dict_memo: &mut DictMemo,
    ) -> Result<()> {
        if is_variant_field(field) {
            let mut stats = VariantHashStats::default();
            let res = hash_variant_array_into(array, out, col_ordinal_seed, &mut stats);
            *canon_count = canon_count.saturating_add(stats.canonicalized_float_count);
            res
        } else {
            hash_array_into_inner(
                array,
                out,
                col_ordinal_seed,
                None,
                canon_count,
                Some(dict_memo),
            )
        }
    }

    fn fold_plan_columns(
        cols: &[CompiledHashColumn],
        batch: &RecordBatch,
        schema: &arrow_schema::Schema,
        acc: &mut [u128],
        col_scratch: &mut Vec<u128>,
        dict_memo: &mut DictMemo,
        canon_count: &mut u64,
    ) -> Result<()> {
        for col in cols {
            match &col.source {
                CompiledColumnSource::Column {
                    source_name,
                    missing_fallback,
                } => match schema.index_of(source_name) {
                    Ok(idx) => {
                        let array = batch.column(idx).as_ref();
                        if array.len() != acc.len() {
                            return Err(LakeDiffError::InvalidContract(format!(
                                "column array length ({}) != accumulator length ({})",
                                array.len(),
                                acc.len()
                            )));
                        }
                        if !acc.is_empty() {
                            col_scratch.resize(acc.len(), 0);
                            Self::hash_field_array_into(
                                schema.field(idx),
                                array,
                                &mut col_scratch[..acc.len()],
                                col.col_ordinal_seed,
                                canon_count,
                                dict_memo,
                            )?;
                            mix_col_into_acc(acc, &col_scratch[..acc.len()], col.col_ordinal_seed);
                        }
                    }
                    Err(_) => match missing_fallback {
                        Some(scalar) => {
                            Self::fold_default_into(acc, scalar, col.col_ordinal_seed, canon_count);
                        }
                        None => {
                            return Err(LakeDiffError::SchemaIncompatible(format!(
                                "expected column `{source_name}` (canonical `{}`) missing from batch schema",
                                col.canonical_name
                            )));
                        }
                    },
                },
                CompiledColumnSource::Default(scalar) => {
                    Self::fold_default_into(acc, scalar, col.col_ordinal_seed, canon_count);
                }
            }
        }
        Ok(())
    }

    /// Hash `batch` column-major according to `plan` and append [`InFlightRecord`]s into `out`.
    pub fn hash_batch_into_records(
        &mut self,
        plan: &CompiledHashPlan,
        batch: &RecordBatch,
        file_idx: u32,
        row_offsets: &RowOffsetOrigin,
        out: &mut Vec<InFlightRecord>,
    ) -> Result<()> {
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(());
        }
        let Self {
            pk_hashes,
            val_acc,
            col_scratch,
            canonicalized_float_count,
            dict_memo,
        } = self;

        pk_hashes.resize(num_rows, ROW_INIT_SEED);
        pk_hashes.fill(ROW_INIT_SEED);
        val_acc.resize(num_rows, ROW_INIT_SEED);
        val_acc.fill(ROW_INIT_SEED);

        let schema = batch.schema();
        Self::fold_plan_columns(
            &plan.key_columns,
            batch,
            &schema,
            &mut pk_hashes[..num_rows],
            col_scratch,
            dict_memo,
            canonicalized_float_count,
        )?;
        Self::fold_plan_columns(
            &plan.value_columns,
            batch,
            &schema,
            &mut val_acc[..num_rows],
            col_scratch,
            dict_memo,
            canonicalized_float_count,
        )?;

        out.reserve(num_rows);
        for (row_i, (&pk_hash, &val_raw)) in pk_hashes[..num_rows]
            .iter()
            .zip(val_acc[..num_rows].iter())
            .enumerate()
        {
            out.push(InFlightRecord {
                pk_hash,
                val_hash: fold_u128_to_u64(val_raw),
                loc: RowLoc {
                    file_idx,
                    row_offset: row_offsets.row_offset(row_i),
                },
            });
        }
        Ok(())
    }
}

/// Stateless columnar row hasher with reusable scratch buffers.
///
/// Produces canonical 128-bit row hashes that are invariant to:
/// - Physical column order in the [`RecordBatch`]
/// - Arrow encoding (`Dictionary`, `RunEndEncoded`, `Utf8`/`LargeUtf8`/`Utf8View`, etc.)
/// - IEEE-754 signed zero / NaN payload differences
/// - Decimal scale / trailing-zero differences
/// - Timestamp unit differences and `Date32` vs `Date64`
/// - `Map` entry ordering
#[derive(Debug, Default)]
pub struct ColumnarHasher {
    row_hashes: Vec<u128>,
    col_hashes: Vec<u128>,
    val_hashes: Vec<u64>,
    canonicalized_float_count: u64,
    dict_memo: DictMemo,
}

impl ColumnarHasher {
    /// Create a new [`ColumnarHasher`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of floating-point values canonicalized (`-0.0` or `NaN`) by this hasher
    /// since creation or the last [`ColumnarHasher::reset_canonicalized_float_count`] call.
    #[must_use]
    pub const fn canonicalized_float_count(&self) -> u64 {
        self.canonicalized_float_count
    }

    /// Reset the accumulated canonicalized float count to zero.
    pub const fn reset_canonicalized_float_count(&mut self) {
        self.canonicalized_float_count = 0;
    }

    /// Adds a float-canonicalization count computed on a worker hasher.
    pub const fn add_canonicalized_float_count(&mut self, count: u64) {
        self.canonicalized_float_count = self.canonicalized_float_count.saturating_add(count);
    }

    /// Hash the specified columns of `batch` into canonical 128-bit row hashes.
    ///
    /// `col_indices` and `canonical_col_names` must have equal length. Columns are sorted
    /// canonically by `canonical_col_names` before folding, so physical column reordering
    /// yields identical row hashes.
    pub fn hash_columns(
        &mut self,
        batch: &RecordBatch,
        col_indices: &[usize],
        canonical_col_names: &[&str],
    ) -> Result<&[u128]> {
        self.compute_row_hashes_from_indices(batch, col_indices, canonical_col_names)?;
        Ok(&self.row_hashes)
    }

    /// Hash the specified columns of `batch` into canonical 64-bit value hashes.
    pub fn hash_columns_u64(
        &mut self,
        batch: &RecordBatch,
        col_indices: &[usize],
        canonical_col_names: &[&str],
    ) -> Result<&[u64]> {
        self.compute_row_hashes_from_indices(batch, col_indices, canonical_col_names)?;
        self.fill_val_hashes();
        Ok(&self.val_hashes)
    }

    /// Hash a mixed set of present batch columns and missing [`DefaultScalar`] columns
    /// into canonical 128-bit row hashes.
    ///
    /// Present and default columns are sorted together in a single canonical pass by
    /// `canonical_name`, guaranteeing bit-exact equivalence with physical default columns.
    pub fn hash_columns_with_defaults(
        &mut self,
        batch: &RecordBatch,
        specs: &[ColumnHashSpec<'_>],
    ) -> Result<&[u128]> {
        self.compute_row_hashes_from_specs(batch, specs)?;
        Ok(&self.row_hashes)
    }

    /// Hash a mixed set of present batch columns and missing [`DefaultScalar`] columns
    /// into canonical 64-bit value hashes.
    pub fn hash_columns_with_defaults_u64(
        &mut self,
        batch: &RecordBatch,
        specs: &[ColumnHashSpec<'_>],
    ) -> Result<&[u64]> {
        self.compute_row_hashes_from_specs(batch, specs)?;
        self.fill_val_hashes();
        Ok(&self.val_hashes)
    }

    fn fill_val_hashes(&mut self) {
        self.val_hashes.clear();
        self.val_hashes
            .extend(self.row_hashes.iter().copied().map(fold_u128_to_u64));
    }

    fn compute_row_hashes_from_indices(
        &mut self,
        batch: &RecordBatch,
        col_indices: &[usize],
        canonical_col_names: &[&str],
    ) -> Result<()> {
        if col_indices.len() != canonical_col_names.len() {
            return Err(LakeDiffError::InvalidContract(format!(
                "col_indices length ({}) != canonical_col_names length ({})",
                col_indices.len(),
                canonical_col_names.len()
            )));
        }

        let num_rows = batch.num_rows();
        self.row_hashes.resize(num_rows, ROW_INIT_SEED);
        self.row_hashes.fill(ROW_INIT_SEED);

        if num_rows == 0 || col_indices.is_empty() {
            return Ok(());
        }

        let mut order: Vec<(usize, &str)> = col_indices
            .iter()
            .copied()
            .zip(canonical_col_names.iter().copied())
            .collect();
        order.sort_unstable_by(|a, b| a.1.cmp(b.1).then(a.0.cmp(&b.0)));

        self.col_hashes.resize(num_rows, 0);
        let mut batch_canon: u64 = 0;

        for (ordinal, (col_idx, col_name)) in order.into_iter().enumerate() {
            if col_idx >= batch.num_columns() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "column index {col_idx} out of bounds for batch with {} columns",
                    batch.num_columns()
                )));
            }
            let col_ordinal_seed = mix128(Xxh3_128::oneshot_with_seed(
                ordinal as u64,
                col_name.as_bytes(),
            ));
            let col = batch.column(col_idx);
            ColumnMajorAccumulator::hash_field_array_into(
                batch.schema_ref().field(col_idx),
                col.as_ref(),
                &mut self.col_hashes[..num_rows],
                col_ordinal_seed,
                &mut batch_canon,
                &mut self.dict_memo,
            )?;

            mix_col_into_acc(
                &mut self.row_hashes[..num_rows],
                &self.col_hashes[..num_rows],
                col_ordinal_seed,
            );
        }

        self.canonicalized_float_count = self.canonicalized_float_count.saturating_add(batch_canon);
        Ok(())
    }

    fn compute_row_hashes_from_specs(
        &mut self,
        batch: &RecordBatch,
        specs: &[ColumnHashSpec<'_>],
    ) -> Result<()> {
        let num_rows = batch.num_rows();
        self.row_hashes.resize(num_rows, ROW_INIT_SEED);
        self.row_hashes.fill(ROW_INIT_SEED);

        if num_rows == 0 || specs.is_empty() {
            return Ok(());
        }

        let mut order: Vec<(usize, &ColumnHashSpec<'_>)> = specs.iter().enumerate().collect();
        order.sort_unstable_by(|a, b| {
            a.1.canonical_name
                .cmp(b.1.canonical_name)
                .then(a.0.cmp(&b.0))
        });

        self.col_hashes.resize(num_rows, 0);
        let mut batch_canon: u64 = 0;

        for (ordinal, (_, spec)) in order.into_iter().enumerate() {
            let col_ordinal_seed = mix128(Xxh3_128::oneshot_with_seed(
                ordinal as u64,
                spec.canonical_name.as_bytes(),
            ));
            match spec.input {
                ColumnInput::BatchCol(col_idx) => {
                    if col_idx >= batch.num_columns() {
                        return Err(LakeDiffError::InvalidContract(format!(
                            "column index {col_idx} out of bounds for batch with {} columns",
                            batch.num_columns()
                        )));
                    }
                    let col = batch.column(col_idx);
                    ColumnMajorAccumulator::hash_field_array_into(
                        batch.schema_ref().field(col_idx),
                        col.as_ref(),
                        &mut self.col_hashes[..num_rows],
                        col_ordinal_seed,
                        &mut batch_canon,
                        &mut self.dict_memo,
                    )?;
                    mix_col_into_acc(
                        &mut self.row_hashes[..num_rows],
                        &self.col_hashes[..num_rows],
                        col_ordinal_seed,
                    );
                }
                ColumnInput::Default(scalar) => {
                    let mut per_row_canon: u64 = 0;
                    let scalar_hash =
                        hash_scalar_128_counted(scalar, col_ordinal_seed, &mut per_row_canon);
                    batch_canon =
                        batch_canon.saturating_add(per_row_canon.saturating_mul(num_rows as u64));
                    let folded_scalar = scalar_hash.wrapping_add(col_ordinal_seed);
                    mix_scalar_into_acc(&mut self.row_hashes[..num_rows], folded_scalar);
                }
            }
        }

        self.canonicalized_float_count = self.canonicalized_float_count.saturating_add(batch_canon);
        Ok(())
    }
}

/// Hash a [`DefaultScalar`] into the exact 128-bit canonical digest produced by [`hash_array_into`].
#[must_use]
pub fn hash_scalar_128(scalar: &DefaultScalar, null_sentinel: u128) -> u128 {
    let mut ignored = 0u64;
    hash_scalar_128_counted(scalar, null_sentinel, &mut ignored)
}

fn hash_scalar_128_counted(
    scalar: &DefaultScalar,
    null_sentinel: u128,
    canon_count: &mut u64,
) -> u128 {
    match scalar {
        DefaultScalar::Null => NULL_SEED ^ null_sentinel,
        DefaultScalar::Bool(b) => mix128(TYPE_TAG_BOOL ^ u128::from(*b)),
        DefaultScalar::Int(v) => mix128(TYPE_TAG_INT ^ (*v as u128)),
        DefaultScalar::UInt(v) => mix128(TYPE_TAG_INT ^ *v),
        DefaultScalar::Float32(v) => {
            let (bits, canon) = canonical_f64_bits_counted(f64::from(*v));
            if canon {
                *canon_count += 1;
            }
            mix128(TYPE_TAG_F64 ^ u128::from(bits))
        }
        DefaultScalar::Float64(v) => {
            let (bits, canon) = canonical_f64_bits_counted(*v);
            if canon {
                *canon_count += 1;
            }
            mix128(TYPE_TAG_F64 ^ u128::from(bits))
        }
        DefaultScalar::Decimal { unscaled, scale } => hash_decimal_128(*unscaled, *scale),
        DefaultScalar::String(s) => hash_bytes_128(TYPE_TAG_STR_64, s.as_bytes()),
        DefaultScalar::Binary(b) => hash_bytes_128(TYPE_TAG_BIN_64, b),
        DefaultScalar::DateDays(d) => {
            mix128(TYPE_TAG_DATE ^ (canonical_date_ms(*d, false) as u128))
        }
        DefaultScalar::TimestampNs { nanos, .. } => mix128(TYPE_TAG_TS ^ (*nanos as u128)),
        DefaultScalar::List(elems) => {
            let elem_sentinel = null_sentinel ^ LIST_ELEM_SALT;
            let elem_hashes: Vec<u128> = elems
                .iter()
                .map(|e| hash_scalar_128_counted(e, elem_sentinel, canon_count))
                .collect();
            fold_list_slice(&elem_hashes)
        }
        DefaultScalar::Struct(fields) => {
            let mut sorted: Vec<(&str, &DefaultScalar)> =
                fields.iter().map(|(n, v)| (n.as_str(), v)).collect();
            sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));

            let mut acc = TYPE_TAG_STRUCT;
            for (ordinal, (name, val)) in sorted.into_iter().enumerate() {
                let field_seed =
                    mix128(Xxh3_128::oneshot_with_seed(ordinal as u64, name.as_bytes()));
                let ch = hash_scalar_128_counted(val, field_seed, canon_count);
                acc = mix128(acc.wrapping_mul(K_ACC) ^ ch.wrapping_add(field_seed));
            }
            acc
        }
        DefaultScalar::Map(entries) => {
            let key_sentinel = null_sentinel ^ MAP_KEY_SALT;
            let val_sentinel = null_sentinel ^ MAP_VAL_SALT;
            let mut pairs: Vec<(u128, u128)> = entries
                .iter()
                .map(|(k, v)| {
                    (
                        hash_scalar_128_counted(k, key_sentinel, canon_count),
                        hash_scalar_128_counted(v, val_sentinel, canon_count),
                    )
                })
                .collect();
            pairs.sort_unstable();

            let mut acc = mix128(TYPE_TAG_MAP ^ (pairs.len() as u128));
            for &(kh, vh) in &pairs {
                let pair = mix128(kh.wrapping_mul(K_ACC) ^ vh);
                acc = mix128(acc.wrapping_mul(K_ACC) ^ pair);
            }
            acc
        }
    }
}

fn contains_float(dt: &DataType) -> bool {
    match dt {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => true,
        DataType::Dictionary(_, val_dt) => contains_float(val_dt),
        DataType::RunEndEncoded(_, val_field) => contains_float(val_field.data_type()),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _) => contains_float(field.data_type()),
        DataType::Struct(fields) => fields.iter().any(|f| contains_float(f.data_type())),
        DataType::Map(entries_field, _) => contains_float(entries_field.data_type()),
        _ => false,
    }
}

fn downcast<'a, T: 'static>(array: &'a dyn Array, expected: &str) -> Result<&'a T> {
    array.as_any().downcast_ref::<T>().ok_or_else(|| {
        LakeDiffError::External(format!(
            "failed to downcast Arrow array of type {:?} to {expected}",
            array.data_type()
        ))
    })
}

fn hash_primitive_with<T, F>(arr: &PrimitiveArray<T>, out: &mut [u128], null_hash: u128, mut f: F)
where
    T: ArrowPrimitiveType,
    F: FnMut(T::Native) -> u128,
{
    let values = arr.values();
    let n = out.len().min(values.len());
    if arr.null_count() == 0 {
        let mut out_chunks = out[..n].chunks_exact_mut(4);
        let mut val_chunks = values[..n].chunks_exact(4);
        for (o, v) in out_chunks.by_ref().zip(val_chunks.by_ref()) {
            o[0] = f(v[0]);
            o[1] = f(v[1]);
            o[2] = f(v[2]);
            o[3] = f(v[3]);
        }
        for (o, &v) in out_chunks
            .into_remainder()
            .iter_mut()
            .zip(val_chunks.remainder())
        {
            *o = f(v);
        }
    } else {
        for i in 0..n {
            out[i] = if arr.is_null(i) {
                null_hash
            } else {
                f(values[i])
            };
        }
    }
}

fn hash_float_primitive<T, F>(
    arr: &PrimitiveArray<T>,
    out: &mut [u128],
    null_hash: u128,
    per_row_counts: Option<&mut [u64]>,
    total_count: &mut u64,
    mut f: F,
) where
    T: ArrowPrimitiveType,
    F: FnMut(T::Native) -> (u128, bool),
{
    let values = arr.values();
    let n = out.len().min(values.len());
    match (arr.null_count() == 0, per_row_counts) {
        (true, Some(counts)) => {
            let m = n.min(counts.len());
            let mut out_chunks = out[..m].chunks_exact_mut(4);
            let mut cnt_chunks = counts[..m].chunks_exact_mut(4);
            let mut val_chunks = values[..m].chunks_exact(4);
            for ((o, c), v) in out_chunks
                .by_ref()
                .zip(cnt_chunks.by_ref())
                .zip(val_chunks.by_ref())
            {
                let (h0, c0) = f(v[0]);
                let (h1, c1) = f(v[1]);
                let (h2, c2) = f(v[2]);
                let (h3, c3) = f(v[3]);
                o[0] = h0;
                o[1] = h1;
                o[2] = h2;
                o[3] = h3;
                c[0] = u64::from(c0);
                c[1] = u64::from(c1);
                c[2] = u64::from(c2);
                c[3] = u64::from(c3);
            }
            for ((o, c), &v) in out_chunks
                .into_remainder()
                .iter_mut()
                .zip(cnt_chunks.into_remainder().iter_mut())
                .zip(val_chunks.remainder())
            {
                let (h, canon) = f(v);
                *o = h;
                *c = u64::from(canon);
            }
        }
        (true, None) => {
            let mut local = 0u64;
            let mut out_chunks = out[..n].chunks_exact_mut(4);
            let mut val_chunks = values[..n].chunks_exact(4);
            for (o, v) in out_chunks.by_ref().zip(val_chunks.by_ref()) {
                let (h0, c0) = f(v[0]);
                let (h1, c1) = f(v[1]);
                let (h2, c2) = f(v[2]);
                let (h3, c3) = f(v[3]);
                o[0] = h0;
                o[1] = h1;
                o[2] = h2;
                o[3] = h3;
                local += u64::from(c0) + u64::from(c1) + u64::from(c2) + u64::from(c3);
            }
            for (o, &v) in out_chunks
                .into_remainder()
                .iter_mut()
                .zip(val_chunks.remainder())
            {
                let (h, canon) = f(v);
                *o = h;
                local += u64::from(canon);
            }
            *total_count += local;
        }
        (false, Some(counts)) => {
            for i in 0..n {
                if arr.is_null(i) {
                    out[i] = null_hash;
                    counts[i] = 0;
                } else {
                    let (h, canon) = f(values[i]);
                    out[i] = h;
                    counts[i] = u64::from(canon);
                }
            }
        }
        (false, None) => {
            let mut local = 0u64;
            for i in 0..n {
                if arr.is_null(i) {
                    out[i] = null_hash;
                } else {
                    let (h, canon) = f(values[i]);
                    out[i] = h;
                    local += u64::from(canon);
                }
            }
            *total_count += local;
        }
    }
}

#[inline]
fn hash_bytes_128(seed: u64, bytes: &[u8]) -> u128 {
    Xxh3_128::oneshot_with_seed(seed ^ (bytes.len() as u64), bytes)
}

#[inline]
fn hash_decimal_parts(sign: u8, mag: [u8; 32], norm_scale: i16) -> u128 {
    let mut buf = [0u8; 35];
    buf[0] = sign;
    buf[1..3].copy_from_slice(&norm_scale.to_le_bytes());
    buf[3..35].copy_from_slice(&mag);
    Xxh3_128::oneshot_with_seed(TYPE_TAG_DEC_64, &buf)
}

#[inline]
fn hash_decimal_128(unscaled: i256, scale: i8) -> u128 {
    let (sign, mag, norm_scale) = canonical_decimal_parts(unscaled, scale);
    hash_decimal_parts(sign, mag, norm_scale)
}

#[inline]
fn hash_decimal_i128(unscaled: i128, scale: i8) -> u128 {
    let (sign, mag, norm_scale) = canonical_decimal128_parts(unscaled, scale);
    hash_decimal_parts(sign, mag, norm_scale)
}

#[inline]
fn hash_interval_128(val: IntervalValue) -> u128 {
    let (months, days, nanos) = canonical_interval_parts(val);
    let mut buf = [0u8; 24];
    buf[0..4].copy_from_slice(&months.to_le_bytes());
    buf[4..8].copy_from_slice(&days.to_le_bytes());
    buf[8..24].copy_from_slice(&nanos.to_le_bytes());
    mix128(TYPE_TAG_INTERVAL ^ Xxh3_128::oneshot_with_seed(TYPE_TAG_INTERVAL_64, &buf))
}

fn fill_dict_rows<K: ArrowDictionaryKeyType>(
    dict: &DictionaryArray<K>,
    entries: (&[u128], &[u8], bool),
    out: &mut [u128],
    null_hash: u128,
    mut per_row_counts: Option<&mut [u64]>,
    total_count: &mut u64,
) {
    let (dict_hashes, entry_canon, track_floats) = entries;
    let keys = dict.keys();
    let mut local = 0u64;
    if dict.null_count() == 0 {
        for (i, o) in out.iter_mut().enumerate() {
            let k = keys.value(i).as_usize();
            *o = dict_hashes[k];
            if track_floats {
                let c = u64::from(entry_canon[k]);
                if let Some(counts) = per_row_counts.as_deref_mut() {
                    counts[i] = c;
                } else {
                    local += c;
                }
            }
        }
    } else {
        for (i, o) in out.iter_mut().enumerate() {
            if dict.is_null(i) {
                *o = null_hash;
                if let Some(counts) = per_row_counts.as_deref_mut() {
                    counts[i] = 0;
                }
            } else {
                let k = keys.value(i).as_usize();
                *o = dict_hashes[k];
                if track_floats {
                    let c = u64::from(entry_canon[k]);
                    if let Some(counts) = per_row_counts.as_deref_mut() {
                        counts[i] = c;
                    } else {
                        local += c;
                    }
                }
            }
        }
    }
    if !track_floats {
        if let Some(counts) = per_row_counts {
            counts.fill(0);
        }
    } else if per_row_counts.is_none() {
        *total_count += local;
    }
}

fn hash_dictionary<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
    out: &mut [u128],
    null_sentinel: u128,
    null_hash: u128,
    per_row_counts: Option<&mut [u64]>,
    total_count: &mut u64,
    dict_memo: Option<&mut DictMemo>,
) -> Result<()> {
    let dict = downcast::<DictionaryArray<K>>(array, "DictionaryArray")?;
    let dict_values = dict.values();
    let track_floats = contains_float(dict_values.data_type());
    let memo_key = (
        Arc::as_ptr(dict_values) as *const () as usize,
        dict_values.len(),
        null_sentinel,
    );

    if let Some(memo) = dict_memo.as_deref()
        && let Some(entry) = memo.0.get(&memo_key)
        && let Some(live) = entry.weak.upgrade()
        && Arc::ptr_eq(&live, dict_values)
    {
        fill_dict_rows(
            dict,
            (&entry.hashes, &entry.canon, track_floats),
            out,
            null_hash,
            per_row_counts,
            total_count,
        );
        return Ok(());
    }

    let mut dict_hashes = vec![0u128; dict_values.len()];
    let mut dict_counts = if track_floats {
        vec![0u64; dict_values.len()]
    } else {
        Vec::new()
    };
    let mut ignored = 0u64;
    hash_array_into_inner(
        dict_values.as_ref(),
        &mut dict_hashes,
        null_sentinel,
        track_floats.then_some(dict_counts.as_mut_slice()),
        &mut ignored,
        None,
    )?;
    let entry_canon: Vec<u8> = if track_floats {
        dict_counts
            .iter()
            .map(|&c| c.min(u64::from(u8::MAX)) as u8)
            .collect()
    } else {
        Vec::new()
    };

    fill_dict_rows(
        dict,
        (&dict_hashes, &entry_canon, track_floats),
        out,
        null_hash,
        per_row_counts,
        total_count,
    );

    if let Some(memo) = dict_memo {
        memo.0.retain(|_, e| e.weak.strong_count() > 0);
        if memo.0.len() >= DICT_MEMO_CAP {
            memo.0.clear();
        }
        memo.0.insert(
            memo_key,
            DictMemoEntry {
                weak: Arc::downgrade(dict_values),
                hashes: dict_hashes,
                canon: entry_canon,
            },
        );
    }
    Ok(())
}

fn hash_run_array<R: RunEndIndexType>(
    array: &dyn Array,
    out: &mut [u128],
    null_sentinel: u128,
    mut per_row_counts: Option<&mut [u64]>,
    total_count: &mut u64,
) -> Result<()> {
    let run_arr = downcast::<RunArray<R>>(array, "RunArray")?;
    let values = run_arr.values();
    let mut val_hashes = vec![0u128; values.len()];
    let track_floats = contains_float(values.data_type());
    let mut val_counts = if track_floats {
        vec![0u64; values.len()]
    } else {
        Vec::new()
    };
    let mut ignored = 0u64;
    hash_array_into_inner(
        values.as_ref(),
        &mut val_hashes,
        null_sentinel,
        track_floats.then_some(val_counts.as_mut_slice()),
        &mut ignored,
        None,
    )?;

    let run_ends = run_arr.run_ends();
    let logical_offset = run_ends.offset();
    let logical_end = logical_offset + run_ends.len();
    let mut prev_end = 0usize;
    let mut local = 0u64;

    for (r, &re) in run_ends.values().iter().enumerate() {
        let re_usize = re.as_usize();
        if re_usize > logical_offset && prev_end < logical_end {
            let start = prev_end.max(logical_offset) - logical_offset;
            let end = re_usize.min(logical_end) - logical_offset;
            out[start..end].fill(val_hashes[r]);
            if track_floats {
                let c = val_counts[r];
                if let Some(counts) = per_row_counts.as_deref_mut() {
                    counts[start..end].fill(c);
                } else {
                    local += c.saturating_mul((end - start) as u64);
                }
            }
        }
        prev_end = re_usize;
        if prev_end >= logical_end {
            break;
        }
    }
    if !track_floats {
        if let Some(counts) = per_row_counts {
            counts.fill(0);
        }
    } else if per_row_counts.is_none() {
        *total_count += local;
    }
    Ok(())
}

#[inline]
fn fold_list_slice(slice: &[u128]) -> u128 {
    let mut acc = mix128(TYPE_TAG_LIST ^ (slice.len() as u128));
    for (idx, &h) in slice.iter().enumerate() {
        acc = mix128(acc.wrapping_mul(K_ACC) ^ h.wrapping_add(idx as u128));
    }
    acc
}

fn hash_generic_list<O: OffsetSizeTrait>(
    array: &dyn Array,
    out: &mut [u128],
    null_sentinel: u128,
    null_hash: u128,
    mut per_row_counts: Option<&mut [u64]>,
    total_count: &mut u64,
) -> Result<()> {
    let list = downcast::<GenericListArray<O>>(array, "GenericListArray")?;
    let values = list.values();
    let mut elem_hashes = vec![0u128; values.len()];
    let track_floats = contains_float(values.data_type());
    let mut elem_counts = if track_floats {
        vec![0u64; values.len()]
    } else {
        Vec::new()
    };
    let mut ignored = 0u64;
    hash_array_into_inner(
        values.as_ref(),
        &mut elem_hashes,
        null_sentinel ^ LIST_ELEM_SALT,
        track_floats.then_some(elem_counts.as_mut_slice()),
        &mut ignored,
        None,
    )?;

    let offsets = list.offsets();
    let mut local = 0u64;
    for (i, o) in out.iter_mut().enumerate() {
        if list.is_null(i) {
            *o = null_hash;
            if let Some(counts) = per_row_counts.as_deref_mut() {
                counts[i] = 0;
            }
        } else {
            let start = offsets[i].as_usize();
            let end = offsets[i + 1].as_usize();
            *o = fold_list_slice(&elem_hashes[start..end]);
            if track_floats {
                let row_c: u64 = elem_counts[start..end].iter().sum();
                if let Some(counts) = per_row_counts.as_deref_mut() {
                    counts[i] = row_c;
                } else {
                    local += row_c;
                }
            }
        }
    }
    if !track_floats {
        if let Some(counts) = per_row_counts {
            counts.fill(0);
        }
    } else if per_row_counts.is_none() {
        *total_count += local;
    }
    Ok(())
}

fn hash_generic_list_view<O: OffsetSizeTrait>(
    array: &dyn Array,
    out: &mut [u128],
    null_sentinel: u128,
    null_hash: u128,
    mut per_row_counts: Option<&mut [u64]>,
    total_count: &mut u64,
) -> Result<()> {
    let list = downcast::<GenericListViewArray<O>>(array, "GenericListViewArray")?;
    let values = list.values();
    let mut elem_hashes = vec![0u128; values.len()];
    let track_floats = contains_float(values.data_type());
    let mut elem_counts = if track_floats {
        vec![0u64; values.len()]
    } else {
        Vec::new()
    };
    let mut ignored = 0u64;
    hash_array_into_inner(
        values.as_ref(),
        &mut elem_hashes,
        null_sentinel ^ LIST_ELEM_SALT,
        track_floats.then_some(elem_counts.as_mut_slice()),
        &mut ignored,
        None,
    )?;

    let offsets = list.offsets();
    let sizes = list.sizes();
    let mut local = 0u64;
    for (i, o) in out.iter_mut().enumerate() {
        if list.is_null(i) {
            *o = null_hash;
            if let Some(counts) = per_row_counts.as_deref_mut() {
                counts[i] = 0;
            }
        } else {
            let start = offsets[i].as_usize();
            let size = sizes[i].as_usize();
            *o = fold_list_slice(&elem_hashes[start..start + size]);
            if track_floats {
                let row_c: u64 = elem_counts[start..start + size].iter().sum();
                if let Some(counts) = per_row_counts.as_deref_mut() {
                    counts[i] = row_c;
                } else {
                    local += row_c;
                }
            }
        }
    }
    if !track_floats {
        if let Some(counts) = per_row_counts {
            counts.fill(0);
        }
    } else if per_row_counts.is_none() {
        *total_count += local;
    }
    Ok(())
}

/// Hash a single Arrow [`Array`] into `out` (whose length must equal `array.len()`).
pub fn hash_array_into(array: &dyn Array, out: &mut [u128], null_sentinel: u128) -> Result<()> {
    let mut ignored = 0u64;
    hash_array_into_inner(array, out, null_sentinel, None, &mut ignored, None)
}

fn hash_array_into_inner(
    array: &dyn Array,
    out: &mut [u128],
    null_sentinel: u128,
    mut per_row_counts: Option<&mut [u64]>,
    total_count: &mut u64,
    dict_memo: Option<&mut DictMemo>,
) -> Result<()> {
    let len = array.len();
    debug_assert_eq!(out.len(), len);
    if len == 0 {
        return Ok(());
    }

    let null_hash = NULL_SEED ^ null_sentinel;
    if array.null_count() == len {
        out.fill(null_hash);
        if let Some(counts) = per_row_counts {
            counts.fill(0);
        }
        return Ok(());
    }

    match array.data_type() {
        DataType::Null => {
            out.fill(null_hash);
        }
        DataType::Boolean => {
            let arr = downcast::<BooleanArray>(array, "BooleanArray")?;
            for (i, o) in out.iter_mut().enumerate() {
                *o = if arr.is_null(i) {
                    null_hash
                } else {
                    mix128(TYPE_TAG_BOOL ^ u128::from(arr.value(i)))
                };
            }
        }
        DataType::Int8 => {
            let arr = downcast::<Int8Array>(array, "Int8Array")?;
            hash_primitive_with(arr, out, null_hash, |v| {
                mix128(TYPE_TAG_INT ^ (i128::from(v) as u128))
            });
        }
        DataType::Int16 => {
            let arr = downcast::<Int16Array>(array, "Int16Array")?;
            hash_primitive_with(arr, out, null_hash, |v| {
                mix128(TYPE_TAG_INT ^ (i128::from(v) as u128))
            });
        }
        DataType::Int32 => {
            let arr = downcast::<Int32Array>(array, "Int32Array")?;
            hash_primitive_with(arr, out, null_hash, |v| {
                mix128(TYPE_TAG_INT ^ (i128::from(v) as u128))
            });
        }
        DataType::Int64 => {
            let arr = downcast::<Int64Array>(array, "Int64Array")?;
            hash_primitive_with(arr, out, null_hash, |v| {
                mix128(TYPE_TAG_INT ^ (i128::from(v) as u128))
            });
        }
        DataType::UInt8 => {
            let arr = downcast::<UInt8Array>(array, "UInt8Array")?;
            hash_primitive_with(arr, out, null_hash, |v| {
                mix128(TYPE_TAG_INT ^ u128::from(v))
            });
        }
        DataType::UInt16 => {
            let arr = downcast::<UInt16Array>(array, "UInt16Array")?;
            hash_primitive_with(arr, out, null_hash, |v| {
                mix128(TYPE_TAG_INT ^ u128::from(v))
            });
        }
        DataType::UInt32 => {
            let arr = downcast::<UInt32Array>(array, "UInt32Array")?;
            hash_primitive_with(arr, out, null_hash, |v| {
                mix128(TYPE_TAG_INT ^ u128::from(v))
            });
        }
        DataType::UInt64 => {
            let arr = downcast::<UInt64Array>(array, "UInt64Array")?;
            hash_primitive_with(arr, out, null_hash, |v| {
                mix128(TYPE_TAG_INT ^ u128::from(v))
            });
        }
        DataType::Float16 => {
            let arr = downcast::<Float16Array>(array, "Float16Array")?;
            hash_float_primitive(arr, out, null_hash, per_row_counts, total_count, |v| {
                let (bits, canon) = canonical_f64_bits_counted(f64::from(v.to_f32()));
                (mix128(TYPE_TAG_F64 ^ u128::from(bits)), canon)
            });
            return Ok(());
        }
        DataType::Float32 => {
            let arr = downcast::<Float32Array>(array, "Float32Array")?;
            hash_float_primitive(arr, out, null_hash, per_row_counts, total_count, |v| {
                let (bits, canon) = canonical_f64_bits_counted(f64::from(v));
                (mix128(TYPE_TAG_F64 ^ u128::from(bits)), canon)
            });
            return Ok(());
        }
        DataType::Float64 => {
            let arr = downcast::<Float64Array>(array, "Float64Array")?;
            hash_float_primitive(arr, out, null_hash, per_row_counts, total_count, |v| {
                let (bits, canon) = canonical_f64_bits_counted(v);
                (mix128(TYPE_TAG_F64 ^ u128::from(bits)), canon)
            });
            return Ok(());
        }
        DataType::Date32 => {
            let arr = downcast::<Date32Array>(array, "Date32Array")?;
            hash_primitive_with(arr, out, null_hash, |v| {
                let ms = canonical_date_ms(i64::from(v), false);
                mix128(TYPE_TAG_DATE ^ (ms as u128))
            });
        }
        DataType::Date64 => {
            let arr = downcast::<Date64Array>(array, "Date64Array")?;
            hash_primitive_with(arr, out, null_hash, |v| {
                let ms = canonical_date_ms(v, true);
                mix128(TYPE_TAG_DATE ^ (ms as u128))
            });
        }
        DataType::Time32(unit) => match unit {
            TimeUnit::Second => {
                let arr = downcast::<Time32SecondArray>(array, "Time32SecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(
                        TYPE_TAG_TIME ^ (canonical_time_ns(i64::from(v), TimeUnit::Second) as u128),
                    )
                });
            }
            TimeUnit::Millisecond => {
                let arr = downcast::<Time32MillisecondArray>(array, "Time32MillisecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(
                        TYPE_TAG_TIME
                            ^ (canonical_time_ns(i64::from(v), TimeUnit::Millisecond) as u128),
                    )
                });
            }
            other => {
                return Err(LakeDiffError::Unsupported(format!(
                    "unsupported Time32 unit: {other:?}"
                )));
            }
        },
        DataType::Time64(unit) => match unit {
            TimeUnit::Microsecond => {
                let arr = downcast::<Time64MicrosecondArray>(array, "Time64MicrosecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(TYPE_TAG_TIME ^ (canonical_time_ns(v, TimeUnit::Microsecond) as u128))
                });
            }
            TimeUnit::Nanosecond => {
                let arr = downcast::<Time64NanosecondArray>(array, "Time64NanosecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(TYPE_TAG_TIME ^ (canonical_time_ns(v, TimeUnit::Nanosecond) as u128))
                });
            }
            other => {
                return Err(LakeDiffError::Unsupported(format!(
                    "unsupported Time64 unit: {other:?}"
                )));
            }
        },
        DataType::Duration(unit) => match unit {
            TimeUnit::Second => {
                let arr = downcast::<DurationSecondArray>(array, "DurationSecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(TYPE_TAG_DURATION ^ (canonical_duration_ns(v, TimeUnit::Second) as u128))
                });
            }
            TimeUnit::Millisecond => {
                let arr = downcast::<DurationMillisecondArray>(array, "DurationMillisecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(
                        TYPE_TAG_DURATION
                            ^ (canonical_duration_ns(v, TimeUnit::Millisecond) as u128),
                    )
                });
            }
            TimeUnit::Microsecond => {
                let arr = downcast::<DurationMicrosecondArray>(array, "DurationMicrosecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(
                        TYPE_TAG_DURATION
                            ^ (canonical_duration_ns(v, TimeUnit::Microsecond) as u128),
                    )
                });
            }
            TimeUnit::Nanosecond => {
                let arr = downcast::<DurationNanosecondArray>(array, "DurationNanosecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(
                        TYPE_TAG_DURATION
                            ^ (canonical_duration_ns(v, TimeUnit::Nanosecond) as u128),
                    )
                });
            }
        },
        DataType::Interval(unit) => match unit {
            IntervalUnit::YearMonth => {
                let arr = downcast::<IntervalYearMonthArray>(array, "IntervalYearMonthArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    hash_interval_128(IntervalValue::YearMonth(v))
                });
            }
            IntervalUnit::DayTime => {
                let arr = downcast::<IntervalDayTimeArray>(array, "IntervalDayTimeArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    hash_interval_128(IntervalValue::DayTime(v))
                });
            }
            IntervalUnit::MonthDayNano => {
                let arr =
                    downcast::<IntervalMonthDayNanoArray>(array, "IntervalMonthDayNanoArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    hash_interval_128(IntervalValue::MonthDayNano(v))
                });
            }
        },
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => {
                let arr = downcast::<TimestampSecondArray>(array, "TimestampSecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(TYPE_TAG_TS ^ (canonical_timestamp_ns(v, TimeUnit::Second) as u128))
                });
            }
            TimeUnit::Millisecond => {
                let arr =
                    downcast::<TimestampMillisecondArray>(array, "TimestampMillisecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(TYPE_TAG_TS ^ (canonical_timestamp_ns(v, TimeUnit::Millisecond) as u128))
                });
            }
            TimeUnit::Microsecond => {
                let arr =
                    downcast::<TimestampMicrosecondArray>(array, "TimestampMicrosecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(TYPE_TAG_TS ^ (canonical_timestamp_ns(v, TimeUnit::Microsecond) as u128))
                });
            }
            TimeUnit::Nanosecond => {
                let arr = downcast::<TimestampNanosecondArray>(array, "TimestampNanosecondArray")?;
                hash_primitive_with(arr, out, null_hash, |v| {
                    mix128(TYPE_TAG_TS ^ (canonical_timestamp_ns(v, TimeUnit::Nanosecond) as u128))
                });
            }
        },
        DataType::Decimal32(_, scale) => {
            let arr = downcast::<Decimal32Array>(array, "Decimal32Array")?;
            let s = *scale;
            hash_primitive_with(arr, out, null_hash, |v| hash_decimal_i128(i128::from(v), s));
        }
        DataType::Decimal64(_, scale) => {
            let arr = downcast::<Decimal64Array>(array, "Decimal64Array")?;
            let s = *scale;
            hash_primitive_with(arr, out, null_hash, |v| hash_decimal_i128(i128::from(v), s));
        }
        DataType::Decimal128(_, scale) => {
            let arr = downcast::<Decimal128Array>(array, "Decimal128Array")?;
            let s = *scale;
            hash_primitive_with(arr, out, null_hash, |v| hash_decimal_i128(v, s));
        }
        DataType::Decimal256(_, scale) => {
            let arr = downcast::<Decimal256Array>(array, "Decimal256Array")?;
            let s = *scale;
            hash_primitive_with(arr, out, null_hash, |v| hash_decimal_128(v, s));
        }
        DataType::Utf8 => {
            let arr = downcast::<StringArray>(array, "StringArray")?;
            for (i, o) in out.iter_mut().enumerate() {
                *o = if arr.is_null(i) {
                    null_hash
                } else {
                    hash_bytes_128(TYPE_TAG_STR_64, arr.value(i).as_bytes())
                };
            }
        }
        DataType::LargeUtf8 => {
            let arr = downcast::<LargeStringArray>(array, "LargeStringArray")?;
            for (i, o) in out.iter_mut().enumerate() {
                *o = if arr.is_null(i) {
                    null_hash
                } else {
                    hash_bytes_128(TYPE_TAG_STR_64, arr.value(i).as_bytes())
                };
            }
        }
        DataType::Utf8View => {
            let arr = downcast::<StringViewArray>(array, "StringViewArray")?;
            for (i, o) in out.iter_mut().enumerate() {
                *o = if arr.is_null(i) {
                    null_hash
                } else {
                    hash_bytes_128(TYPE_TAG_STR_64, arr.value(i).as_bytes())
                };
            }
        }
        DataType::Binary => {
            let arr = downcast::<BinaryArray>(array, "BinaryArray")?;
            for (i, o) in out.iter_mut().enumerate() {
                *o = if arr.is_null(i) {
                    null_hash
                } else {
                    hash_bytes_128(TYPE_TAG_BIN_64, arr.value(i))
                };
            }
        }
        DataType::LargeBinary => {
            let arr = downcast::<LargeBinaryArray>(array, "LargeBinaryArray")?;
            for (i, o) in out.iter_mut().enumerate() {
                *o = if arr.is_null(i) {
                    null_hash
                } else {
                    hash_bytes_128(TYPE_TAG_BIN_64, arr.value(i))
                };
            }
        }
        DataType::BinaryView => {
            let arr = downcast::<BinaryViewArray>(array, "BinaryViewArray")?;
            for (i, o) in out.iter_mut().enumerate() {
                *o = if arr.is_null(i) {
                    null_hash
                } else {
                    hash_bytes_128(TYPE_TAG_BIN_64, arr.value(i))
                };
            }
        }
        DataType::FixedSizeBinary(_) => {
            let arr = downcast::<FixedSizeBinaryArray>(array, "FixedSizeBinaryArray")?;
            for (i, o) in out.iter_mut().enumerate() {
                *o = if arr.is_null(i) {
                    null_hash
                } else {
                    hash_bytes_128(TYPE_TAG_BIN_64, arr.value(i))
                };
            }
        }
        DataType::Dictionary(key_dt, _) => {
            match key_dt.as_ref() {
                DataType::Int8 => hash_dictionary::<Int8Type>(
                    array,
                    out,
                    null_sentinel,
                    null_hash,
                    per_row_counts,
                    total_count,
                    dict_memo,
                )?,
                DataType::Int16 => hash_dictionary::<Int16Type>(
                    array,
                    out,
                    null_sentinel,
                    null_hash,
                    per_row_counts,
                    total_count,
                    dict_memo,
                )?,
                DataType::Int32 => hash_dictionary::<Int32Type>(
                    array,
                    out,
                    null_sentinel,
                    null_hash,
                    per_row_counts,
                    total_count,
                    dict_memo,
                )?,
                DataType::Int64 => hash_dictionary::<Int64Type>(
                    array,
                    out,
                    null_sentinel,
                    null_hash,
                    per_row_counts,
                    total_count,
                    dict_memo,
                )?,
                DataType::UInt8 => hash_dictionary::<UInt8Type>(
                    array,
                    out,
                    null_sentinel,
                    null_hash,
                    per_row_counts,
                    total_count,
                    dict_memo,
                )?,
                DataType::UInt16 => hash_dictionary::<UInt16Type>(
                    array,
                    out,
                    null_sentinel,
                    null_hash,
                    per_row_counts,
                    total_count,
                    dict_memo,
                )?,
                DataType::UInt32 => hash_dictionary::<UInt32Type>(
                    array,
                    out,
                    null_sentinel,
                    null_hash,
                    per_row_counts,
                    total_count,
                    dict_memo,
                )?,
                DataType::UInt64 => hash_dictionary::<UInt64Type>(
                    array,
                    out,
                    null_sentinel,
                    null_hash,
                    per_row_counts,
                    total_count,
                    dict_memo,
                )?,
                other => {
                    return Err(LakeDiffError::Unsupported(format!(
                        "unsupported dictionary key type: {other:?}"
                    )));
                }
            }
            return Ok(());
        }
        DataType::RunEndEncoded(run_ends_field, _) => {
            match run_ends_field.data_type() {
                DataType::Int16 => hash_run_array::<Int16Type>(
                    array,
                    out,
                    null_sentinel,
                    per_row_counts,
                    total_count,
                )?,
                DataType::Int32 => hash_run_array::<Int32Type>(
                    array,
                    out,
                    null_sentinel,
                    per_row_counts,
                    total_count,
                )?,
                DataType::Int64 => hash_run_array::<Int64Type>(
                    array,
                    out,
                    null_sentinel,
                    per_row_counts,
                    total_count,
                )?,
                other => {
                    return Err(LakeDiffError::Unsupported(format!(
                        "unsupported REE run_ends type: {other:?}"
                    )));
                }
            }
            return Ok(());
        }
        DataType::List(_) => {
            hash_generic_list::<i32>(
                downcast::<ListArray>(array, "ListArray")?,
                out,
                null_sentinel,
                null_hash,
                per_row_counts,
                total_count,
            )?;
            return Ok(());
        }
        DataType::LargeList(_) => {
            hash_generic_list::<i64>(
                downcast::<LargeListArray>(array, "LargeListArray")?,
                out,
                null_sentinel,
                null_hash,
                per_row_counts,
                total_count,
            )?;
            return Ok(());
        }
        DataType::ListView(_) => {
            hash_generic_list_view::<i32>(
                downcast::<ListViewArray>(array, "ListViewArray")?,
                out,
                null_sentinel,
                null_hash,
                per_row_counts,
                total_count,
            )?;
            return Ok(());
        }
        DataType::LargeListView(_) => {
            hash_generic_list_view::<i64>(
                downcast::<LargeListViewArray>(array, "LargeListViewArray")?,
                out,
                null_sentinel,
                null_hash,
                per_row_counts,
                total_count,
            )?;
            return Ok(());
        }
        DataType::FixedSizeList(_, elem_size) => {
            let list = downcast::<FixedSizeListArray>(array, "FixedSizeListArray")?;
            let size = usize::try_from(*elem_size).map_err(|_| {
                LakeDiffError::Unsupported(format!("negative FixedSizeList size: {elem_size}"))
            })?;
            let values = list.values();
            let mut elem_hashes = vec![0u128; values.len()];
            let track_floats = contains_float(values.data_type());
            let mut elem_counts = if track_floats {
                vec![0u64; values.len()]
            } else {
                Vec::new()
            };
            let mut ignored = 0u64;
            hash_array_into_inner(
                values.as_ref(),
                &mut elem_hashes,
                null_sentinel ^ LIST_ELEM_SALT,
                track_floats.then_some(elem_counts.as_mut_slice()),
                &mut ignored,
                None,
            )?;

            let list_offset = list.offset();
            let mut local = 0u64;
            for (i, o) in out.iter_mut().enumerate() {
                if list.is_null(i) {
                    *o = null_hash;
                    if let Some(counts) = per_row_counts.as_deref_mut() {
                        counts[i] = 0;
                    }
                } else {
                    let start = (list_offset + i) * size;
                    let end = start + size;
                    *o = fold_list_slice(&elem_hashes[start..end]);
                    if track_floats {
                        let row_c: u64 = elem_counts[start..end].iter().sum();
                        if let Some(counts) = per_row_counts.as_deref_mut() {
                            counts[i] = row_c;
                        } else {
                            local += row_c;
                        }
                    }
                }
            }
            if !track_floats {
                if let Some(counts) = per_row_counts {
                    counts.fill(0);
                }
            } else if per_row_counts.is_none() {
                *total_count += local;
            }
            return Ok(());
        }
        DataType::Struct(_) => {
            let s = downcast::<StructArray>(array, "StructArray")?;
            let mut fields: Vec<(&str, &arrow_array::ArrayRef)> = s
                .fields()
                .iter()
                .zip(s.columns().iter())
                .map(|(f, c)| (f.name().as_str(), c))
                .collect();
            fields.sort_unstable_by(|a, b| a.0.cmp(b.0));

            out.fill(TYPE_TAG_STRUCT);
            let mut child_hashes = vec![0u128; len];
            let has_nulls = s.nulls().is_some();
            let any_float = fields.iter().any(|(_, c)| contains_float(c.data_type()));

            if !any_float {
                for (ordinal, (name, col)) in fields.into_iter().enumerate() {
                    let field_seed =
                        mix128(Xxh3_128::oneshot_with_seed(ordinal as u64, name.as_bytes()));
                    let mut ignored = 0u64;
                    hash_array_into_inner(
                        col.as_ref(),
                        &mut child_hashes,
                        field_seed,
                        None,
                        &mut ignored,
                        None,
                    )?;
                    for i in 0..len {
                        out[i] = mix128(
                            out[i].wrapping_mul(K_ACC) ^ child_hashes[i].wrapping_add(field_seed),
                        );
                    }
                }
                if has_nulls {
                    for (i, o) in out.iter_mut().enumerate() {
                        if s.is_null(i) {
                            *o = null_hash;
                        }
                    }
                }
                if let Some(counts) = per_row_counts {
                    counts.fill(0);
                }
            } else if !has_nulls && per_row_counts.is_none() {
                for (ordinal, (name, col)) in fields.into_iter().enumerate() {
                    let field_seed =
                        mix128(Xxh3_128::oneshot_with_seed(ordinal as u64, name.as_bytes()));
                    hash_array_into_inner(
                        col.as_ref(),
                        &mut child_hashes,
                        field_seed,
                        None,
                        total_count,
                        None,
                    )?;
                    for i in 0..len {
                        out[i] = mix128(
                            out[i].wrapping_mul(K_ACC) ^ child_hashes[i].wrapping_add(field_seed),
                        );
                    }
                }
            } else {
                let mut acc_counts = vec![0u64; len];
                let mut child_counts = vec![0u64; len];
                for (ordinal, (name, col)) in fields.into_iter().enumerate() {
                    let field_seed =
                        mix128(Xxh3_128::oneshot_with_seed(ordinal as u64, name.as_bytes()));
                    let track = contains_float(col.data_type());
                    let mut ignored = 0u64;
                    hash_array_into_inner(
                        col.as_ref(),
                        &mut child_hashes,
                        field_seed,
                        track.then_some(child_counts.as_mut_slice()),
                        &mut ignored,
                        None,
                    )?;
                    for i in 0..len {
                        out[i] = mix128(
                            out[i].wrapping_mul(K_ACC) ^ child_hashes[i].wrapping_add(field_seed),
                        );
                        if track {
                            acc_counts[i] += child_counts[i];
                        }
                    }
                }
                if has_nulls {
                    for (i, o) in out.iter_mut().enumerate() {
                        if s.is_null(i) {
                            *o = null_hash;
                            acc_counts[i] = 0;
                        }
                    }
                }
                if let Some(counts) = per_row_counts {
                    counts.copy_from_slice(&acc_counts);
                } else {
                    *total_count += acc_counts.iter().sum::<u64>();
                }
            }
            return Ok(());
        }
        DataType::Map(_, _) => {
            let map = downcast::<MapArray>(array, "MapArray")?;
            let keys = map.keys();
            let vals = map.values();

            let mut key_hashes = vec![0u128; keys.len()];
            let mut val_hashes = vec![0u128; vals.len()];
            let track_keys = contains_float(keys.data_type());
            let track_vals = contains_float(vals.data_type());
            let mut key_counts = if track_keys {
                vec![0u64; keys.len()]
            } else {
                Vec::new()
            };
            let mut val_counts = if track_vals {
                vec![0u64; vals.len()]
            } else {
                Vec::new()
            };
            let mut ignored = 0u64;
            hash_array_into_inner(
                keys.as_ref(),
                &mut key_hashes,
                null_sentinel ^ MAP_KEY_SALT,
                track_keys.then_some(key_counts.as_mut_slice()),
                &mut ignored,
                None,
            )?;
            hash_array_into_inner(
                vals.as_ref(),
                &mut val_hashes,
                null_sentinel ^ MAP_VAL_SALT,
                track_vals.then_some(val_counts.as_mut_slice()),
                &mut ignored,
                None,
            )?;

            let track_floats = track_keys || track_vals;
            let offsets = map.offsets();
            let mut entries: Vec<(u128, u128)> = Vec::new();
            let mut local = 0u64;
            for (i, o) in out.iter_mut().enumerate() {
                if map.is_null(i) {
                    *o = null_hash;
                    if let Some(counts) = per_row_counts.as_deref_mut() {
                        counts[i] = 0;
                    }
                    continue;
                }
                let start = offsets[i].as_usize();
                let end = offsets[i + 1].as_usize();
                entries.clear();
                for j in start..end {
                    entries.push((key_hashes[j], val_hashes[j]));
                }
                entries.sort_unstable();

                let mut acc = mix128(TYPE_TAG_MAP ^ (entries.len() as u128));
                for &(kh, vh) in &entries {
                    let pair = mix128(kh.wrapping_mul(K_ACC) ^ vh);
                    acc = mix128(acc.wrapping_mul(K_ACC) ^ pair);
                }
                *o = acc;

                if track_floats {
                    let mut row_c = 0u64;
                    if track_keys {
                        row_c += key_counts[start..end].iter().sum::<u64>();
                    }
                    if track_vals {
                        row_c += val_counts[start..end].iter().sum::<u64>();
                    }
                    if let Some(counts) = per_row_counts.as_deref_mut() {
                        counts[i] = row_c;
                    } else {
                        local += row_c;
                    }
                }
            }
            if !track_floats {
                if let Some(counts) = per_row_counts {
                    counts.fill(0);
                }
            } else if per_row_counts.is_none() {
                *total_count += local;
            }
            return Ok(());
        }
        other => {
            return Err(LakeDiffError::Unsupported(format!(
                "unsupported Arrow type in ColumnarHasher: {other:?}"
            )));
        }
    }

    if let Some(counts) = per_row_counts {
        counts.fill(0);
    }
    Ok(())
}

/// Counters collected while canonically hashing a Parquet `VARIANT` column.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct VariantHashStats {
    pub canonicalized_float_count: u64,
    pub malformed_variant_count: u64,
}

fn read_le_uint(bytes: &[u8], width: usize) -> Option<usize> {
    if bytes.len() < width {
        return None;
    }
    let mut val: usize = 0;
    for (i, &b) in bytes[..width].iter().enumerate() {
        val |= usize::from(b) << (i * 8);
    }
    Some(val)
}

struct VariantMetadataDict<'a> {
    strings: Vec<&'a str>,
}

impl<'a> VariantMetadataDict<'a> {
    fn parse(raw: &'a [u8]) -> Option<Self> {
        let header = *raw.first()?;
        let version = header & 0x0F;
        if version != 1 {
            return None;
        }
        let offset_size = usize::from((header >> 6) & 0x03) + 1;
        let dict_size = read_le_uint(raw.get(1..)?, offset_size)?;
        let offsets_start = 1 + offset_size;
        let offsets_bytes = (dict_size.checked_add(1)?).checked_mul(offset_size)?;
        let data_start = offsets_start.checked_add(offsets_bytes)?;
        if raw.len() < data_start {
            return None;
        }
        let data = &raw[data_start..];
        let mut strings = Vec::with_capacity(dict_size);
        let mut prev_end = read_le_uint(&raw[offsets_start..], offset_size)?;
        for i in 0..dict_size {
            let next_off = offsets_start + (i + 1) * offset_size;
            let end = read_le_uint(&raw[next_off..], offset_size)?;
            if end < prev_end || end > data.len() {
                return None;
            }
            let s = std::str::from_utf8(&data[prev_end..end]).ok()?;
            strings.push(s);
            prev_end = end;
        }
        Some(Self { strings })
    }

    fn get(&self, id: usize) -> Option<&'a str> {
        self.strings.get(id).copied()
    }
}

fn hash_variant_object_entries(entries: &mut [(&str, u128)]) -> Result<u128> {
    entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
    for w in entries.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(LakeDiffError::Parquet(format!(
                "duplicate key `{}` in Variant object",
                w[0].0
            )));
        }
    }
    let mut h = Xxh3_128::with_seed(TYPE_TAG_VARIANT_OBJ);
    h.write(&(entries.len() as u64).to_le_bytes());
    for (k, v_hash) in entries {
        h.write(&(k.len() as u64).to_le_bytes());
        h.write(k.as_bytes());
        h.write(&v_hash.to_le_bytes());
    }
    Ok(mix128(h.finish_128()))
}

fn hash_variant_array_elements(elements: &[u128]) -> u128 {
    let mut h = Xxh3_128::with_seed(TYPE_TAG_VARIANT_ARR);
    h.write(&(elements.len() as u64).to_le_bytes());
    for &elem in elements {
        h.write(&elem.to_le_bytes());
    }
    mix128(h.finish_128())
}

fn hash_variant_str(s: &str) -> u128 {
    let mut h = Xxh3_128::with_seed(TYPE_TAG_STR_64);
    h.write(&(s.len() as u64).to_le_bytes());
    h.write(s.as_bytes());
    mix128(h.finish_128())
}

fn hash_variant_bin(bytes: &[u8]) -> u128 {
    let mut h = Xxh3_128::with_seed(TYPE_TAG_BIN_64);
    h.write(&(bytes.len() as u64).to_le_bytes());
    h.write(bytes);
    mix128(h.finish_128())
}

fn hash_variant_decimal128(unscaled: i128, scale: i8) -> u128 {
    let (sign, mag_le, norm_scale) = canonical_decimal128_parts(unscaled, scale);
    let mut h = Xxh3_128::with_seed(TYPE_TAG_DEC_64);
    h.write(&[sign]);
    h.write(&mag_le);
    h.write(&norm_scale.to_le_bytes());
    mix128(h.finish_128())
}

fn hash_variant_decimal256(unscaled: i256, scale: i8) -> u128 {
    let (sign, mag_le, norm_scale) = canonical_decimal_parts(unscaled, scale);
    let mut h = Xxh3_128::with_seed(TYPE_TAG_DEC_64);
    h.write(&[sign]);
    h.write(&mag_le);
    h.write(&norm_scale.to_le_bytes());
    mix128(h.finish_128())
}

fn hash_variant_timestamp_ns(ns: i128, tz: TzKind) -> u128 {
    let mut h = Xxh3_128::with_seed(TYPE_TAG_TS as u64);
    h.write(&[match tz {
        TzKind::UtcInstant => 1,
        TzKind::LocalNaive => 2,
    }]);
    h.write(&ns.to_le_bytes());
    mix128(h.finish_128())
}

fn decode_variant_object_entries<'a>(
    dict: &VariantMetadataDict<'a>,
    bytes: &'a [u8],
    depth: usize,
    stats: &mut VariantHashStats,
) -> Result<Vec<(&'a str, u128)>> {
    if depth > MAX_VARIANT_DEPTH {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(format!(
            "Variant recursion depth exceeded {MAX_VARIANT_DEPTH}"
        )));
    }
    let Some(&header) = bytes.first() else {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(
            "truncated Variant object".to_owned(),
        ));
    };
    if (header & 0x03) != 2 {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(
            "expected Variant object header".to_owned(),
        ));
    }

    let field_offset_size = usize::from((header >> 2) & 0x03) + 1;
    let field_id_size = usize::from((header >> 4) & 0x03) + 1;
    let is_large = ((header >> 6) & 0x01) != 0;
    let count_size = if is_large { 4 } else { 1 };

    let Some(num_elems) = bytes.get(1..).and_then(|s| read_le_uint(s, count_size)) else {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(
            "truncated Variant object element count".to_owned(),
        ));
    };

    let ids_start = 1 + count_size;
    let Some(ids_bytes) = num_elems.checked_mul(field_id_size) else {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(
            "Variant object field ID table overflow".to_owned(),
        ));
    };
    let Some(offsets_start) = ids_start.checked_add(ids_bytes) else {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(
            "Variant object offsets overflow".to_owned(),
        ));
    };
    let Some(offsets_bytes) = num_elems
        .checked_add(1)
        .and_then(|n| n.checked_mul(field_offset_size))
    else {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(
            "Variant object offset table overflow".to_owned(),
        ));
    };
    let Some(data_start) = offsets_start.checked_add(offsets_bytes) else {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(
            "Variant object data offset overflow".to_owned(),
        ));
    };
    if bytes.len() < data_start {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(
            "truncated Variant object header".to_owned(),
        ));
    }

    let payload = &bytes[data_start..];
    let mut entries = Vec::with_capacity(num_elems);
    for i in 0..num_elems {
        let Some(field_id) = read_le_uint(&bytes[ids_start + i * field_id_size..], field_id_size)
        else {
            stats.malformed_variant_count += 1;
            return Err(LakeDiffError::Parquet(
                "truncated Variant field id".to_owned(),
            ));
        };
        let Some(key) = dict.get(field_id) else {
            stats.malformed_variant_count += 1;
            return Err(LakeDiffError::Parquet(format!(
                "Variant field_id {field_id} out of dictionary bounds"
            )));
        };
        let Some(off_start) = read_le_uint(
            &bytes[offsets_start + i * field_offset_size..],
            field_offset_size,
        ) else {
            stats.malformed_variant_count += 1;
            return Err(LakeDiffError::Parquet(
                "truncated Variant object offset".to_owned(),
            ));
        };
        let Some(off_end) = read_le_uint(
            &bytes[offsets_start + (i + 1) * field_offset_size..],
            field_offset_size,
        ) else {
            stats.malformed_variant_count += 1;
            return Err(LakeDiffError::Parquet(
                "truncated Variant object end offset".to_owned(),
            ));
        };
        if off_end < off_start || off_end > payload.len() {
            stats.malformed_variant_count += 1;
            return Err(LakeDiffError::Parquet(
                "invalid Variant object element offset".to_owned(),
            ));
        }
        let val_hash =
            hash_variant_binary_value(dict, &payload[off_start..off_end], depth + 1, stats)?;
        entries.push((key, val_hash));
    }
    Ok(entries)
}

fn hash_variant_binary_value(
    dict: &VariantMetadataDict<'_>,
    bytes: &[u8],
    depth: usize,
    stats: &mut VariantHashStats,
) -> Result<u128> {
    if depth > MAX_VARIANT_DEPTH {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(format!(
            "Variant recursion depth exceeded {MAX_VARIANT_DEPTH}"
        )));
    }
    let Some(&header) = bytes.first() else {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(
            "empty Variant value buffer".to_owned(),
        ));
    };

    let basic_type = header & 0x03;
    match basic_type {
        0 => {
            let type_id = header >> 2;
            let body = &bytes[1..];
            match type_id {
                0 => Ok(mix128(TYPE_TAG_VARIANT_NULL)),
                1 => Ok(mix128(TYPE_TAG_BOOL ^ 1)),
                2 => Ok(mix128(TYPE_TAG_BOOL)),
                3 => {
                    let Some(&b) = body.first() else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet("truncated Variant Int8".to_owned()));
                    };
                    let v = i128::from(b as i8);
                    Ok(hash_variant_decimal128(v, 0))
                }
                4 => {
                    let Some(raw) = body.get(..2) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet("truncated Variant Int16".to_owned()));
                    };
                    let v = i128::from(i16::from_le_bytes([raw[0], raw[1]]));
                    Ok(hash_variant_decimal128(v, 0))
                }
                5 => {
                    let Some(raw) = body.get(..4) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet("truncated Variant Int32".to_owned()));
                    };
                    let v = i128::from(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
                    Ok(hash_variant_decimal128(v, 0))
                }
                6 => {
                    let Some(raw) = body.get(..8) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet("truncated Variant Int64".to_owned()));
                    };
                    let v = i128::from(i64::from_le_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ]));
                    Ok(hash_variant_decimal128(v, 0))
                }
                7 => {
                    let Some(raw) = body.get(..8) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant Double".to_owned(),
                        ));
                    };
                    let v = f64::from_le_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ]);
                    let (bits, canon) = canonical_f64_bits_counted(v);
                    if canon {
                        stats.canonicalized_float_count += 1;
                    }
                    Ok(mix128(TYPE_TAG_F64 ^ u128::from(bits)))
                }
                8 => {
                    if body.len() < 5 {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant Decimal4".to_owned(),
                        ));
                    }
                    let scale = body[0] as i8;
                    let unscaled =
                        i128::from(i32::from_le_bytes([body[1], body[2], body[3], body[4]]));
                    Ok(hash_variant_decimal128(unscaled, scale))
                }
                9 => {
                    if body.len() < 9 {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant Decimal8".to_owned(),
                        ));
                    }
                    let scale = body[0] as i8;
                    let unscaled = i128::from(i64::from_le_bytes([
                        body[1], body[2], body[3], body[4], body[5], body[6], body[7], body[8],
                    ]));
                    Ok(hash_variant_decimal128(unscaled, scale))
                }
                10 => {
                    if body.len() < 17 {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant Decimal16".to_owned(),
                        ));
                    }
                    let scale = body[0] as i8;
                    let unscaled = i128::from_le_bytes([
                        body[1], body[2], body[3], body[4], body[5], body[6], body[7], body[8],
                        body[9], body[10], body[11], body[12], body[13], body[14], body[15],
                        body[16],
                    ]);
                    Ok(hash_variant_decimal128(unscaled, scale))
                }
                11 => {
                    let Some(raw) = body.get(..4) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet("truncated Variant Date".to_owned()));
                    };
                    let days = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                    let ms = canonical_date_ms(i64::from(days), false);
                    Ok(mix128(TYPE_TAG_DATE ^ (ms as u128)))
                }
                12 => {
                    let Some(raw) = body.get(..8) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant Timestamp".to_owned(),
                        ));
                    };
                    let us = i64::from_le_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ]);
                    Ok(hash_variant_timestamp_ns(
                        i128::from(us) * 1_000,
                        TzKind::UtcInstant,
                    ))
                }
                13 => {
                    let Some(raw) = body.get(..8) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant TimestampNtz".to_owned(),
                        ));
                    };
                    let us = i64::from_le_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ]);
                    Ok(hash_variant_timestamp_ns(
                        i128::from(us) * 1_000,
                        TzKind::LocalNaive,
                    ))
                }
                14 => {
                    let Some(raw) = body.get(..4) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet("truncated Variant Float".to_owned()));
                    };
                    let v = f64::from(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
                    let (bits, canon) = canonical_f64_bits_counted(v);
                    if canon {
                        stats.canonicalized_float_count += 1;
                    }
                    Ok(mix128(TYPE_TAG_F64 ^ u128::from(bits)))
                }
                15 => {
                    let Some(len_raw) = body.get(..4) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant Binary len".to_owned(),
                        ));
                    };
                    let len = u32::from_le_bytes([len_raw[0], len_raw[1], len_raw[2], len_raw[3]])
                        as usize;
                    let Some(slice) = body.get(4..4 + len) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant Binary body".to_owned(),
                        ));
                    };
                    Ok(hash_variant_bin(slice))
                }
                16 => {
                    let Some(len_raw) = body.get(..4) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant String len".to_owned(),
                        ));
                    };
                    let len = u32::from_le_bytes([len_raw[0], len_raw[1], len_raw[2], len_raw[3]])
                        as usize;
                    let Some(slice) = body.get(4..4 + len) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant String body".to_owned(),
                        ));
                    };
                    let Ok(s) = std::str::from_utf8(slice) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "invalid UTF-8 in Variant String".to_owned(),
                        ));
                    };
                    Ok(hash_variant_str(s))
                }
                17 => {
                    let Some(raw) = body.get(..8) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet("truncated Variant Time".to_owned()));
                    };
                    let us = i64::from_le_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ]);
                    let ns = i128::from(us) * 1_000;
                    Ok(mix128(TYPE_TAG_TIME ^ (ns as u128)))
                }
                18 => {
                    let Some(raw) = body.get(..8) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant TimestampNs".to_owned(),
                        ));
                    };
                    let ns = i64::from_le_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ]);
                    Ok(hash_variant_timestamp_ns(
                        i128::from(ns),
                        TzKind::UtcInstant,
                    ))
                }
                19 => {
                    let Some(raw) = body.get(..8) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet(
                            "truncated Variant TimestampNtzNs".to_owned(),
                        ));
                    };
                    let ns = i64::from_le_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ]);
                    Ok(hash_variant_timestamp_ns(
                        i128::from(ns),
                        TzKind::LocalNaive,
                    ))
                }
                20 => {
                    let Some(raw) = body.get(..16) else {
                        stats.malformed_variant_count += 1;
                        return Err(LakeDiffError::Parquet("truncated Variant UUID".to_owned()));
                    };
                    let mut h = Xxh3_128::with_seed(TYPE_TAG_VARIANT_UUID);
                    h.write(raw);
                    Ok(mix128(h.finish_128()))
                }
                other => {
                    stats.malformed_variant_count += 1;
                    Err(LakeDiffError::Parquet(format!(
                        "unsupported Variant primitive type_id {other}"
                    )))
                }
            }
        }
        1 => {
            let len = usize::from(header >> 2);
            let Some(slice) = bytes.get(1..1 + len) else {
                stats.malformed_variant_count += 1;
                return Err(LakeDiffError::Parquet(
                    "truncated Variant ShortString".to_owned(),
                ));
            };
            let Ok(s) = std::str::from_utf8(slice) else {
                stats.malformed_variant_count += 1;
                return Err(LakeDiffError::Parquet(
                    "invalid UTF-8 in Variant ShortString".to_owned(),
                ));
            };
            Ok(hash_variant_str(s))
        }
        2 => {
            let mut entries = decode_variant_object_entries(dict, bytes, depth, stats)?;
            hash_variant_object_entries(&mut entries)
        }
        3 => {
            let field_offset_size = usize::from((header >> 2) & 0x03) + 1;
            let is_large = ((header >> 4) & 0x01) != 0;
            let count_size = if is_large { 4 } else { 1 };
            let Some(num_elems) = bytes.get(1..).and_then(|s| read_le_uint(s, count_size)) else {
                stats.malformed_variant_count += 1;
                return Err(LakeDiffError::Parquet(
                    "truncated Variant array element count".to_owned(),
                ));
            };
            let offsets_start = 1 + count_size;
            let Some(offsets_bytes) = num_elems
                .checked_add(1)
                .and_then(|n| n.checked_mul(field_offset_size))
            else {
                stats.malformed_variant_count += 1;
                return Err(LakeDiffError::Parquet(
                    "Variant array offset table overflow".to_owned(),
                ));
            };
            let Some(data_start) = offsets_start.checked_add(offsets_bytes) else {
                stats.malformed_variant_count += 1;
                return Err(LakeDiffError::Parquet(
                    "Variant array data offset overflow".to_owned(),
                ));
            };
            if bytes.len() < data_start {
                stats.malformed_variant_count += 1;
                return Err(LakeDiffError::Parquet(
                    "truncated Variant array header".to_owned(),
                ));
            }
            let payload = &bytes[data_start..];
            let mut elems = Vec::with_capacity(num_elems);
            for i in 0..num_elems {
                let Some(off_start) = read_le_uint(
                    &bytes[offsets_start + i * field_offset_size..],
                    field_offset_size,
                ) else {
                    stats.malformed_variant_count += 1;
                    return Err(LakeDiffError::Parquet(
                        "truncated Variant array offset".to_owned(),
                    ));
                };
                let Some(off_end) = read_le_uint(
                    &bytes[offsets_start + (i + 1) * field_offset_size..],
                    field_offset_size,
                ) else {
                    stats.malformed_variant_count += 1;
                    return Err(LakeDiffError::Parquet(
                        "truncated Variant array end offset".to_owned(),
                    ));
                };
                if off_end < off_start || off_end > payload.len() {
                    stats.malformed_variant_count += 1;
                    return Err(LakeDiffError::Parquet(
                        "invalid Variant array element offset".to_owned(),
                    ));
                }
                elems.push(hash_variant_binary_value(
                    dict,
                    &payload[off_start..off_end],
                    depth + 1,
                    stats,
                )?);
            }
            Ok(hash_variant_array_elements(&elems))
        }
        _ => unreachable!("2-bit basic_type"),
    }
}

fn binary_slice_at(array: &dyn Array, row_idx: usize) -> Result<Option<&[u8]>> {
    if array.is_null(row_idx) {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Binary => {
            let arr = downcast::<BinaryArray>(array, "BinaryArray")?;
            Ok(Some(arr.value(row_idx)))
        }
        DataType::LargeBinary => {
            let arr = downcast::<LargeBinaryArray>(array, "LargeBinaryArray")?;
            Ok(Some(arr.value(row_idx)))
        }
        DataType::BinaryView => {
            let arr = downcast::<BinaryViewArray>(array, "BinaryViewArray")?;
            Ok(Some(arr.value(row_idx)))
        }
        other => Err(LakeDiffError::Parquet(format!(
            "expected Binary/LargeBinary/BinaryView in Variant column, got {other:?}"
        ))),
    }
}

fn hash_shredded_child(
    dict: &VariantMetadataDict<'_>,
    child: &dyn Array,
    child_field: Option<&Field>,
    row_idx: usize,
    depth: usize,
    stats: &mut VariantHashStats,
) -> Result<Option<u128>> {
    if let DataType::Struct(_) = child.data_type() {
        let sub_st = downcast::<StructArray>(child, "StructArray")?;
        if sub_st.column_by_name("value").is_some()
            || sub_st.column_by_name("typed_value").is_some()
        {
            return hash_shredded_variant_struct_row(dict, sub_st, row_idx, depth, stats);
        }
    }
    hash_shredded_typed_value(dict, child, child_field, row_idx, None, depth, stats)
}

fn resolve_dict_scalar(array: &dyn Array, row_idx: usize) -> Result<(&dyn Array, usize)> {
    match array.data_type() {
        DataType::Dictionary(k_dt, _) => match k_dt.as_ref() {
            DataType::Int8 => {
                let d = downcast::<DictionaryArray<Int8Type>>(array, "DictionaryArray<Int8>")?;
                let k = usize::try_from(d.keys().value(row_idx)).map_err(|_| {
                    LakeDiffError::Parquet("negative dictionary key in Variant".to_owned())
                })?;
                Ok((d.values().as_ref(), k))
            }
            DataType::Int16 => {
                let d = downcast::<DictionaryArray<Int16Type>>(array, "DictionaryArray<Int16>")?;
                let k = usize::try_from(d.keys().value(row_idx)).map_err(|_| {
                    LakeDiffError::Parquet("negative dictionary key in Variant".to_owned())
                })?;
                Ok((d.values().as_ref(), k))
            }
            DataType::Int32 => {
                let d = downcast::<DictionaryArray<Int32Type>>(array, "DictionaryArray<Int32>")?;
                let k = usize::try_from(d.keys().value(row_idx)).map_err(|_| {
                    LakeDiffError::Parquet("negative dictionary key in Variant".to_owned())
                })?;
                Ok((d.values().as_ref(), k))
            }
            DataType::Int64 => {
                let d = downcast::<DictionaryArray<Int64Type>>(array, "DictionaryArray<Int64>")?;
                let k = usize::try_from(d.keys().value(row_idx)).map_err(|_| {
                    LakeDiffError::Parquet("negative dictionary key in Variant".to_owned())
                })?;
                Ok((d.values().as_ref(), k))
            }
            DataType::UInt8 => {
                let d = downcast::<DictionaryArray<UInt8Type>>(array, "DictionaryArray<UInt8>")?;
                Ok((d.values().as_ref(), usize::from(d.keys().value(row_idx))))
            }
            DataType::UInt16 => {
                let d = downcast::<DictionaryArray<UInt16Type>>(array, "DictionaryArray<UInt16>")?;
                Ok((d.values().as_ref(), usize::from(d.keys().value(row_idx))))
            }
            DataType::UInt32 => {
                let d = downcast::<DictionaryArray<UInt32Type>>(array, "DictionaryArray<UInt32>")?;
                let k = usize::try_from(d.keys().value(row_idx)).map_err(|_| {
                    LakeDiffError::Parquet("dictionary key overflow in Variant".to_owned())
                })?;
                Ok((d.values().as_ref(), k))
            }
            DataType::UInt64 => {
                let d = downcast::<DictionaryArray<UInt64Type>>(array, "DictionaryArray<UInt64>")?;
                let k = usize::try_from(d.keys().value(row_idx)).map_err(|_| {
                    LakeDiffError::Parquet("dictionary key overflow in Variant".to_owned())
                })?;
                Ok((d.values().as_ref(), k))
            }
            other => Err(LakeDiffError::Parquet(format!(
                "unsupported Variant shredded dictionary key type: {other:?}"
            ))),
        },
        _ => Ok((array, row_idx)),
    }
}

fn hash_shredded_scalar_value(
    typed: &dyn Array,
    typed_field: Option<&Field>,
    row_idx: usize,
    stats: &mut VariantHashStats,
) -> Result<u128> {
    let (arr, idx) = resolve_dict_scalar(typed, row_idx)?;
    if arr.is_null(idx) {
        return Ok(mix128(TYPE_TAG_VARIANT_NULL));
    }
    match arr.data_type() {
        DataType::Null => Ok(mix128(TYPE_TAG_VARIANT_NULL)),
        DataType::Boolean => {
            let a = downcast::<BooleanArray>(arr, "BooleanArray")?;
            Ok(mix128(if a.value(idx) {
                TYPE_TAG_BOOL ^ 1
            } else {
                TYPE_TAG_BOOL
            }))
        }
        DataType::Int8 => Ok(hash_variant_decimal128(
            i128::from(downcast::<Int8Array>(arr, "Int8Array")?.value(idx)),
            0,
        )),
        DataType::Int16 => Ok(hash_variant_decimal128(
            i128::from(downcast::<Int16Array>(arr, "Int16Array")?.value(idx)),
            0,
        )),
        DataType::Int32 => Ok(hash_variant_decimal128(
            i128::from(downcast::<Int32Array>(arr, "Int32Array")?.value(idx)),
            0,
        )),
        DataType::Int64 => Ok(hash_variant_decimal128(
            i128::from(downcast::<Int64Array>(arr, "Int64Array")?.value(idx)),
            0,
        )),
        DataType::UInt8 => Ok(hash_variant_decimal128(
            i128::from(downcast::<UInt8Array>(arr, "UInt8Array")?.value(idx)),
            0,
        )),
        DataType::UInt16 => Ok(hash_variant_decimal128(
            i128::from(downcast::<UInt16Array>(arr, "UInt16Array")?.value(idx)),
            0,
        )),
        DataType::UInt32 => Ok(hash_variant_decimal128(
            i128::from(downcast::<UInt32Array>(arr, "UInt32Array")?.value(idx)),
            0,
        )),
        DataType::UInt64 => Ok(hash_variant_decimal128(
            i128::from(downcast::<UInt64Array>(arr, "UInt64Array")?.value(idx)),
            0,
        )),
        DataType::Float16 => {
            let v = f64::from(downcast::<Float16Array>(arr, "Float16Array")?.value(idx));
            let (bits, canon) = canonical_f64_bits_counted(v);
            if canon {
                stats.canonicalized_float_count += 1;
            }
            Ok(mix128(TYPE_TAG_F64 ^ u128::from(bits)))
        }
        DataType::Float32 => {
            let v = f64::from(downcast::<Float32Array>(arr, "Float32Array")?.value(idx));
            let (bits, canon) = canonical_f64_bits_counted(v);
            if canon {
                stats.canonicalized_float_count += 1;
            }
            Ok(mix128(TYPE_TAG_F64 ^ u128::from(bits)))
        }
        DataType::Float64 => {
            let v = downcast::<Float64Array>(arr, "Float64Array")?.value(idx);
            let (bits, canon) = canonical_f64_bits_counted(v);
            if canon {
                stats.canonicalized_float_count += 1;
            }
            Ok(mix128(TYPE_TAG_F64 ^ u128::from(bits)))
        }
        DataType::Decimal32(_, s) => Ok(hash_variant_decimal128(
            i128::from(downcast::<Decimal32Array>(arr, "Decimal32Array")?.value(idx)),
            *s,
        )),
        DataType::Decimal64(_, s) => Ok(hash_variant_decimal128(
            i128::from(downcast::<Decimal64Array>(arr, "Decimal64Array")?.value(idx)),
            *s,
        )),
        DataType::Decimal128(_, s) => Ok(hash_variant_decimal128(
            downcast::<Decimal128Array>(arr, "Decimal128Array")?.value(idx),
            *s,
        )),
        DataType::Decimal256(_, s) => Ok(hash_variant_decimal256(
            downcast::<Decimal256Array>(arr, "Decimal256Array")?.value(idx),
            *s,
        )),
        DataType::Utf8 => Ok(hash_variant_str(
            downcast::<StringArray>(arr, "StringArray")?.value(idx),
        )),
        DataType::LargeUtf8 => Ok(hash_variant_str(
            downcast::<LargeStringArray>(arr, "LargeStringArray")?.value(idx),
        )),
        DataType::Utf8View => Ok(hash_variant_str(
            downcast::<StringViewArray>(arr, "StringViewArray")?.value(idx),
        )),
        DataType::Binary => Ok(hash_variant_bin(
            downcast::<BinaryArray>(arr, "BinaryArray")?.value(idx),
        )),
        DataType::LargeBinary => Ok(hash_variant_bin(
            downcast::<LargeBinaryArray>(arr, "LargeBinaryArray")?.value(idx),
        )),
        DataType::BinaryView => Ok(hash_variant_bin(
            downcast::<BinaryViewArray>(arr, "BinaryViewArray")?.value(idx),
        )),
        DataType::FixedSizeBinary(width) => {
            let raw = downcast::<FixedSizeBinaryArray>(arr, "FixedSizeBinaryArray")?.value(idx);
            let is_uuid = *width == 16
                && typed_field.is_some_and(|f| {
                    f.metadata()
                        .get("ARROW:extension:name")
                        .is_some_and(|v| v == "arrow.uuid")
                });
            if is_uuid {
                let mut h = Xxh3_128::with_seed(TYPE_TAG_VARIANT_UUID);
                h.write(raw);
                Ok(mix128(h.finish_128()))
            } else {
                Ok(hash_variant_bin(raw))
            }
        }
        DataType::Date32 => {
            let days = downcast::<Date32Array>(arr, "Date32Array")?.value(idx);
            let ms = canonical_date_ms(i64::from(days), false);
            Ok(mix128(TYPE_TAG_DATE ^ (ms as u128)))
        }
        DataType::Date64 => {
            let v = downcast::<Date64Array>(arr, "Date64Array")?.value(idx);
            let ms = canonical_date_ms(v, true);
            Ok(mix128(TYPE_TAG_DATE ^ (ms as u128)))
        }
        DataType::Time32(TimeUnit::Second) => {
            let v = downcast::<Time32SecondArray>(arr, "Time32SecondArray")?.value(idx);
            let ns = canonical_time_ns(i64::from(v), TimeUnit::Second);
            Ok(mix128(TYPE_TAG_TIME ^ (ns as u128)))
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            let v = downcast::<Time32MillisecondArray>(arr, "Time32MillisecondArray")?.value(idx);
            let ns = canonical_time_ns(i64::from(v), TimeUnit::Millisecond);
            Ok(mix128(TYPE_TAG_TIME ^ (ns as u128)))
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            let v = downcast::<Time64MicrosecondArray>(arr, "Time64MicrosecondArray")?.value(idx);
            let ns = canonical_time_ns(v, TimeUnit::Microsecond);
            Ok(mix128(TYPE_TAG_TIME ^ (ns as u128)))
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            let v = downcast::<Time64NanosecondArray>(arr, "Time64NanosecondArray")?.value(idx);
            let ns = canonical_time_ns(v, TimeUnit::Nanosecond);
            Ok(mix128(TYPE_TAG_TIME ^ (ns as u128)))
        }
        DataType::Timestamp(unit, tz) => {
            let ns = match unit {
                TimeUnit::Second => canonical_timestamp_ns(
                    downcast::<TimestampSecondArray>(arr, "TimestampSecondArray")?.value(idx),
                    TimeUnit::Second,
                ),
                TimeUnit::Millisecond => canonical_timestamp_ns(
                    downcast::<TimestampMillisecondArray>(arr, "TimestampMillisecondArray")?
                        .value(idx),
                    TimeUnit::Millisecond,
                ),
                TimeUnit::Microsecond => canonical_timestamp_ns(
                    downcast::<TimestampMicrosecondArray>(arr, "TimestampMicrosecondArray")?
                        .value(idx),
                    TimeUnit::Microsecond,
                ),
                TimeUnit::Nanosecond => canonical_timestamp_ns(
                    downcast::<TimestampNanosecondArray>(arr, "TimestampNanosecondArray")?
                        .value(idx),
                    TimeUnit::Nanosecond,
                ),
            };
            let tz_kind = classify_tz(tz.as_deref()).map_or(TzKind::LocalNaive, |(k, _)| k);
            Ok(hash_variant_timestamp_ns(ns, tz_kind))
        }
        other => Err(LakeDiffError::Parquet(format!(
            "unsupported Variant shredded scalar type: {other:?}"
        ))),
    }
}

fn hash_shredded_typed_value(
    dict: &VariantMetadataDict<'_>,
    typed: &dyn Array,
    typed_field: Option<&Field>,
    row_idx: usize,
    unshredded_value: Option<&[u8]>,
    depth: usize,
    stats: &mut VariantHashStats,
) -> Result<Option<u128>> {
    if depth > MAX_VARIANT_DEPTH {
        stats.malformed_variant_count += 1;
        return Err(LakeDiffError::Parquet(format!(
            "Variant recursion depth exceeded {MAX_VARIANT_DEPTH}"
        )));
    }

    let typed_is_null = typed.is_null(row_idx);
    if typed_is_null {
        return match unshredded_value {
            Some(v_bytes) => {
                let h = hash_variant_binary_value(dict, v_bytes, depth, stats)?;
                Ok(Some(h))
            }
            None => Ok(None),
        };
    }

    match typed.data_type() {
        DataType::Struct(_) => {
            let st = downcast::<StructArray>(typed, "StructArray")?;
            let mut entries: Vec<(&str, u128)> = Vec::with_capacity(st.num_columns());
            for (field_ref, col_arr) in st.fields().iter().zip(st.columns().iter()) {
                let val_opt = hash_shredded_child(
                    dict,
                    col_arr.as_ref(),
                    Some(field_ref.as_ref()),
                    row_idx,
                    depth + 1,
                    stats,
                )?;
                if let Some(vh) = val_opt {
                    entries.push((field_ref.name().as_str(), vh));
                }
            }

            if let Some(v_bytes) = unshredded_value {
                let unshredded_entries =
                    decode_variant_object_entries(dict, v_bytes, depth, stats)?;
                entries.extend(unshredded_entries);
            }

            let obj_hash = hash_variant_object_entries(&mut entries)?;
            Ok(Some(obj_hash))
        }
        DataType::List(elem_field) | DataType::LargeList(elem_field) => {
            if unshredded_value.is_some() {
                stats.malformed_variant_count += 1;
                return Err(LakeDiffError::Parquet(
                    "conflicting non-null `value` and `typed_value` list in shredded Variant"
                        .to_owned(),
                ));
            }
            let values_arr = match typed.data_type() {
                DataType::List(_) => downcast::<ListArray>(typed, "ListArray")?.value(row_idx),
                DataType::LargeList(_) => {
                    downcast::<LargeListArray>(typed, "LargeListArray")?.value(row_idx)
                }
                _ => unreachable!(),
            };
            let mut elems = Vec::with_capacity(values_arr.len());
            for elem_i in 0..values_arr.len() {
                let elem_hash = hash_shredded_child(
                    dict,
                    values_arr.as_ref(),
                    Some(elem_field.as_ref()),
                    elem_i,
                    depth + 1,
                    stats,
                )?;
                elems.push(elem_hash.unwrap_or_else(|| mix128(TYPE_TAG_VARIANT_NULL)));
            }
            Ok(Some(hash_variant_array_elements(&elems)))
        }
        _ => {
            if unshredded_value.is_some() {
                stats.malformed_variant_count += 1;
                return Err(LakeDiffError::Parquet(
                    "conflicting non-null `value` and scalar `typed_value` in shredded Variant"
                        .to_owned(),
                ));
            }
            let h = hash_shredded_scalar_value(typed, typed_field, row_idx, stats)?;
            Ok(Some(h))
        }
    }
}

fn hash_shredded_variant_struct_row(
    dict: &VariantMetadataDict<'_>,
    st: &StructArray,
    row_idx: usize,
    depth: usize,
    stats: &mut VariantHashStats,
) -> Result<Option<u128>> {
    if st.is_null(row_idx) {
        return Ok(None);
    }
    let val_bytes = match st.column_by_name("value") {
        Some(col) => binary_slice_at(col.as_ref(), row_idx)?,
        None => None,
    };
    let typed_idx = st.fields().iter().position(|f| f.name() == "typed_value");
    match typed_idx {
        Some(idx) => hash_shredded_typed_value(
            dict,
            st.column(idx).as_ref(),
            Some(st.fields()[idx].as_ref()),
            row_idx,
            val_bytes,
            depth,
            stats,
        ),
        None => match val_bytes {
            Some(bytes) => Ok(Some(hash_variant_binary_value(dict, bytes, depth, stats)?)),
            None => Ok(None),
        },
    }
}

fn hash_variant_array_into(
    array: &dyn Array,
    out: &mut [u128],
    null_sentinel: u128,
    stats: &mut VariantHashStats,
) -> Result<()> {
    let len = array.len();
    debug_assert_eq!(out.len(), len);
    if len == 0 {
        return Ok(());
    }

    let null_hash = NULL_SEED ^ null_sentinel;
    if array.null_count() == len {
        out.fill(null_hash);
        return Ok(());
    }

    let st = downcast::<StructArray>(array, "StructArray (Variant)")?;
    let metadata_col = st.column_by_name("metadata").ok_or_else(|| {
        stats.malformed_variant_count += 1;
        LakeDiffError::Parquet("Variant StructArray missing `metadata` field".to_owned())
    })?;

    for (row_idx, slot) in out.iter_mut().enumerate() {
        if st.is_null(row_idx) {
            *slot = null_hash;
            continue;
        }
        let Some(meta_bytes) = binary_slice_at(metadata_col.as_ref(), row_idx)? else {
            *slot = null_hash;
            continue;
        };
        let Some(dict) = VariantMetadataDict::parse(meta_bytes) else {
            stats.malformed_variant_count += 1;
            return Err(LakeDiffError::Parquet(format!(
                "malformed Variant metadata at row {row_idx}"
            )));
        };

        match hash_shredded_variant_struct_row(&dict, st, row_idx, 0, stats)? {
            Some(h) => *slot = h,
            None => *slot = null_hash,
        }
    }

    Ok(())
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;
    use crate::schema::{SchemaAlignOptions, SchemaCompat, diff_schemas};
    use arrow_array::ArrayRef;
    use arrow_array::builder::{Int32Builder, MapBuilder, StringBuilder};
    use arrow_array::types::{ArrowPrimitiveType, Float16Type};
    use arrow_buffer::{OffsetBuffer, ScalarBuffer};
    use arrow_schema::{Field, Fields, Schema};
    use proptest::prelude::*;
    use std::sync::Arc;

    fn hash_single_col(array: ArrayRef, name: &str) -> Vec<u128> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            name,
            array.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![array]).unwrap();
        let mut hasher = ColumnarHasher::new();
        hasher.hash_columns(&batch, &[0], &[name]).unwrap().to_vec()
    }

    #[test]
    fn float_neg_zero_and_nan_canonicalization() {
        let a = Arc::new(Float64Array::from(vec![
            Some(-0.0),
            Some(f64::NAN),
            Some(1.5),
            None,
        ])) as ArrayRef;
        let b = Arc::new(Float64Array::from(vec![
            Some(0.0),
            Some(f64::from_bits(0x7ff8_0000_0000_1234)),
            Some(1.5),
            None,
        ])) as ArrayRef;
        assert_eq!(hash_single_col(a, "x"), hash_single_col(b, "x"));

        type F16 = <Float16Type as ArrowPrimitiveType>::Native;
        let f16_bits = F16::from_f32(-0.0);
        let f16_arr = Arc::new(Float16Array::from(vec![
            Some(f16_bits),
            Some(F16::NAN),
            Some(F16::from_f32(1.5)),
            Some(F16::INFINITY),
            Some(F16::NEG_INFINITY),
        ])) as ArrayRef;
        let f32_arr = Arc::new(Float32Array::from(vec![
            Some(0.0),
            Some(f32::NAN),
            Some(1.5),
            Some(f32::INFINITY),
            Some(f32::NEG_INFINITY),
        ])) as ArrayRef;
        let f64_arr = Arc::new(Float64Array::from(vec![
            Some(-0.0),
            Some(f64::NAN),
            Some(1.5),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
        ])) as ArrayRef;
        assert_eq!(
            hash_single_col(f16_arr.clone(), "x"),
            hash_single_col(f32_arr.clone(), "x")
        );
        assert_eq!(hash_single_col(f32_arr, "x"), hash_single_col(f64_arr, "x"));

        assert_eq!(
            hash_scalar_128(&DefaultScalar::Float32(1.5), 42),
            hash_scalar_128(&DefaultScalar::Float64(1.5), 42)
        );
        assert_eq!(
            hash_scalar_128(&DefaultScalar::Float32(-0.0), 42),
            hash_scalar_128(&DefaultScalar::Float64(0.0), 42)
        );
    }

    #[test]
    fn decimal_scale_and_width_canonicalization() {
        let d32 = Arc::new(
            Decimal32Array::from(vec![Some(1230), Some(0)])
                .with_precision_and_scale(6, 2)
                .unwrap(),
        ) as ArrayRef;
        let d128 = Arc::new(
            Decimal128Array::from(vec![Some(123), Some(0)])
                .with_precision_and_scale(18, 1)
                .unwrap(),
        ) as ArrayRef;
        let d256 = Arc::new(
            Decimal256Array::from(vec![Some(i256::from_i128(123)), Some(i256::ZERO)])
                .with_precision_and_scale(38, 1)
                .unwrap(),
        ) as ArrayRef;
        assert_eq!(
            hash_single_col(d32, "amt"),
            hash_single_col(d128.clone(), "amt")
        );
        assert_eq!(hash_single_col(d128, "amt"), hash_single_col(d256, "amt"));
    }

    #[test]
    fn string_and_binary_representations_match() {
        let s1 = Arc::new(StringArray::from(vec![Some("hello"), None, Some("")])) as ArrayRef;
        let s2 = Arc::new(LargeStringArray::from(vec![Some("hello"), None, Some("")])) as ArrayRef;
        let s3 = Arc::new(StringViewArray::from(vec![Some("hello"), None, Some("")])) as ArrayRef;
        assert_eq!(hash_single_col(s1.clone(), "s"), hash_single_col(s2, "s"));
        assert_eq!(hash_single_col(s1, "s"), hash_single_col(s3, "s"));

        let b1 = Arc::new(BinaryArray::from(vec![Some(b"abc".as_slice()), None])) as ArrayRef;
        let b2 = Arc::new(BinaryViewArray::from(vec![Some(b"abc".as_slice()), None])) as ArrayRef;
        assert_eq!(hash_single_col(b1, "b"), hash_single_col(b2, "b"));
    }

    #[test]
    fn date_and_timestamp_units_match() {
        let d32 = Arc::new(Date32Array::from(vec![Some(10), Some(-1), None])) as ArrayRef;
        let d64 = Arc::new(Date64Array::from(vec![
            Some(10 * 86_400_000),
            Some(-86_400_000),
            None,
        ])) as ArrayRef;
        assert_eq!(hash_single_col(d32, "d"), hash_single_col(d64, "d"));

        // Non-midnight Date64 must differ from midnight Date64 / Date32
        let d64_non_midnight =
            Arc::new(Date64Array::from(vec![Some(10 * 86_400_000 + 1234)])) as ArrayRef;
        let d32_midnight = Arc::new(Date32Array::from(vec![Some(10)])) as ArrayRef;
        assert_ne!(
            hash_single_col(d64_non_midnight, "d"),
            hash_single_col(d32_midnight, "d")
        );

        // 0001-01-01 and 9999-12-31 in seconds vs milliseconds
        let min_s = -62_135_596_800_i64;
        let max_s = 253_402_214_400_i64;
        let ts_s = Arc::new(TimestampSecondArray::from(vec![Some(min_s), Some(max_s)])) as ArrayRef;
        let ts_ms = Arc::new(TimestampMillisecondArray::from(vec![
            Some(min_s * 1000),
            Some(max_s * 1000),
        ])) as ArrayRef;
        assert_eq!(hash_single_col(ts_s, "ts"), hash_single_col(ts_ms, "ts"));
    }

    #[test]
    fn dictionary_and_ree_match_flat() {
        let flat = Arc::new(StringArray::from(vec![
            Some("a"),
            Some("a"),
            Some("b"),
            None,
            Some("a"),
        ])) as ArrayRef;

        let keys = Int32Array::from(vec![Some(0), Some(0), Some(1), None, Some(0)]);
        let dict_vals = Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef;
        let dict = Arc::new(DictionaryArray::new(keys, dict_vals)) as ArrayRef;

        let run_ends = Int32Array::from(vec![2, 3, 4, 5]);
        let run_vals = Arc::new(StringArray::from(vec![
            Some("a"),
            Some("b"),
            None,
            Some("a"),
        ])) as ArrayRef;
        let ree =
            Arc::new(RunArray::<Int32Type>::try_new(&run_ends, &run_vals).unwrap()) as ArrayRef;

        let h_flat = hash_single_col(flat, "k");
        assert_eq!(h_flat, hash_single_col(dict, "k"));
        assert_eq!(h_flat, hash_single_col(ree, "k"));
    }

    #[test]
    fn map_key_order_invariance() {
        let mut b1 = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        b1.keys().append_value("k1");
        b1.values().append_value(1);
        b1.keys().append_value("k2");
        b1.values().append_value(2);
        b1.append(true).unwrap();
        let m1 = Arc::new(b1.finish()) as ArrayRef;

        let mut b2 = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        b2.keys().append_value("k2");
        b2.values().append_value(2);
        b2.keys().append_value("k1");
        b2.values().append_value(1);
        b2.append(true).unwrap();
        let m2 = Arc::new(b2.finish()) as ArrayRef;

        assert_eq!(hash_single_col(m1, "m"), hash_single_col(m2, "m"));
    }

    #[test]
    fn null_position_sensitivity_and_column_reorder_invariance() {
        let schema1 = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Utf8, true),
            Field::new("b", DataType::Utf8, true),
        ]));
        let b1 = RecordBatch::try_new(
            schema1,
            vec![
                Arc::new(StringArray::from(vec![None, Some("a")])),
                Arc::new(StringArray::from(vec![Some("a"), None])),
            ],
        )
        .unwrap();

        let mut hasher = ColumnarHasher::new();
        let h1 = hasher
            .hash_columns(&b1, &[0, 1], &["a", "b"])
            .unwrap()
            .to_vec();
        assert_ne!(h1[0], h1[1], "(NULL, 'a') must differ from ('a', NULL)");

        // Reordered physical columns
        let schema2 = Arc::new(Schema::new(vec![
            Field::new("b", DataType::Utf8, true),
            Field::new("a", DataType::Utf8, true),
        ]));
        let b2 = RecordBatch::try_new(
            schema2,
            vec![
                Arc::new(StringArray::from(vec![Some("a"), None])),
                Arc::new(StringArray::from(vec![None, Some("a")])),
            ],
        )
        .unwrap();
        let h2 = hasher
            .hash_columns(&b2, &[0, 1], &["b", "a"])
            .unwrap()
            .to_vec();
        assert_eq!(h1, h2);
    }

    #[test]
    fn list_representations_and_lossy_schema_check() {
        let vals = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let item_field = Arc::new(Field::new("item", DataType::Int32, true));
        let l1 = Arc::new(ListArray::new(
            item_field.clone(),
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 2, 3])),
            vals.clone(),
            None,
        )) as ArrayRef;
        let lv = Arc::new(ListViewArray::new(
            item_field,
            ScalarBuffer::from(vec![0, 2]),
            ScalarBuffer::from(vec![2, 1]),
            vals,
            None,
        )) as ArrayRef;
        assert_eq!(hash_single_col(l1, "lst"), hash_single_col(lv, "lst"));

        let s_left = Schema::new(vec![
            Field::new("d", DataType::Decimal128(10, 2), true),
            Field::new("f", DataType::Float64, true),
        ]);
        let s_right = Schema::new(vec![
            Field::new("d", DataType::Float64, true),
            Field::new("f", DataType::Float32, true),
        ]);
        let diff = diff_schemas(&s_left, &s_right, &SchemaAlignOptions::default());
        assert_eq!(diff.changed.len(), 2);
        assert!(
            diff.changed
                .iter()
                .all(|c| c.compat == SchemaCompat::LossyNumeric)
        );
    }

    #[test]
    fn struct_field_order_invariance() {
        let f_a = Arc::new(Field::new("a", DataType::Int32, false));
        let f_b = Arc::new(Field::new("b", DataType::Utf8, false));
        let c_a = Arc::new(Int32Array::from(vec![10])) as ArrayRef;
        let c_b = Arc::new(StringArray::from(vec!["hi"])) as ArrayRef;

        let s1 = Arc::new(StructArray::new(
            Fields::from(vec![f_a.clone(), f_b.clone()]),
            vec![c_a.clone(), c_b.clone()],
            None,
        )) as ArrayRef;
        let s2 = Arc::new(StructArray::new(
            Fields::from(vec![f_b, f_a]),
            vec![c_b, c_a],
            None,
        )) as ArrayRef;

        assert_eq!(hash_single_col(s1, "st"), hash_single_col(s2, "st"));
    }

    #[test]
    fn fold_u128_to_u64_avalanche_and_no_xor_cancel() {
        let a = fold_u128_to_u64(0x0000_0000_0000_0001_0000_0000_0000_0000);
        let b = fold_u128_to_u64(0x0000_0000_0000_0000_0000_0000_0000_0001);
        let c = fold_u128_to_u64(0);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);

        // Two post-(x ^= x >> 64) outputs with identical y_lo and differing y_hi:
        // lo ^ hi would cancel y_hi to the same value, whereas fold_u128_to_u64 distinguishes them.
        let y_lo: u64 = 0x1234_5678_9ABC_DEF0;
        let y_hi_1: u64 = 0xAAAA_BBBB_CCCC_DDDD;
        let y_hi_2: u64 = 0x1111_2222_3333_4444;
        let h1 = (u128::from(y_hi_1) << 64) | u128::from(y_lo ^ y_hi_1);
        let h2 = (u128::from(y_hi_2) << 64) | u128::from(y_lo ^ y_hi_2);
        assert_eq!((h1 as u64) ^ ((h1 >> 64) as u64), y_lo);
        assert_eq!((h2 as u64) ^ ((h2 >> 64) as u64), y_lo);
        assert_ne!(fold_u128_to_u64(h1), fold_u128_to_u64(h2));
    }

    #[test]
    fn hash_columns_u64_zero_value_columns_and_zero_rows() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let non_empty = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let mut hasher = ColumnarHasher::new();

        let empty_cols_u64 = hasher
            .hash_columns_u64(&non_empty, &[], &[])
            .unwrap()
            .to_vec();
        let expected_const = fold_u128_to_u64(ROW_INIT_SEED);
        assert_ne!(expected_const, 0);
        assert_eq!(empty_cols_u64, vec![expected_const; 3]);

        let specs_empty_u64 = hasher
            .hash_columns_with_defaults_u64(&non_empty, &[])
            .unwrap()
            .to_vec();
        assert_eq!(specs_empty_u64, vec![expected_const; 3]);

        let zero_rows = RecordBatch::new_empty(schema);
        assert!(
            hasher
                .hash_columns_u64(&zero_rows, &[0], &["id"])
                .unwrap()
                .is_empty()
        );
        assert!(
            hasher
                .hash_columns_with_defaults_u64(
                    &zero_rows,
                    &[ColumnHashSpec {
                        canonical_name: "id",
                        input: ColumnInput::BatchCol(0),
                    }]
                )
                .unwrap()
                .is_empty()
        );
    }

    fn assert_scalar_matches_array(array: ArrayRef, scalar: DefaultScalar, name: &str) {
        let phys_schema = Arc::new(Schema::new(vec![Field::new(
            name,
            array.data_type().clone(),
            true,
        )]));
        let phys_batch = RecordBatch::try_new(phys_schema, vec![array]).unwrap();

        let dummy_schema = Arc::new(Schema::new(vec![Field::new(
            "dummy",
            DataType::Int32,
            false,
        )]));
        let dummy_batch =
            RecordBatch::try_new(dummy_schema, vec![Arc::new(Int32Array::from(vec![0]))]).unwrap();

        let mut h1 = ColumnarHasher::new();
        let phys_128 = h1
            .hash_columns(&phys_batch, &[0], &[name])
            .unwrap()
            .to_vec();
        let phys_64 = h1
            .hash_columns_u64(&phys_batch, &[0], &[name])
            .unwrap()
            .to_vec();

        let specs = [ColumnHashSpec {
            canonical_name: name,
            input: ColumnInput::Default(&scalar),
        }];
        let def_128 = h1
            .hash_columns_with_defaults(&dummy_batch, &specs)
            .unwrap()
            .to_vec();
        let def_64 = h1
            .hash_columns_with_defaults_u64(&dummy_batch, &specs)
            .unwrap()
            .to_vec();

        assert_eq!(phys_128, def_128, "128-bit mismatch for column `{name}`");
        assert_eq!(phys_64, def_64, "64-bit mismatch for column `{name}`");
    }

    #[test]
    fn default_scalar_matches_batch_all_types() {
        use arrow_array::NullArray;
        use arrow_array::builder::ListBuilder;

        // 1. Null
        assert_scalar_matches_array(Arc::new(NullArray::new(1)), DefaultScalar::Null, "c_null");

        // 2. Bool
        assert_scalar_matches_array(
            Arc::new(BooleanArray::from(vec![Some(true)])),
            DefaultScalar::Bool(true),
            "c_bool",
        );

        // 3. Int & UInt
        assert_scalar_matches_array(
            Arc::new(Int16Array::from(vec![Some(-42)])),
            DefaultScalar::Int(-42),
            "c_int",
        );
        assert_scalar_matches_array(
            Arc::new(UInt64Array::from(vec![Some(u64::MAX)])),
            DefaultScalar::UInt(u128::from(u64::MAX)),
            "c_uint",
        );
        assert_scalar_matches_array(
            Arc::new(UInt32Array::from(vec![Some(77)])),
            DefaultScalar::Int(77),
            "c_uint_as_int",
        );

        // 4. Float32 (-0.0 == +0.0, NaN == NaN)
        assert_scalar_matches_array(
            Arc::new(Float32Array::from(vec![Some(-0.0)])),
            DefaultScalar::Float32(0.0),
            "c_f32_zero",
        );
        assert_scalar_matches_array(
            Arc::new(Float32Array::from(vec![Some(f32::from_bits(0x7fc0_1234))])),
            DefaultScalar::Float32(f32::NAN),
            "c_f32_nan",
        );

        // 5. Float64 (-0.0 == +0.0, NaN == NaN)
        assert_scalar_matches_array(
            Arc::new(Float64Array::from(vec![Some(-0.0)])),
            DefaultScalar::Float64(0.0),
            "c_f64_zero",
        );
        assert_scalar_matches_array(
            Arc::new(Float64Array::from(vec![Some(f64::from_bits(
                0x7ff8_0000_0000_0099,
            ))])),
            DefaultScalar::Float64(f64::NAN),
            "c_f64_nan",
        );

        // 6. Decimal (different width/scale)
        assert_scalar_matches_array(
            Arc::new(
                Decimal128Array::from(vec![Some(1230)])
                    .with_precision_and_scale(18, 2)
                    .unwrap(),
            ),
            DefaultScalar::decimal128(123, 1),
            "c_dec",
        );

        // 7. String (Utf8View)
        assert_scalar_matches_array(
            Arc::new(StringViewArray::from(vec![Some("hello-world")])),
            DefaultScalar::String("hello-world".to_owned()),
            "c_str",
        );

        // 8. Binary (FixedSizeBinary)
        assert_scalar_matches_array(
            Arc::new(
                FixedSizeBinaryArray::try_from_iter([b"abcd".as_slice()].into_iter()).unwrap(),
            ),
            DefaultScalar::Binary(b"abcd".to_vec()),
            "c_bin",
        );

        // 9. DateDays (Date64)
        assert_scalar_matches_array(
            Arc::new(Date64Array::from(vec![Some(19_000 * 86_400_000)])),
            DefaultScalar::DateDays(19_000),
            "c_date",
        );

        // 10. TimestampNs (from Second)
        assert_scalar_matches_array(
            Arc::new(TimestampSecondArray::from(vec![Some(1_700_000_000)])),
            DefaultScalar::timestamp_from_unit(1_700_000_000, TimeUnit::Second, TzKind::LocalNaive),
            "c_ts",
        );

        // 11. List
        let mut lb = ListBuilder::new(Int32Builder::new());
        lb.values().append_value(10);
        lb.values().append_null();
        lb.values().append_value(20);
        lb.append(true);
        assert_scalar_matches_array(
            Arc::new(lb.finish()),
            DefaultScalar::List(vec![
                DefaultScalar::Int(10),
                DefaultScalar::Null,
                DefaultScalar::Int(20),
            ]),
            "c_list",
        );

        // 12. Struct (unordered fields in DefaultScalar)
        let st = StructArray::new(
            Fields::from(vec![
                Arc::new(Field::new("a", DataType::Int32, false)),
                Arc::new(Field::new("b", DataType::Utf8, true)),
            ]),
            vec![
                Arc::new(Int32Array::from(vec![5])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("ok")])) as ArrayRef,
            ],
            None,
        );
        assert_scalar_matches_array(
            Arc::new(st),
            DefaultScalar::Struct(vec![
                ("b".to_owned(), DefaultScalar::String("ok".to_owned())),
                ("a".to_owned(), DefaultScalar::Int(5)),
            ]),
            "c_struct",
        );

        // 13. Map (reversed entry order)
        let mut mb = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        mb.keys().append_value("k1");
        mb.values().append_value(1);
        mb.keys().append_value("k2");
        mb.values().append_value(2);
        mb.append(true).unwrap();
        assert_scalar_matches_array(
            Arc::new(mb.finish()),
            DefaultScalar::Map(vec![
                (
                    DefaultScalar::String("k2".to_owned()),
                    DefaultScalar::Int(2),
                ),
                (
                    DefaultScalar::String("k1".to_owned()),
                    DefaultScalar::Int(1),
                ),
            ]),
            "c_map",
        );
    }

    #[test]
    fn default_scalar_canonical_sort_order_invariance() {
        // Full table has 5 columns: alpha (default 99), id (present), mid (default "def"), notes (present), zebra (default NULL)
        let full_schema = Arc::new(Schema::new(vec![
            Field::new("zebra", DataType::Utf8, true),
            Field::new("notes", DataType::Utf8, true),
            Field::new("mid", DataType::Utf8, true),
            Field::new("id", DataType::Int64, false),
            Field::new("alpha", DataType::Int32, true),
        ]));
        let full_batch = RecordBatch::try_new(
            full_schema,
            vec![
                Arc::new(StringArray::from(vec![None::<&str>, None::<&str>])),
                Arc::new(StringArray::from(vec![Some("n1"), Some("n2")])),
                Arc::new(StringArray::from(vec![Some("def"), Some("def")])),
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![Some(99), Some(99)])),
            ],
        )
        .unwrap();

        let old_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("notes", DataType::Utf8, true),
        ]));
        let old_batch = RecordBatch::try_new(
            old_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec![Some("n1"), Some("n2")])),
            ],
        )
        .unwrap();

        let mut h = ColumnarHasher::new();
        let expected_128 = h
            .hash_columns(
                &full_batch,
                &[0, 1, 2, 3, 4],
                &["zebra", "notes", "mid", "id", "alpha"],
            )
            .unwrap()
            .to_vec();
        let expected_64 = h
            .hash_columns_u64(
                &full_batch,
                &[0, 1, 2, 3, 4],
                &["zebra", "notes", "mid", "id", "alpha"],
            )
            .unwrap()
            .to_vec();

        let d_alpha = DefaultScalar::Int(99);
        let d_mid = DefaultScalar::String("def".to_owned());
        let d_zebra = DefaultScalar::Null;

        // Deliberately unsorted spec order
        let specs = [
            ColumnHashSpec {
                canonical_name: "notes",
                input: ColumnInput::BatchCol(1),
            },
            ColumnHashSpec {
                canonical_name: "zebra",
                input: ColumnInput::Default(&d_zebra),
            },
            ColumnHashSpec {
                canonical_name: "alpha",
                input: ColumnInput::Default(&d_alpha),
            },
            ColumnHashSpec {
                canonical_name: "id",
                input: ColumnInput::BatchCol(0),
            },
            ColumnHashSpec {
                canonical_name: "mid",
                input: ColumnInput::Default(&d_mid),
            },
        ];

        let actual_128 = h
            .hash_columns_with_defaults(&old_batch, &specs)
            .unwrap()
            .to_vec();
        let actual_64 = h
            .hash_columns_with_defaults_u64(&old_batch, &specs)
            .unwrap()
            .to_vec();

        assert_eq!(actual_128, expected_128);
        assert_eq!(actual_64, expected_64);
    }

    #[test]
    fn sliced_arrays_match_unsliced() {
        use arrow_array::builder::FixedSizeListBuilder;

        // FixedSizeListArray (exercises the slice-offset fix at hasher.rs)
        let mut fsl_b = FixedSizeListBuilder::new(Int32Builder::new(), 2);
        for pair in [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]] {
            fsl_b.values().append_slice(&pair);
            fsl_b.append(true);
        }
        let fsl_full = fsl_b.finish();
        let fsl_sliced = Arc::new(fsl_full.slice(2, 3)) as ArrayRef;

        let mut fsl_b_expected = FixedSizeListBuilder::new(Int32Builder::new(), 2);
        for pair in [[5, 6], [7, 8], [9, 10]] {
            fsl_b_expected.values().append_slice(&pair);
            fsl_b_expected.append(true);
        }
        let fsl_expected = Arc::new(fsl_b_expected.finish()) as ArrayRef;
        assert_eq!(
            hash_single_col(fsl_sliced, "fsl"),
            hash_single_col(fsl_expected, "fsl")
        );

        // ListArray
        let item_field = Arc::new(Field::new("item", DataType::Int32, true));
        let full_list = ListArray::new(
            item_field.clone(),
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 1, 2, 4, 5])),
            Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50])),
            None,
        );
        let sliced_list = Arc::new(full_list.slice(2, 2)) as ArrayRef;
        let exp_list = Arc::new(ListArray::new(
            item_field,
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 2, 3])),
            Arc::new(Int32Array::from(vec![30, 40, 50])),
            None,
        )) as ArrayRef;
        assert_eq!(
            hash_single_col(sliced_list, "lst"),
            hash_single_col(exp_list, "lst")
        );

        // DictionaryArray
        let dict_full = DictionaryArray::new(
            Int32Array::from(vec![Some(0), Some(1), Some(1), None, Some(0)]),
            Arc::new(StringArray::from(vec!["x", "y"])),
        );
        let dict_sliced = Arc::new(dict_full.slice(2, 3)) as ArrayRef;
        let dict_exp = Arc::new(DictionaryArray::new(
            Int32Array::from(vec![Some(1), None, Some(0)]),
            Arc::new(StringArray::from(vec!["x", "y"])),
        )) as ArrayRef;
        assert_eq!(
            hash_single_col(dict_sliced, "d"),
            hash_single_col(dict_exp, "d")
        );

        // RunArray
        let ree_full = RunArray::<Int32Type>::try_new(
            &Int32Array::from(vec![2, 4, 5]),
            &(Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("c")])) as ArrayRef),
        )
        .unwrap();
        let ree_sliced = Arc::new(ree_full.slice(1, 3)) as ArrayRef; // [a, b, b]
        let ree_exp =
            Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("b")])) as ArrayRef;
        assert_eq!(
            hash_single_col(ree_sliced, "r"),
            hash_single_col(ree_exp, "r")
        );

        // StructArray
        let st_full = StructArray::new(
            Fields::from(vec![Arc::new(Field::new("v", DataType::Int32, false))]),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4])) as ArrayRef],
            None,
        );
        let st_sliced = Arc::new(st_full.slice(2, 2)) as ArrayRef;
        let st_exp = Arc::new(StructArray::new(
            Fields::from(vec![Arc::new(Field::new("v", DataType::Int32, false))]),
            vec![Arc::new(Int32Array::from(vec![3, 4])) as ArrayRef],
            None,
        )) as ArrayRef;
        assert_eq!(
            hash_single_col(st_sliced, "s"),
            hash_single_col(st_exp, "s")
        );

        // MapArray
        let mut mb = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        mb.keys().append_value("a");
        mb.values().append_value(1);
        mb.append(true).unwrap();
        mb.keys().append_value("b");
        mb.values().append_value(2);
        mb.append(true).unwrap();
        let map_full = mb.finish();
        let map_sliced = Arc::new(map_full.slice(1, 1)) as ArrayRef;

        let mut mb_exp = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        mb_exp.keys().append_value("b");
        mb_exp.values().append_value(2);
        mb_exp.append(true).unwrap();
        let map_exp = Arc::new(mb_exp.finish()) as ArrayRef;
        assert_eq!(
            hash_single_col(map_sliced, "m"),
            hash_single_col(map_exp, "m")
        );
    }

    #[test]
    fn canonicalized_float_count_primitives_nulls_and_reset() {
        type F16 = <Float16Type as ArrowPrimitiveType>::Native;
        let schema = Arc::new(Schema::new(vec![
            Field::new("f16", DataType::Float16, true),
            Field::new("f32", DataType::Float32, true),
            Field::new("f64", DataType::Float64, true),
            Field::new("all_null", DataType::Float64, true),
        ]));
        let f16_arr = Arc::new(Float16Array::from(vec![
            Some(F16::from_f32(-0.0)),
            Some(F16::from_f32(0.0)),
            Some(F16::NAN),
            None,
        ])) as ArrayRef;
        let f32_arr = Arc::new(Float32Array::from(vec![
            Some(0.0),
            Some(-0.0),
            Some(f32::from_bits(0x7fc0_1234)), // payloaded NaN
            Some(3.5),
        ])) as ArrayRef;
        let f64_arr = Arc::new(Float64Array::from(vec![
            Some(f64::NAN),                              // quiet NaN
            Some(f64::from_bits(0x7ff8_0000_0000_0042)), // payloaded NaN
            Some(0.0),                                   // +0.0 -> not counted
            Some(-42.5),                                 // normal finite -> not counted
        ])) as ArrayRef;
        let all_null = Arc::new(Float64Array::from(vec![None, None, None, None])) as ArrayRef;

        let batch =
            RecordBatch::try_new(schema, vec![f16_arr, f32_arr, f64_arr, all_null]).unwrap();
        let mut hasher = ColumnarHasher::new();
        assert_eq!(hasher.canonicalized_float_count(), 0);

        // f16: 2 (-0.0, NaN); f32: 2 (-0.0, payloaded NaN); f64: 2 (quiet NaN, payloaded NaN); all_null: 0 -> total 6
        hasher
            .hash_columns(&batch, &[0, 1, 2, 3], &["f16", "f32", "f64", "all_null"])
            .unwrap();
        assert_eq!(hasher.canonicalized_float_count(), 6);

        // Accumulates across calls (another 6 -> 12)
        hasher
            .hash_columns_u64(&batch, &[0, 1, 2, 3], &["f16", "f32", "f64", "all_null"])
            .unwrap();
        assert_eq!(hasher.canonicalized_float_count(), 12);

        hasher.reset_canonicalized_float_count();
        assert_eq!(hasher.canonicalized_float_count(), 0);
    }

    #[test]
    fn canonicalized_float_count_dictionary_and_ree() {
        // Dictionary values: index 0 = -0.0 (used 3x), index 1 = +0.0 (used 1x), index 2 = NaN (UNUSED!)
        let dict_vals = Arc::new(Float64Array::from(vec![-0.0, 0.0, f64::NAN])) as ArrayRef;
        let keys = Int32Array::from(vec![Some(0), Some(1), None, Some(0), Some(0)]);
        let dict = Arc::new(DictionaryArray::new(keys, dict_vals)) as ArrayRef;

        let schema = Arc::new(Schema::new(vec![Field::new(
            "d",
            dict.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![dict]).unwrap();
        let mut hasher = ColumnarHasher::new();
        hasher.hash_columns(&batch, &[0], &["d"]).unwrap();
        assert_eq!(hasher.canonicalized_float_count(), 3);

        // RunEndEncoded: [(-0.0)x3, (+0.0)x2, (NaN)x4, NULLx2] -> slice(1, 7) = [(-0.0)x2, (+0.0)x2, (NaN)x3] = 5
        let run_ends = Int32Array::from(vec![3, 5, 9, 11]);
        let run_vals = Arc::new(Float64Array::from(vec![
            Some(-0.0),
            Some(0.0),
            Some(f64::NAN),
            None,
        ])) as ArrayRef;
        let ree = RunArray::<Int32Type>::try_new(&run_ends, &run_vals).unwrap();
        let ree_sliced = Arc::new(ree.slice(1, 7)) as ArrayRef;

        let ree_schema = Arc::new(Schema::new(vec![Field::new(
            "r",
            ree_sliced.data_type().clone(),
            true,
        )]));
        let ree_batch = RecordBatch::try_new(ree_schema, vec![ree_sliced]).unwrap();
        hasher.reset_canonicalized_float_count();
        hasher.hash_columns(&ree_batch, &[0], &["r"]).unwrap();
        assert_eq!(hasher.canonicalized_float_count(), 5);
    }

    #[test]
    fn canonicalized_float_count_nested_sliced_and_struct_null_mask() {
        use arrow_array::builder::FixedSizeListBuilder;
        use arrow_array::builder::Float64Builder;
        use arrow_buffer::NullBuffer;

        // 1. Sliced ListArray: full has [[-0.0], [NaN], [-0.0, 0.0, NaN], NULL([NaN])]
        // Slice(2, 2) keeps only index 2 (2 canon floats) and index 3 (NULL -> 0 canon floats).
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let full_list = ListArray::new(
            item_field,
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 1, 2, 5, 6])),
            Arc::new(Float64Array::from(vec![
                Some(-0.0),
                Some(f64::NAN),
                Some(-0.0),
                Some(0.0),
                Some(f64::NAN),
                Some(f64::NAN),
            ])),
            Some(NullBuffer::from(vec![true, true, true, false])),
        );
        let sliced_list = Arc::new(full_list.slice(2, 2)) as ArrayRef;

        // 2. Sliced FixedSizeListArray(2): full has [[-0.0, NaN], [0.0, -0.0], [1.0, NaN]]
        // Slice(1, 2) keeps [0.0, -0.0] (1) + [1.0, NaN] (1) = 2
        let mut fsl_b = FixedSizeListBuilder::new(Float64Builder::new(), 2);
        for pair in [[-0.0, f64::NAN], [0.0, -0.0], [1.0, f64::NAN]] {
            fsl_b.values().append_slice(&pair);
            fsl_b.append(true);
        }
        let full_fsl = fsl_b.finish();
        let sliced_fsl = Arc::new(full_fsl.slice(1, 2)) as ArrayRef;

        // 3. StructArray with null mask: row 0 valid (-0.0, 1), row 1 NULL (child has NaN that MUST be ignored!)
        let st = Arc::new(StructArray::new(
            Fields::from(vec![
                Arc::new(Field::new("x", DataType::Float64, true)),
                Arc::new(Field::new("y", DataType::Int32, true)),
            ]),
            vec![
                Arc::new(Float64Array::from(vec![Some(-0.0), Some(f64::NAN)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(1), Some(2)])) as ArrayRef,
            ],
            Some(NullBuffer::from(vec![true, false])),
        )) as ArrayRef;

        let schema = Arc::new(Schema::new(vec![
            Field::new("lst", sliced_list.data_type().clone(), true),
            Field::new("fsl", sliced_fsl.data_type().clone(), true),
            Field::new("st", st.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(schema, vec![sliced_list, sliced_fsl, st]).unwrap();
        let mut hasher = ColumnarHasher::new();
        hasher
            .hash_columns(&batch, &[0, 1, 2], &["lst", "fsl", "st"])
            .unwrap();
        // lst=2, fsl=2, st=1 -> total 5
        assert_eq!(hasher.canonicalized_float_count(), 5);
    }

    #[test]
    fn canonicalized_float_count_default_scalars_and_map() {
        use arrow_array::builder::Float64Builder;

        let mut mb = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
        mb.keys().append_value("a");
        mb.values().append_value(-0.0);
        mb.keys().append_value("b");
        mb.values().append_value(0.0);
        mb.append(true).unwrap();
        mb.keys().append_value("c");
        mb.values().append_value(f64::NAN);
        mb.append(true).unwrap();
        let map_arr = Arc::new(mb.finish()) as ArrayRef;

        let schema = Arc::new(Schema::new(vec![Field::new(
            "m",
            map_arr.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![map_arr]).unwrap();

        let def_neg_zero = DefaultScalar::Float64(-0.0);
        let def_pos_zero = DefaultScalar::Float64(0.0);
        let def_nested = DefaultScalar::Struct(vec![
            ("x".to_owned(), DefaultScalar::Float32(f32::NAN)),
            (
                "l".to_owned(),
                DefaultScalar::List(vec![
                    DefaultScalar::Float64(-0.0),
                    DefaultScalar::Float64(1.0),
                ]),
            ),
        ]);
        let specs = [
            ColumnHashSpec {
                canonical_name: "m",
                input: ColumnInput::BatchCol(0),
            },
            ColumnHashSpec {
                canonical_name: "d1",
                input: ColumnInput::Default(&def_neg_zero),
            },
            ColumnHashSpec {
                canonical_name: "d2",
                input: ColumnInput::Default(&def_pos_zero),
            },
            ColumnHashSpec {
                canonical_name: "d3",
                input: ColumnInput::Default(&def_nested),
            },
        ];

        let mut hasher = ColumnarHasher::new();
        hasher
            .hash_columns_with_defaults_u64(&batch, &specs)
            .unwrap();
        // map: 2 (-0.0, NaN); d1: 1 * 2 rows = 2; d2: 0; d3: 2 * 2 rows = 4 -> total 8
        assert_eq!(hasher.canonicalized_float_count(), 8);

        // 0-row batch must contribute 0 even with Float defaults
        let empty = RecordBatch::new_empty(schema);
        hasher.reset_canonicalized_float_count();
        hasher.hash_columns_with_defaults(&empty, &specs).unwrap();
        assert_eq!(hasher.canonicalized_float_count(), 0);
    }

    proptest! {
        #[test]
        fn prop_decimal_trailing_zero_invariance(val in -1_000_000_000_i128..=1_000_000_000_i128, scale in -10_i8..=20_i8) {
            let scaled_up = val * 10;
            let s1 = scale;
            let s2 = scale + 1;
            let d1 = Arc::new(Decimal128Array::from(vec![Some(val)]).with_precision_and_scale(38, s1).unwrap()) as ArrayRef;
            let d2 = Arc::new(Decimal128Array::from(vec![Some(scaled_up)]).with_precision_and_scale(38, s2).unwrap()) as ArrayRef;
            prop_assert_eq!(hash_single_col(d1, "dec"), hash_single_col(d2, "dec"));
        }

        #[test]
        fn prop_int_width_invariance(val in i8::MIN..=i8::MAX) {
            let a8 = Arc::new(Int8Array::from(vec![Some(val)])) as ArrayRef;
            let a64 = Arc::new(Int64Array::from(vec![Some(i64::from(val))])) as ArrayRef;
            prop_assert_eq!(hash_single_col(a8, "n"), hash_single_col(a64, "n"));
        }

        #[test]
        fn prop_utf8_view_matches_utf8(s in "\\PC{0,64}") {
            let u = Arc::new(StringArray::from(vec![Some(s.as_str())])) as ArrayRef;
            let v = Arc::new(StringViewArray::from(vec![Some(s.as_str())])) as ArrayRef;
            prop_assert_eq!(hash_single_col(u, "txt"), hash_single_col(v, "txt"));
        }

        #[test]
        fn prop_default_scalar_equivalence(
            present_i in any::<i64>(),
            def_i in any::<i64>(),
            def_s in "[a-z0-9]{0,16}",
            def_b in any::<bool>(),
            use_null in any::<bool>(),
        ) {
            let full_schema = Arc::new(Schema::new(vec![
                Field::new("b_str", DataType::Utf8, true),
                Field::new("a_int", DataType::Int64, false),
                Field::new("d_bool", DataType::Boolean, true),
                Field::new("c_pres", DataType::Int64, false),
            ]));
            let bool_arr = if use_null {
                BooleanArray::from(vec![None])
            } else {
                BooleanArray::from(vec![Some(def_b)])
            };
            let full_batch = RecordBatch::try_new(
                full_schema,
                vec![
                    Arc::new(StringArray::from(vec![Some(def_s.as_str())])),
                    Arc::new(Int64Array::from(vec![def_i])),
                    Arc::new(bool_arr),
                    Arc::new(Int64Array::from(vec![present_i])),
                ],
            ).unwrap();

            let partial_schema = Arc::new(Schema::new(vec![
                Field::new("c_pres", DataType::Int64, false),
            ]));
            let partial_batch = RecordBatch::try_new(
                partial_schema,
                vec![Arc::new(Int64Array::from(vec![present_i]))],
            ).unwrap();

            let s_int = DefaultScalar::Int(i128::from(def_i));
            let s_str = DefaultScalar::String(def_s);
            let s_bool = if use_null {
                DefaultScalar::Null
            } else {
                DefaultScalar::Bool(def_b)
            };

            let specs = [
                ColumnHashSpec { canonical_name: "d_bool", input: ColumnInput::Default(&s_bool) },
                ColumnHashSpec { canonical_name: "c_pres", input: ColumnInput::BatchCol(0) },
                ColumnHashSpec { canonical_name: "a_int", input: ColumnInput::Default(&s_int) },
                ColumnHashSpec { canonical_name: "b_str", input: ColumnInput::Default(&s_str) },
            ];

            let mut h = ColumnarHasher::new();
            let expected = h.hash_columns_u64(&full_batch, &[0, 1, 2, 3], &["b_str", "a_int", "d_bool", "c_pres"]).unwrap().to_vec();
            let actual = h.hash_columns_with_defaults_u64(&partial_batch, &specs).unwrap().to_vec();
            prop_assert_eq!(actual, expected);
        }
    }

    #[test]
    fn time_duration_and_interval_hashing() {
        use arrow_buffer::{IntervalDayTime, IntervalMonthDayNano};

        // Time32(Second) == Time32(Millisecond) == Time64(Microsecond) == Time64(Nanosecond)
        let t_s = Arc::new(Time32SecondArray::from(vec![Some(3661), None])) as ArrayRef;
        let t_ms = Arc::new(Time32MillisecondArray::from(vec![Some(3_661_000), None])) as ArrayRef;
        let t_us = Arc::new(Time64MicrosecondArray::from(vec![
            Some(3_661_000_000),
            None,
        ])) as ArrayRef;
        let t_ns = Arc::new(Time64NanosecondArray::from(vec![
            Some(3_661_000_000_000),
            None,
        ])) as ArrayRef;
        let h_time = hash_single_col(t_s, "t");
        assert_eq!(h_time, hash_single_col(t_ms, "t"));
        assert_eq!(h_time, hash_single_col(t_us, "t"));
        assert_eq!(h_time, hash_single_col(t_ns, "t"));

        // Duration(Second) == Duration(Millisecond) == Duration(Microsecond) == Duration(Nanosecond)
        let dur_s = Arc::new(DurationSecondArray::from(vec![Some(-5), None])) as ArrayRef;
        let dur_ms = Arc::new(DurationMillisecondArray::from(vec![Some(-5_000), None])) as ArrayRef;
        let dur_us =
            Arc::new(DurationMicrosecondArray::from(vec![Some(-5_000_000), None])) as ArrayRef;
        let dur_ns = Arc::new(DurationNanosecondArray::from(vec![
            Some(-5_000_000_000),
            None,
        ])) as ArrayRef;
        let h_dur = hash_single_col(dur_s, "t");
        assert_eq!(h_dur, hash_single_col(dur_ms, "t"));
        assert_eq!(h_dur, hash_single_col(dur_us, "t"));
        assert_eq!(h_dur, hash_single_col(dur_ns, "t"));
        // Distinct type tags: Time != Duration even for equal nanosecond magnitudes
        assert_ne!(
            hash_single_col(
                Arc::new(Time64NanosecondArray::from(vec![Some(1000)])) as ArrayRef,
                "t"
            ),
            hash_single_col(
                Arc::new(DurationNanosecondArray::from(vec![Some(1000)])) as ArrayRef,
                "t"
            )
        );

        // Interval: DayTime(1, 500) == MonthDayNano(0, 1, 500_000_000); YearMonth(2) == MonthDayNano(2, 0, 0)
        let i_ym = Arc::new(IntervalYearMonthArray::from(vec![Some(2), None])) as ArrayRef;
        let i_mdn_ym = Arc::new(IntervalMonthDayNanoArray::from(vec![
            Some(IntervalMonthDayNano::new(2, 0, 0)),
            None,
        ])) as ArrayRef;
        assert_eq!(hash_single_col(i_ym, "i"), hash_single_col(i_mdn_ym, "i"));

        let i_dt = Arc::new(IntervalDayTimeArray::from(vec![
            Some(IntervalDayTime::new(1, 500)),
            None,
        ])) as ArrayRef;
        let i_mdn_dt = Arc::new(IntervalMonthDayNanoArray::from(vec![
            Some(IntervalMonthDayNano::new(0, 1, 500_000_000)),
            None,
        ])) as ArrayRef;
        assert_eq!(hash_single_col(i_dt, "i"), hash_single_col(i_mdn_dt, "i"));
    }

    #[test]
    fn dict_memo_hit_preserves_hashes_and_float_canon_count() {
        let shared_vals = Arc::new(Float64Array::from(vec![-0.0, 0.0, f64::NAN])) as ArrayRef;
        let b1 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "d",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Float64)),
                true,
            )])),
            vec![Arc::new(DictionaryArray::new(
                Int32Array::from(vec![Some(0), Some(1), None]),
                shared_vals.clone(),
            ))],
        )
        .unwrap();
        let b2 = RecordBatch::try_new(
            b1.schema(),
            vec![Arc::new(DictionaryArray::new(
                Int32Array::from(vec![Some(2), Some(0), Some(1)]),
                shared_vals,
            ))],
        )
        .unwrap();

        let mut hasher = ColumnarHasher::new();
        let h1 = hasher.hash_columns(&b1, &[0], &["d"]).unwrap().to_vec();
        assert_eq!(hasher.canonicalized_float_count(), 1);
        assert_eq!(hasher.dict_memo.len(), 1);

        // Second batch hits dict_memo and must still report +2 canonicalized floats (total 3)
        // and produce identical hashes for shared dictionary entries.
        let h2 = hasher.hash_columns(&b2, &[0], &["d"]).unwrap().to_vec();
        assert_eq!(hasher.canonicalized_float_count(), 3);
        assert_eq!(hasher.dict_memo.len(), 1);
        assert_eq!(h2[1], h1[0]);
        assert_eq!(h2[2], h1[1]);
    }

    #[test]
    fn dict_memo_rejects_dropped_pointer_reuse_and_prunes_dead_entries() {
        let mut hasher = ColumnarHasher::new();

        {
            let vals_a = Arc::new(StringArray::from(vec!["alpha", "beta", "gamma"])) as ArrayRef;
            let dict_a = DictionaryArray::<Int32Type>::new(
                Int32Array::from(vec![Some(0), Some(1), Some(2)]),
                vals_a,
            );
            let batch_a = RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "s",
                    DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                    true,
                )])),
                vec![Arc::new(dict_a)],
            )
            .unwrap();
            let _ = hasher.hash_columns(&batch_a, &[0], &["s"]).unwrap();
            assert_eq!(hasher.dict_memo.len(), 1);
        }

        // First dictionary is now dropped; create a new one of the same length with different values.
        let vals_b = Arc::new(StringArray::from(vec!["delta", "epsilon", "zeta"])) as ArrayRef;
        let dict_b = DictionaryArray::<Int32Type>::new(
            Int32Array::from(vec![Some(0), Some(1), Some(2)]),
            vals_b,
        );
        let batch_b = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "s",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            )])),
            vec![Arc::new(dict_b)],
        )
        .unwrap();
        let h_dict = hasher
            .hash_columns(&batch_b, &[0], &["s"])
            .unwrap()
            .to_vec();
        // Dead entry from batch_a was pruned on insert, leaving only batch_b's live entry.
        assert_eq!(hasher.dict_memo.len(), 1);

        let plain_b = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)])),
            vec![Arc::new(StringArray::from(vec![
                "delta", "epsilon", "zeta",
            ]))],
        )
        .unwrap();
        let mut plain_hasher = ColumnarHasher::new();
        let h_plain = plain_hasher
            .hash_columns(&plain_b, &[0], &["s"])
            .unwrap()
            .to_vec();
        assert_eq!(h_dict, h_plain);
    }

    #[test]
    fn decimal128_fast_path_matches_decimal256() {
        assert_eq!(
            canonical_decimal128_parts(i128::MIN, 0),
            canonical_decimal_parts(i256::from_i128(i128::MIN), 0)
        );
        assert_eq!(
            canonical_decimal128_parts(i128::MAX, -3),
            canonical_decimal_parts(i256::from_i128(i128::MAX), -3)
        );

        let vals = vec![
            Some(0_i128),
            Some(123_456_789_000_000_000_000_i128),
            Some(-987_654_321_i128),
            Some(1_000_000_000_000_000_000_000_000_i128),
            Some(-99_999_999_999_999_999_999_999_999_999_999_999_999_i128),
            Some(99_999_999_999_999_999_999_999_999_999_999_999_999_i128),
            None,
        ];
        let vals_256: Vec<Option<i256>> = vals.iter().map(|v| v.map(i256::from_i128)).collect();
        for scale in [-2_i8, 0, 4, 10] {
            let d128 = Arc::new(
                Decimal128Array::from(vals.clone())
                    .with_precision_and_scale(38, scale)
                    .unwrap(),
            ) as ArrayRef;
            let d256 = Arc::new(
                Decimal256Array::from(vals_256.clone())
                    .with_precision_and_scale(38, scale)
                    .unwrap(),
            ) as ArrayRef;
            assert_eq!(hash_single_col(d128, "amt"), hash_single_col(d256, "amt"));
        }
    }

    #[test]
    fn dict_memo_eviction_at_cap_and_string_parity() {
        let mut hasher = ColumnarHasher::new();
        let mut live_batches = Vec::new();

        for idx in 0..=(DICT_MEMO_CAP + 3) {
            let v0 = format!("k_{idx}_a");
            let v1 = format!("k_{idx}_b");
            let dict_vals = Arc::new(StringArray::from(vec![v0.as_str(), v1.as_str()])) as ArrayRef;
            let dict = DictionaryArray::<Int32Type>::new(
                Int32Array::from(vec![Some(0), Some(1), Some(0), None]),
                dict_vals,
            );
            let batch = RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "s",
                    DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                    true,
                )])),
                vec![Arc::new(dict)],
            )
            .unwrap();
            let h_dict = hasher.hash_columns(&batch, &[0], &["s"]).unwrap().to_vec();
            assert!(hasher.dict_memo.len() <= DICT_MEMO_CAP);

            let flat = RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)])),
                vec![Arc::new(StringArray::from(vec![
                    Some(v0.as_str()),
                    Some(v1.as_str()),
                    Some(v0.as_str()),
                    None,
                ]))],
            )
            .unwrap();
            let mut flat_hasher = ColumnarHasher::new();
            let h_flat = flat_hasher
                .hash_columns(&flat, &[0], &["s"])
                .unwrap()
                .to_vec();
            assert_eq!(h_dict, h_flat);

            live_batches.push(batch);
        }
    }

    #[test]
    fn compiled_hash_plan_and_column_major_accumulator_match_columnar_hasher() {
        use crate::schema::{SchemaAlignOptions, SchemaMode, align_schemas};

        let left_schema = Arc::new(Schema::new(vec![
            Field::new("z_key", DataType::Int64, false),
            Field::new("a_key", DataType::Utf8, false),
            Field::new("val_b", DataType::Float64, true),
            Field::new("val_a", DataType::Int32, true),
        ]));
        let right_schema = Arc::new(Schema::new(vec![
            Field::new("a_key", DataType::Utf8, false),
            Field::new("z_key", DataType::Int64, false),
            Field::new("val_b", DataType::Float64, true),
            Field::new("val_c", DataType::Utf8, true),
        ]));
        let mut right_defaults = std::collections::BTreeMap::new();
        right_defaults.insert("val_a".to_owned(), DefaultScalar::Int(42));
        let align = align_schemas(
            &left_schema,
            &right_schema,
            &["z_key".to_owned(), "a_key".to_owned()],
            &SchemaAlignOptions {
                mode: SchemaMode::Evolve,
                ..Default::default()
            },
            &std::collections::BTreeMap::new(),
            &right_defaults,
        )
        .expect("align");

        // Test lengths covering 4-way unroll multiples and remainders (5 rows)
        let batch_left = RecordBatch::try_new(
            Arc::clone(&left_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(StringArray::from(vec!["a", "b", "c", "d", "e"])),
                Arc::new(Float64Array::from(vec![
                    Some(-0.0),
                    Some(1.5),
                    Some(f64::NAN),
                    None,
                    Some(2.5),
                ])),
                Arc::new(Int32Array::from(vec![
                    Some(10),
                    Some(20),
                    None,
                    Some(40),
                    Some(50),
                ])),
            ],
        )
        .expect("batch_left");

        let mut legacy = ColumnarHasher::new();
        let key_specs = align.left_key_specs(&left_schema).expect("key_specs");
        let val_specs = align.left_value_specs(&left_schema).expect("val_specs");
        let expected_pks = legacy
            .hash_columns_with_defaults(&batch_left, &key_specs)
            .expect("pks")
            .to_vec();
        let expected_vals = legacy
            .hash_columns_with_defaults_u64(&batch_left, &val_specs)
            .expect("vals")
            .to_vec();
        let expected_canon = legacy.canonicalized_float_count();

        let plan = CompiledHashPlan::from_alignment(&align, true);
        let mut acc = ColumnMajorAccumulator::default();
        let mut records = Vec::new();
        acc.hash_batch_into_records(
            &plan,
            &batch_left,
            7,
            &RowOffsetOrigin::Contiguous(100),
            &mut records,
        )
        .expect("acc");
        assert_eq!(acc.take_canonicalized_float_count(), expected_canon);
        assert_eq!(acc.take_canonicalized_float_count(), 0);
        assert_eq!(records.len(), 5);
        for i in 0..5 {
            assert_eq!(records[i].pk_hash, expected_pks[i]);
            assert_eq!(records[i].val_hash, expected_vals[i]);
            assert_eq!(
                records[i].loc,
                RowLoc {
                    file_idx: 7,
                    row_offset: 100 + i as u32
                }
            );
        }

        // Snapshot plan with unsorted columns matches ColumnarHasher::hash_columns
        let snap_plan = CompiledHashPlan::for_snapshot(
            &["z_key".to_owned(), "a_key".to_owned()],
            &["val_b".to_owned(), "val_a".to_owned()],
        );
        let mut snap_acc = ColumnMajorAccumulator::default();
        let mut snap_records = Vec::new();
        snap_acc
            .hash_batch_into_records(
                &snap_plan,
                &batch_left,
                0,
                &RowOffsetOrigin::Contiguous(0),
                &mut snap_records,
            )
            .expect("snap_acc");
        let mut legacy_snap = ColumnarHasher::new();
        let legacy_snap_pks = legacy_snap
            .hash_columns(&batch_left, &[0, 1], &["z_key", "a_key"])
            .expect("legacy snap pk")
            .to_vec();
        let legacy_snap_vals = legacy_snap
            .hash_columns_u64(&batch_left, &[2, 3], &["val_b", "val_a"])
            .expect("legacy snap val")
            .to_vec();
        for i in 0..5 {
            assert_eq!(snap_records[i].pk_hash, legacy_snap_pks[i]);
            assert_eq!(snap_records[i].val_hash, legacy_snap_vals[i]);
        }

        // 0-row batch is skipped even if a key column is missing from its schema (P2-17)
        let empty_schema = Arc::new(Schema::new(vec![Field::new(
            "other",
            DataType::Int64,
            false,
        )]));
        let empty_batch = RecordBatch::try_new(
            empty_schema,
            vec![Arc::new(Int64Array::from(Vec::<i64>::new()))],
        )
        .expect("empty");
        let mut empty_records = Vec::new();
        acc.hash_batch_into_records(
            &plan,
            &empty_batch,
            0,
            &RowOffsetOrigin::Contiguous(0),
            &mut empty_records,
        )
        .expect("0-row skip");
        assert!(empty_records.is_empty());

        // Missing key column on non-empty batch returns SchemaIncompatible
        let non_empty_bad = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "other",
                DataType::Int64,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![1]))],
        )
        .expect("bad");
        assert!(matches!(
            acc.hash_batch_into_records(
                &plan,
                &non_empty_bad,
                0,
                &RowOffsetOrigin::Contiguous(0),
                &mut empty_records,
            ),
            Err(LakeDiffError::SchemaIncompatible(_))
        ));

        // Missing non-key value column falls back to DefaultScalar::Null
        let partial_left = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("z_key", DataType::Int64, false),
                Field::new("a_key", DataType::Utf8, false),
                Field::new("val_b", DataType::Float64, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(StringArray::from(vec!["a"])),
                Arc::new(Float64Array::from(vec![Some(1.0)])),
            ],
        )
        .expect("partial");
        let mut partial_records = Vec::new();
        acc.hash_batch_into_records(
            &plan,
            &partial_left,
            0,
            &RowOffsetOrigin::Contiguous(0),
            &mut partial_records,
        )
        .expect("missing value col falls back to null");
        assert_eq!(partial_records.len(), 1);
    }

    #[test]
    fn fold_single_element_array_scales_float_canon_count_and_matches_default() {
        let mut acc_single = vec![ROW_INIT_SEED; 7];
        let mut acc_default = vec![ROW_INIT_SEED; 7];
        let mut canon_single = 0u64;
        let mut canon_default = 0u64;
        let seed = 0x1234_5678_9abc_def0_u128;

        let arr = Float64Array::from(vec![-0.0_f64]);
        ColumnMajorAccumulator::fold_single_element_array_into(
            &mut acc_single,
            &arr,
            seed,
            &mut canon_single,
        )
        .expect("fold single");
        ColumnMajorAccumulator::fold_default_into(
            &mut acc_default,
            &DefaultScalar::Float64(-0.0),
            seed,
            &mut canon_default,
        );
        assert_eq!(acc_single, acc_default);
        assert_eq!(canon_single, 7);
        assert_eq!(canon_default, 7);

        let wrong_len = Float64Array::from(vec![1.0_f64, 2.0_f64]);
        assert!(matches!(
            ColumnMajorAccumulator::fold_single_element_array_into(
                &mut acc_single,
                &wrong_len,
                seed,
                &mut canon_single,
            ),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    fn build_variant_metadata(keys: &[&str]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.push(0x01);
        buf.push(keys.len() as u8);
        let mut off = 0u8;
        buf.push(off);
        for k in keys {
            off += k.len() as u8;
            buf.push(off);
        }
        for k in keys {
            buf.extend_from_slice(k.as_bytes());
        }
        buf
    }

    fn variant_short_str(s: &str) -> Vec<u8> {
        let mut buf = vec![1 | ((s.len() as u8) << 2)];
        buf.extend_from_slice(s.as_bytes());
        buf
    }

    fn variant_long_str(s: &str) -> Vec<u8> {
        let mut buf = vec![16 << 2];
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
        buf
    }

    fn variant_object(entries: &[(u8, &[u8])]) -> Vec<u8> {
        let mut buf = vec![2, entries.len() as u8];
        for &(id, _) in entries {
            buf.push(id);
        }
        let mut off = 0u8;
        buf.push(off);
        for &(_, val) in entries {
            off += val.len() as u8;
            buf.push(off);
        }
        for &(_, val) in entries {
            buf.extend_from_slice(val);
        }
        buf
    }

    #[test]
    fn variant_t5_2_all_eight_rules() {
        let meta = build_variant_metadata(&["a", "b", "c"]);

        let meta_arr: ArrayRef = Arc::new(BinaryArray::from(vec![
            Some(meta.as_slice()),
            Some(meta.as_slice()),
            None,
        ]));
        let val_arr: ArrayRef = Arc::new(BinaryArray::from(vec![
            Some([0x00u8].as_slice()),
            None,
            Some([0x00u8].as_slice()),
        ]));
        let st = StructArray::from(vec![
            (
                Arc::new(Field::new("metadata", DataType::Binary, true)),
                meta_arr,
            ),
            (
                Arc::new(Field::new("value", DataType::Binary, true)),
                val_arr,
            ),
        ]);
        let mut out = [0u128; 3];
        let mut stats = VariantHashStats::default();
        hash_variant_array_into(&st, &mut out, 0x99, &mut stats).unwrap();
        assert_ne!(out[0], out[1]);
        assert_eq!(out[1], out[2]);

        let v1 = variant_object(&[
            (1, &variant_short_str("hello")),
            (0, &[3 << 2, 42]),
            (2, &[14 << 2, 0, 0, 0, 0x80]),
        ]);
        let mut int64_bytes = vec![6 << 2];
        int64_bytes.extend_from_slice(&42i64.to_le_bytes());
        let mut f64_pos_zero = vec![7 << 2];
        f64_pos_zero.extend_from_slice(&0.0_f64.to_le_bytes());
        let v2 = variant_object(&[
            (2, &f64_pos_zero),
            (0, &int64_bytes),
            (1, &variant_long_str("hello")),
        ]);
        let meta_ab: ArrayRef = Arc::new(BinaryArray::from_iter_values([
            meta.as_slice(),
            meta.as_slice(),
        ]));
        let val_ab: ArrayRef = Arc::new(BinaryArray::from_iter_values([
            v1.as_slice(),
            v2.as_slice(),
        ]));
        let st_ab = StructArray::from(vec![
            (
                Arc::new(Field::new("metadata", DataType::Binary, false)),
                meta_ab,
            ),
            (
                Arc::new(Field::new("value", DataType::Binary, true)),
                val_ab,
            ),
        ]);
        let mut out_ab = [0u128; 2];
        let mut stats_ab = VariantHashStats::default();
        hash_variant_array_into(&st_ab, &mut out_ab, 0, &mut stats_ab).unwrap();
        assert_eq!(out_ab[0], out_ab[1]);
        assert_eq!(stats_ab.canonicalized_float_count, 1);

        let meta_dup: ArrayRef = Arc::new(BinaryArray::from_iter_values([meta.as_slice()]));
        let val_dup: ArrayRef = Arc::new(BinaryArray::from_iter_values([variant_object(&[(
            0,
            &[3 << 2, 1],
        )])
        .as_slice()]));
        let typed_a: ArrayRef = Arc::new(Int32Array::from(vec![Some(1)]));
        let typed_st: ArrayRef = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("a", DataType::Int32, true)),
            typed_a,
        )]));
        let st_dup = StructArray::from(vec![
            (
                Arc::new(Field::new("metadata", DataType::Binary, false)),
                meta_dup,
            ),
            (
                Arc::new(Field::new("value", DataType::Binary, true)),
                val_dup,
            ),
            (
                Arc::new(Field::new(
                    "typed_value",
                    typed_st.data_type().clone(),
                    true,
                )),
                typed_st,
            ),
        ]);
        let mut out_dup = [0u128; 1];
        assert!(hash_variant_array_into(&st_dup, &mut out_dup, 0, &mut stats_ab).is_err());

        let bad_meta: ArrayRef = Arc::new(BinaryArray::from_iter_values([[0xFFu8].as_slice()]));
        let bad_val: ArrayRef = Arc::new(BinaryArray::from_iter_values([[0x00u8].as_slice()]));
        let st_bad = StructArray::from(vec![
            (
                Arc::new(Field::new("metadata", DataType::Binary, false)),
                bad_meta,
            ),
            (
                Arc::new(Field::new("value", DataType::Binary, true)),
                bad_val,
            ),
        ]);
        let mut bad_stats = VariantHashStats::default();
        assert!(hash_variant_array_into(&st_bad, &mut out_dup, 0, &mut bad_stats).is_err());
        assert_eq!(bad_stats.malformed_variant_count, 1);
    }

    #[test]
    fn variant_int_vs_decimal_and_shredded_scalar_hash_equivalence() {
        let meta = vec![0x01, 0x00, 0x00]; // empty metadata dict
        let mut dec4_100_s2 = vec![8 << 2, 2u8];
        dec4_100_s2.extend_from_slice(&100i32.to_le_bytes());
        let mut dec16_10000_s4 = vec![10 << 2, 4u8];
        dec16_10000_s4.extend_from_slice(&10_000i128.to_le_bytes());
        let mut dec4_0_s2 = vec![8 << 2, 2u8];
        dec4_0_s2.extend_from_slice(&0i32.to_le_bytes());
        let mut int64_1 = vec![6 << 2];
        int64_1.extend_from_slice(&1i64.to_le_bytes());

        let unshredded_vals: Vec<Vec<u8>> = vec![
            vec![3 << 2, 1],                             // Int8(1)
            int64_1,                                     // Int64(1)
            dec4_100_s2,                                 // Decimal4(1.00)
            dec16_10000_s4,                              // Decimal16(1.0000)
            vec![3 << 2, 0],                             // Int8(0)
            dec4_0_s2,                                   // Decimal4(0.00)
            variant_short_str("alpha"),                  // String("alpha")
            vec![15 << 2, 2, 0, 0, 0, 0xAA, 0xBB],       // Binary([0xAA, 0xBB])
            vec![11 << 2, 10, 0, 0, 0],                  // Date(10)
            vec![12 << 2, 0xE8, 0x03, 0, 0, 0, 0, 0, 0], // Timestamp(1000us)
        ];

        let meta_arr: ArrayRef = Arc::new(BinaryArray::from_iter_values(std::iter::repeat_n(
            meta.as_slice(),
            unshredded_vals.len(),
        )));
        let val_arr: ArrayRef = Arc::new(BinaryArray::from_iter_values(
            unshredded_vals.iter().map(Vec::as_slice),
        ));
        let st_unshredded = StructArray::from(vec![
            (
                Arc::new(Field::new("metadata", DataType::Binary, false)),
                Arc::clone(&meta_arr),
            ),
            (
                Arc::new(Field::new("value", DataType::Binary, true)),
                val_arr,
            ),
        ]);
        let mut out_unshredded = vec![0u128; unshredded_vals.len()];
        let mut stats = VariantHashStats::default();
        hash_variant_array_into(&st_unshredded, &mut out_unshredded, 0, &mut stats).unwrap();

        // Int8(1) == Int64(1) == Decimal4(1.00) == Decimal16(1.0000)
        assert_eq!(out_unshredded[0], out_unshredded[1]);
        assert_eq!(out_unshredded[0], out_unshredded[2]);
        assert_eq!(out_unshredded[0], out_unshredded[3]);
        // Int8(0) == Decimal4(0.00)
        assert_eq!(out_unshredded[4], out_unshredded[5]);

        // Compare shredded scalar `typed_value` arrays against unshredded binary hashes.
        let cases: Vec<(usize, ArrayRef)> = vec![
            (0, Arc::new(Int32Array::from(vec![Some(1)]))),
            (
                2,
                Arc::new(
                    Decimal128Array::from(vec![Some(100)])
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ),
            ),
            (6, Arc::new(StringArray::from(vec![Some("alpha")]))),
            (
                7,
                Arc::new(BinaryArray::from(vec![Some([0xAAu8, 0xBB].as_slice())])),
            ),
            (8, Arc::new(Date32Array::from(vec![Some(10)]))),
            (
                9,
                Arc::new(TimestampMicrosecondArray::from(vec![Some(1000)]).with_timezone("UTC")),
            ),
        ];
        for (idx, typed_arr) in cases {
            let st_shred = StructArray::from(vec![
                (
                    Arc::new(Field::new("metadata", DataType::Binary, false)),
                    Arc::new(BinaryArray::from_iter_values([meta.as_slice()])) as ArrayRef,
                ),
                (
                    Arc::new(Field::new(
                        "typed_value",
                        typed_arr.data_type().clone(),
                        true,
                    )),
                    typed_arr,
                ),
            ]);
            let mut out_shred = [0u128; 1];
            hash_variant_array_into(&st_shred, &mut out_shred, 0, &mut stats).unwrap();
            assert_eq!(
                out_shred[0], out_unshredded[idx],
                "shredded scalar mismatch at case idx={idx}"
            );
        }
    }
}
