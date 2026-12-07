use std::borrow::Cow;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::types::{
    ArrowDictionaryKeyType, Date32Type, Date64Type, Float32Type, Float64Type, Int8Type, Int16Type,
    Int32Type, Int64Type, RunEndIndexType, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, Decimal32Array, Decimal64Array,
    Decimal128Array, Decimal256Array, DictionaryArray, FixedSizeBinaryArray, FixedSizeListArray,
    Float16Array, Float32Array, Float64Array, GenericListArray, GenericListViewArray,
    LargeBinaryArray, LargeStringArray, MapArray, OffsetSizeTrait, RecordBatch, RunArray,
    StringArray, StringViewArray, StructArray,
};
use arrow_buffer::ArrowNativeType;
use arrow_schema::{DataType, Schema, TimeUnit};
use lakediff_core::canonical::{canonical_f32_bits_counted, canonical_f64_bits_counted};
use lakediff_core::contract::{
    ColumnContract, Contract, DEFAULT_DUPLICATE_KEY_SAMPLE_LIMIT, NumericBound,
};
use lakediff_core::drift::{
    CategoricalColumnProfiler, ColumnProfile, DriftStatus, NumericColumnProfiler, TableProfile,
    compute_ndv_drift, compute_numeric_drift,
};
use lakediff_core::hasher::{ColumnarHasher, contains_float};
use lakediff_core::spill::{BUCKET_BUFFER_BYTES, NUM_BUCKETS, U128SpillWriter};
use lakediff_core::temporal::AsOf;
use lakediff_core::vector_drift::{
    STITCHING_MAX_TAB_COLS, StitchingProfile, StitchingProfiler, StitchingReport, StitchingStatus,
    VectorColumnProfile, VectorColumnProfiler, VectorEncoding, VectorRowError, VectorSpec,
    compute_stitching_drift, compute_sw2, decode_vector_row,
};
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_source::{LakeSource, ScanOptions, StatsStatus, TableSnapshotMeta};
use regex::Regex;

use crate::report::{
    CheckReport, ColumnDriftReport, DuplicateKeySample, DuplicateKeyStats, ExitOutcome, Finding,
    OrderedJsonMap, RuleResult, Severity, StitchingDriftReport, VectorDriftReport,
};
use crate::tier1_rules::{
    BatchCtx, ComparisonState, ConditionalState, ForbidRegexState, FreshState, SortedByState,
};

/// Input baseline for Tier 1 drift and schema/row-count comparison.
pub enum BaselineInput {
    ProfileFile(PathBuf),
    Source(Box<dyn LakeSource>),
    RowCount { row_count: u64, uri: String },
}

impl fmt::Debug for BaselineInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ProfileFile(p) => f.debug_tuple("ProfileFile").field(p).finish(),
            Self::Source(s) => f.debug_tuple("Source").field(&s.uri_display()).finish(),
            Self::RowCount { row_count, uri } => f
                .debug_struct("RowCount")
                .field("row_count", row_count)
                .field("uri", uri)
                .finish(),
        }
    }
}

/// Options controlling Tier 1 `check` execution.
#[derive(Debug)]
pub struct CheckOptions {
    pub contract_path: Option<PathBuf>,
    pub contract_object: Option<String>,
    pub baseline: Option<BaselineInput>,
    pub save_profile: Option<PathBuf>,
    pub budget: Arc<MemoryBudget>,
    pub vector_columns: Vec<VectorSpec>,
    /// Deterministic evaluation instant for relative freshness rules (`--as-of`).
    pub as_of: Option<AsOf>,
    /// Duplicate-key counts already computed by a keyed diff over the same dataset and key.
    pub precomputed_duplicates: Option<PrecomputedDuplicates>,
}

/// Exact duplicate-key accounting reused from a suite keyed diff over the same `right` dataset.
///
/// Only constructed when the diff scanned every right row (no content/page pruning) with
/// `--on-dup warn|match` on exactly `key_columns` (order-insensitive), so counts are complete.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecomputedDuplicates {
    pub key_columns: Vec<String>,
    pub total_rows: u64,
    pub duplicate_pk_rows: u64,
    pub participating_rows: u64,
    pub distinct_duplicate_keys: u64,
    pub samples: Vec<DuplicateKeySample>,
}

fn create_spill_writer(budget: &Arc<MemoryBudget>) -> Result<U128SpillWriter> {
    let spill_mem = NUM_BUCKETS * BUCKET_BUFFER_BYTES;
    if budget.state_limit() >= spill_mem {
        match U128SpillWriter::new_temp(Some(Arc::clone(budget))) {
            Ok(w) => return Ok(w),
            Err(LakeDiffError::BudgetExceeded(_)) => {}
            Err(e) => return Err(e),
        }
    }
    U128SpillWriter::new_temp(None)
}

enum UniqueState {
    InMemory {
        keys: Vec<u128>,
        reserved_bytes: usize,
        max_keys: usize,
    },
    Spilled {
        writer: U128SpillWriter,
    },
}

struct UniqueTracker {
    budget: Arc<MemoryBudget>,
    state: UniqueState,
    spill_triggered: bool,
}

impl UniqueTracker {
    fn new(budget: Arc<MemoryBudget>, estimated_rows: Option<u64>) -> Self {
        let max_keys = budget.state_limit() / std::mem::size_of::<u128>();
        let mut keys = Vec::new();
        let mut reserved_bytes = 0usize;

        if let Some(est) = estimated_rows
            && est > 0
            && let Ok(est_usize) = usize::try_from(est)
            && est_usize <= max_keys
        {
            let bytes = est_usize.saturating_mul(std::mem::size_of::<u128>());
            if budget.try_reserve_state(bytes) {
                if keys.try_reserve_exact(est_usize).is_ok() {
                    reserved_bytes = bytes;
                } else {
                    budget.release_state(bytes);
                }
            }
        }

        Self {
            budget,
            state: UniqueState::InMemory {
                keys,
                reserved_bytes,
                max_keys,
            },
            spill_triggered: false,
        }
    }

    fn push_hashes(&mut self, hashes: &[u128]) -> Result<()> {
        if hashes.is_empty() {
            return Ok(());
        }

        let need_spill = match &mut self.state {
            UniqueState::Spilled { writer } => {
                let mut batcher = writer.local_batcher();
                for &key in hashes {
                    batcher.push(key)?;
                }
                batcher.flush()?;
                return Ok(());
            }
            UniqueState::InMemory {
                keys,
                reserved_bytes,
                max_keys,
            } => {
                let needed = keys.len().saturating_add(hashes.len());
                if needed <= keys.capacity() {
                    keys.extend_from_slice(hashes);
                    false
                } else if needed <= *max_keys {
                    let target_cap = keys
                        .capacity()
                        .max(64)
                        .saturating_mul(2)
                        .min(*max_keys)
                        .max(needed);
                    let target_bytes = target_cap.saturating_mul(std::mem::size_of::<u128>());
                    let delta = target_bytes.saturating_sub(*reserved_bytes);
                    if self.budget.try_reserve_state(delta) {
                        if keys.try_reserve_exact(target_cap - keys.len()).is_ok() {
                            *reserved_bytes = (*reserved_bytes).saturating_add(delta);
                            keys.extend_from_slice(hashes);
                            false
                        } else {
                            self.budget.release_state(delta);
                            true
                        }
                    } else {
                        true
                    }
                } else {
                    true
                }
            }
        };

        if need_spill {
            let writer = create_spill_writer(&self.budget)?;
            let old_state = std::mem::replace(&mut self.state, UniqueState::Spilled { writer });
            if let UniqueState::InMemory {
                keys,
                reserved_bytes,
                ..
            } = old_state
            {
                if let UniqueState::Spilled { writer } = &self.state {
                    let mut batcher = writer.local_batcher();
                    for &existing in &keys {
                        batcher.push(existing)?;
                    }
                    for &incoming in hashes {
                        batcher.push(incoming)?;
                    }
                    batcher.flush()?;
                }
                drop(keys);
                self.budget.release_state(reserved_bytes);
            }
            self.spill_triggered = true;
        }

        Ok(())
    }

    /// Exact duplicate accounting over every hash seen, plus a bounded top-`top_n` list of the
    /// most-colliding hashes ordered by (count desc, hash asc).
    fn finish(self, top_n: usize) -> Result<DupSummary> {
        let mut acc = DupAcc::new(top_n);
        match self.state {
            UniqueState::InMemory {
                mut keys,
                reserved_bytes,
                ..
            } => {
                keys.sort_unstable();
                acc.scan_sorted(&keys);
                drop(keys);
                self.budget.release_state(reserved_bytes);
                Ok(acc.into_summary(self.spill_triggered))
            }
            UniqueState::Spilled { writer } => {
                let reader = writer.finish()?;
                for bucket in 0..NUM_BUCKETS {
                    let keys = reader.read_bucket_sorted(bucket)?;
                    acc.scan_sorted(&keys);
                }
                Ok(acc.into_summary(true))
            }
        }
    }
}

/// Exact duplicate-key accounting produced by [`UniqueTracker::finish`].
struct DupSummary {
    /// Excess rows: `Σ (count - 1)` over keys with `count >= 2`.
    excess: u64,
    /// `Σ count` over keys with `count >= 2`.
    participating: u64,
    /// Number of keys with `count >= 2`.
    distinct: u64,
    /// Top colliding hashes, (count desc, hash asc), at most `top_n`.
    top: Vec<(u128, u64)>,
    spilled: bool,
}

/// Bounded top-N of `(hash, count)` ordered by (count desc, hash asc).
struct TopN {
    limit: usize,
    heap: BinaryHeap<Reverse<(u64, Reverse<u128>)>>,
}

impl TopN {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            heap: BinaryHeap::new(),
        }
    }

    fn offer(&mut self, hash: u128, count: u64) {
        if self.limit == 0 {
            return;
        }
        self.heap.push(Reverse((count, Reverse(hash))));
        if self.heap.len() > self.limit {
            self.heap.pop();
        }
    }

    fn into_sorted(self) -> Vec<(u128, u64)> {
        let mut v: Vec<(u64, Reverse<u128>)> = self.heap.into_iter().map(|r| r.0).collect();
        v.sort_unstable_by(|a, b| b.cmp(a));
        v.into_iter()
            .map(|(count, Reverse(hash))| (hash, count))
            .collect()
    }
}

struct DupAcc {
    excess: u64,
    participating: u64,
    distinct: u64,
    top: TopN,
}

impl DupAcc {
    fn new(top_n: usize) -> Self {
        Self {
            excess: 0,
            participating: 0,
            distinct: 0,
            top: TopN::new(top_n),
        }
    }

    /// Fold a sorted run of hashes (each hash lives entirely inside one call).
    fn scan_sorted(&mut self, keys: &[u128]) {
        let mut i = 0usize;
        while i < keys.len() {
            let mut j = i + 1;
            while j < keys.len() && keys[j] == keys[i] {
                j += 1;
            }
            let count = (j - i) as u64;
            if count >= 2 {
                self.excess += count - 1;
                self.participating += count;
                self.distinct += 1;
                self.top.offer(keys[i], count);
            }
            i = j;
        }
    }

    fn into_summary(self, spilled: bool) -> DupSummary {
        DupSummary {
            excess: self.excess,
            participating: self.participating,
            distinct: self.distinct,
            top: self.top.into_sorted(),
            spilled,
        }
    }
}

struct ColumnRuleState {
    name: String,
    contract: ColumnContract,
    allowed_set: Option<HashSet<String>>,
    forbid_set: Option<HashSet<String>>,
    regex: Option<Regex>,
    total_rows: u64,
    null_count: u64,
    null_failures: u64,
    min_failures: u64,
    max_failures: u64,
    exclusive_min_failures: u64,
    exclusive_max_failures: u64,
    allowed_failures: u64,
    blank_failures: u64,
    forbid_failures: u64,
    regex_failures: u64,
    non_numeric_error: bool,
    seen_in_scan: bool,
}

struct NullRequiresRuleState {
    col_name: String,
    companion_name: String,
    failed_count: u64,
}

impl ColumnRuleState {
    fn new(name: String, contract: ColumnContract) -> Result<Self> {
        let regex = contract.compiled_regex()?;
        let allowed_set = contract
            .allowed_values
            .as_ref()
            .map(|vals| vals.iter().cloned().collect());
        let forbid_set = contract
            .forbid_values
            .as_ref()
            .map(|vals| vals.iter().cloned().collect());
        Ok(Self {
            name,
            contract,
            allowed_set,
            forbid_set,
            regex,
            total_rows: 0,
            null_count: 0,
            null_failures: 0,
            min_failures: 0,
            max_failures: 0,
            exclusive_min_failures: 0,
            exclusive_max_failures: 0,
            allowed_failures: 0,
            blank_failures: 0,
            forbid_failures: 0,
            regex_failures: 0,
            non_numeric_error: false,
            seen_in_scan: false,
        })
    }

    fn process_array(&mut self, array: &dyn Array) {
        self.seen_in_scan = true;
        self.total_rows += array.len() as u64;
        self.null_count += array.null_count() as u64;
        if self.contract.not_null {
            self.null_failures += array.null_count() as u64;
        }

        if self.contract.min.is_some()
            || self.contract.max.is_some()
            || self.contract.exclusive_min.is_some()
            || self.contract.exclusive_max.is_some()
        {
            let bounds = NumericBounds {
                min: self.contract.min,
                max: self.contract.max,
                exclusive_min: self.contract.exclusive_min,
                exclusive_max: self.contract.exclusive_max,
            };
            let mut fails = [0u64; 4];
            let is_num = check_numeric_bounds(array, &bounds, &mut fails);
            if is_num {
                self.min_failures += fails[0];
                self.max_failures += fails[1];
                self.exclusive_min_failures += fails[2];
                self.exclusive_max_failures += fails[3];
            } else {
                self.non_numeric_error = true;
            }
        }

        if self.allowed_set.is_some()
            || self.regex.is_some()
            || self.forbid_set.is_some()
            || self.contract.forbid_blank
        {
            let allowed = self.allowed_set.as_ref();
            let forbid = self.forbid_set.as_ref();
            let regex = self.regex.as_ref();
            let check_blank = self.contract.forbid_blank;
            let mut allowed_fail = 0u64;
            let mut blank_fail = 0u64;
            let mut forbid_fail = 0u64;
            let mut regex_fail = 0u64;
            visit_str_values(array, CellText::Exact, |opt_s| {
                if let Some(s) = opt_s {
                    if let Some(set) = allowed
                        && !set.contains(s.as_ref())
                    {
                        allowed_fail += 1;
                    }
                    if check_blank && s.trim().is_empty() {
                        blank_fail += 1;
                    }
                    if let Some(set) = forbid
                        && set.contains(s.as_ref())
                    {
                        forbid_fail += 1;
                    }
                    if let Some(re) = regex
                        && !re.is_match(s.as_ref())
                    {
                        regex_fail += 1;
                    }
                }
            });
            self.allowed_failures += allowed_fail;
            self.blank_failures += blank_fail;
            self.forbid_failures += forbid_fail;
            self.regex_failures += regex_fail;
        }
    }
}

/// Where a duplicate target's exact counts come from.
enum DupSource {
    /// Hash every row in the main pass (in memory, spilling when over budget).
    Tracker(UniqueTracker),
    /// Tier-0 footprint proof that every row carries one constant, non-null key.
    Precheck(u64),
    /// Counts reused from a suite keyed diff over the same dataset and key.
    Reused(PrecomputedDuplicates),
}

struct UniqueTarget {
    rule_id: String,
    column_label: String,
    columns: Vec<String>,
    source: DupSource,
    /// `Some(max_duplicate_key_pct)` when governed by the duplicate-key ratchet; `None` keeps the
    /// legacy all-or-nothing semantics.
    ratchet: Option<f64>,
}

enum ColumnProfiler {
    Numeric(NumericColumnProfiler),
    Categorical(CategoricalColumnProfiler),
}

impl ColumnProfiler {
    fn for_data_type(dt: &DataType) -> Self {
        if is_numeric_type(dt) {
            Self::Numeric(NumericColumnProfiler::new())
        } else {
            Self::Categorical(CategoricalColumnProfiler::new())
        }
    }

    fn update_array(&mut self, array: &dyn Array) {
        match self {
            Self::Numeric(prof) => {
                visit_f64_values(array, |opt_v| match opt_v {
                    Some(v) => prof.update(v),
                    None => prof.inc_null(),
                });
            }
            Self::Categorical(prof) => match array.data_type() {
                DataType::Binary => {
                    if let Some(arr) = array.as_any().downcast_ref::<BinaryArray>() {
                        for i in 0..arr.len() {
                            if arr.is_null(i) {
                                prof.inc_null();
                            } else {
                                prof.update_bytes(arr.value(i));
                            }
                        }
                    }
                }
                DataType::LargeBinary => {
                    if let Some(arr) = array.as_any().downcast_ref::<LargeBinaryArray>() {
                        for i in 0..arr.len() {
                            if arr.is_null(i) {
                                prof.inc_null();
                            } else {
                                prof.update_bytes(arr.value(i));
                            }
                        }
                    }
                }
                DataType::BinaryView => {
                    if let Some(arr) = array.as_any().downcast_ref::<BinaryViewArray>() {
                        for i in 0..arr.len() {
                            if arr.is_null(i) {
                                prof.inc_null();
                            } else {
                                prof.update_bytes(arr.value(i));
                            }
                        }
                    }
                }
                DataType::FixedSizeBinary(_) => {
                    if let Some(arr) = array.as_any().downcast_ref::<FixedSizeBinaryArray>() {
                        for i in 0..arr.len() {
                            if arr.is_null(i) {
                                prof.inc_null();
                            } else {
                                prof.update_bytes(arr.value(i));
                            }
                        }
                    }
                }
                _ => {
                    visit_str_values(array, CellText::Compact, |opt_s| match opt_s {
                        Some(s) => prof.update_str(s.as_ref()),
                        None => prof.inc_null(),
                    });
                }
            },
        }
    }

    fn to_profile(&self) -> ColumnProfile {
        match self {
            Self::Numeric(p) => ColumnProfile::Numeric(p.to_profile()),
            Self::Categorical(p) => ColumnProfile::Categorical(p.to_profile()),
        }
    }
}

fn is_numeric_type(dt: &DataType) -> bool {
    match dt {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64
        | DataType::Decimal32(_, _)
        | DataType::Decimal64(_, _)
        | DataType::Decimal128(_, _)
        | DataType::Decimal256(_, _) => true,
        DataType::Dictionary(_, v) => is_numeric_type(v.as_ref()),
        DataType::RunEndEncoded(_, f) => is_numeric_type(f.data_type()),
        _ => false,
    }
}

fn all_files_have_footer_stats(meta: &TableSnapshotMeta) -> bool {
    meta.files.iter().all(|f| {
        if f.num_rows == 0 {
            return true;
        }
        !f.row_groups.is_empty()
            && f.row_groups.iter().map(|rg| rg.num_rows).sum::<u64>() == f.num_rows
            && f.row_groups
                .iter()
                .all(|rg| rg.num_rows == 0 || rg.columns.iter().all(|c| c.null_count.is_some()))
    })
}

/// Tier 0 pre-check for single-column `unique`:
/// Returns `Some(failed_count)` if `total_rows > 1` and all row groups report
/// `StatsStatus::Exact`, `null_count == Some(0)` with exact identical `min_display == max_display`.
fn tier0_unique_precheck(meta: &TableSnapshotMeta, col_name: &str) -> Option<u64> {
    if meta.total_rows <= 1 {
        return None;
    }
    let mut constant_val: Option<String> = None;
    let mut saw_rg = false;
    let mut covered_rows: u64 = 0;

    for file in &meta.files {
        if file.num_rows > 0
            && (file.row_groups.is_empty()
                || file.row_groups.iter().map(|rg| rg.num_rows).sum::<u64>() != file.num_rows)
        {
            return None;
        }
        for rg in &file.row_groups {
            if rg.num_rows == 0 {
                continue;
            }
            let col = rg.columns.iter().find(|c| c.name == col_name)?;
            if col.status != StatsStatus::Exact
                || col.null_count != Some(0)
                || !col.min_is_exact
                || !col.max_is_exact
            {
                return None;
            }
            let (Some(min_d), Some(max_d)) = (&col.min_display, &col.max_display) else {
                return None;
            };
            if min_d != max_d {
                return None;
            }
            match &constant_val {
                None => constant_val = Some(min_d.clone()),
                Some(prev) if prev != min_d => return None,
                Some(_) => {}
            }
            covered_rows = covered_rows.saturating_add(rg.num_rows);
            saw_rg = true;
        }
    }

    if saw_rg && constant_val.is_some() && covered_rows == meta.total_rows {
        Some(meta.total_rows.saturating_sub(1))
    } else {
        None
    }
}

fn seed_profilers_from_meta(
    meta: &TableSnapshotMeta,
    profilers: &mut BTreeMap<String, ColumnProfiler>,
) {
    if let Some(schema) = &meta.arrow_schema {
        for field in schema.fields() {
            profilers
                .entry(field.name().clone())
                .or_insert_with(|| ColumnProfiler::for_data_type(field.data_type()));
        }
    }
}

fn is_stitching_tabular_type(dt: &DataType) -> bool {
    match dt {
        DataType::Boolean | DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
        DataType::Dictionary(_, val_dt) => matches!(
            val_dt.as_ref(),
            DataType::Boolean | DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ),
        _ => false,
    }
}

struct VectorAndStitchingOutput {
    vector_profiles: BTreeMap<String, VectorColumnProfile>,
    stitching_profiles: BTreeMap<String, StitchingProfile>,
    dim_mismatch_rows: BTreeMap<String, u64>,
}

struct VectorAndStitchingState {
    vector_specs: BTreeMap<String, VectorEncoding>,
    vector_profilers: BTreeMap<String, Option<VectorColumnProfiler>>,
    expected_dims: BTreeMap<String, usize>,
    dim_mismatch_rows: BTreeMap<String, u64>,
    null_before_dim: BTreeMap<String, u64>,
    stitch_tab_cols: Vec<String>,
    stitch_tab_set: HashSet<String>,
    stitching_profilers: BTreeMap<(String, String), StitchingProfiler>,
    shared_tab_buckets: BTreeMap<(String, String), BTreeMap<String, usize>>,
}

impl VectorAndStitchingState {
    fn new(
        meta_schema: Option<&Schema>,
        explicit_vector_cols: &[VectorSpec],
        baseline: Option<&TableProfile>,
    ) -> Result<Self> {
        let mut vector_specs: BTreeMap<String, VectorEncoding> = BTreeMap::new();
        for spec in explicit_vector_cols {
            vector_specs.insert(spec.column.clone(), spec.encoding);
        }

        let mut vector_profilers: BTreeMap<String, Option<VectorColumnProfiler>> = BTreeMap::new();
        let mut expected_dims: BTreeMap<String, usize> = BTreeMap::new();
        let mut stitch_tab_cols: Vec<String> = Vec::new();
        let mut stitch_tab_set: HashSet<String> = HashSet::new();
        let mut shared_tab_buckets: BTreeMap<(String, String), BTreeMap<String, usize>> =
            BTreeMap::new();

        if let Some(base) = baseline {
            for (col, base_prof) in &base.vector_profiles {
                vector_specs
                    .entry(col.clone())
                    .or_insert(VectorEncoding::Auto);
                expected_dims.insert(col.clone(), base_prof.dim);
                let prof =
                    VectorColumnProfiler::with_edges(base_prof.dim, base_prof.sw2.edges.clone())?;
                vector_profilers.insert(col.clone(), Some(prof));
            }
            for sp in base.stitching_profiles.values() {
                shared_tab_buckets.insert(
                    (sp.vector_column.clone(), sp.tabular_column.clone()),
                    sp.tab_buckets.clone(),
                );
                if stitch_tab_set.insert(sp.tabular_column.clone()) {
                    stitch_tab_cols.push(sp.tabular_column.clone());
                }
            }
        }

        let mut state = Self {
            vector_specs,
            vector_profilers,
            expected_dims,
            dim_mismatch_rows: BTreeMap::new(),
            null_before_dim: BTreeMap::new(),
            stitch_tab_cols,
            stitch_tab_set,
            stitching_profilers: BTreeMap::new(),
            shared_tab_buckets,
        };
        if let Some(schema) = meta_schema {
            state.discover_from_schema(schema);
        }
        Ok(state)
    }

    fn discover_from_schema(&mut self, schema: &Schema) {
        for field in schema.fields() {
            if crate::tier0_meta::is_auto_vector_list_type(field.data_type()) {
                self.vector_specs
                    .entry(field.name().clone())
                    .or_insert(VectorEncoding::Auto);
            }
        }
        for field in schema.fields() {
            if self.stitch_tab_cols.len() >= STITCHING_MAX_TAB_COLS {
                break;
            }
            if !self.vector_specs.contains_key(field.name())
                && is_stitching_tabular_type(field.data_type())
                && self.stitch_tab_set.insert(field.name().clone())
            {
                self.stitch_tab_cols.push(field.name().clone());
            }
        }
    }

    fn observe_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        let schema = batch.schema();
        self.discover_from_schema(schema.as_ref());
        if self.vector_specs.is_empty() {
            return Ok(());
        }

        let mut tab_values: Vec<(String, Vec<Option<String>>)> =
            Vec::with_capacity(self.stitch_tab_cols.len());
        for tab_col in &self.stitch_tab_cols {
            if let Ok(idx) = schema.index_of(tab_col) {
                let mut vals = Vec::with_capacity(batch.num_rows());
                visit_str_values(batch.column(idx).as_ref(), CellText::Compact, |opt_s| {
                    vals.push(opt_s.map(|s| s.into_owned()));
                });
                tab_values.push((tab_col.clone(), vals));
            }
        }

        let vec_entries: Vec<(String, VectorEncoding)> = self
            .vector_specs
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();

        for (vec_col, encoding) in vec_entries {
            let Ok(col_idx) = schema.index_of(&vec_col) else {
                continue;
            };
            let col_arr = batch.column(col_idx);
            for row_idx in 0..batch.num_rows() {
                let mut exp_dim = self.expected_dims.get(&vec_col).copied();
                match decode_vector_row(col_arr.as_ref(), row_idx, encoding, &mut exp_dim) {
                    Ok(None) => {
                        if let Some(Some(prof)) = self.vector_profilers.get_mut(&vec_col) {
                            prof.inc_null();
                        } else {
                            *self.null_before_dim.entry(vec_col.clone()).or_insert(0) += 1;
                        }
                    }
                    Ok(Some(vec)) => {
                        if let Some(d) = exp_dim {
                            self.expected_dims.insert(vec_col.clone(), d);
                        }
                        let prof_slot =
                            self.vector_profilers.entry(vec_col.clone()).or_insert(None);
                        let prof = if let Some(p) = prof_slot.as_mut() {
                            p
                        } else {
                            let mut p = VectorColumnProfiler::new(vec.len());
                            let pending_nulls = self.null_before_dim.remove(&vec_col).unwrap_or(0);
                            for _ in 0..pending_nulls {
                                p.inc_null();
                            }
                            *prof_slot = Some(p);
                            prof_slot.as_mut().ok_or_else(|| {
                                LakeDiffError::External(
                                    "vector profiler missing after initialization".to_owned(),
                                )
                            })?
                        };
                        if prof.update(&vec).is_err() {
                            *self.dim_mismatch_rows.entry(vec_col.clone()).or_insert(0) += 1;
                            continue;
                        }
                        for (tab_col, vals) in &tab_values {
                            let key = (vec_col.clone(), tab_col.clone());
                            let stitch = self
                                .stitching_profilers
                                .entry(key.clone())
                                .or_insert_with(|| {
                                    let p = StitchingProfiler::new(&vec_col, tab_col);
                                    if let Some(buckets) = self.shared_tab_buckets.get(&key) {
                                        p.with_shared_buckets(buckets)
                                    } else {
                                        p
                                    }
                                });
                            let tab_val = vals.get(row_idx).and_then(|v| v.as_deref());
                            stitch.update(&vec, tab_val);
                        }
                    }
                    Err(VectorRowError::DimMismatch) => {
                        *self.dim_mismatch_rows.entry(vec_col.clone()).or_insert(0) += 1;
                    }
                    Err(
                        err @ (VectorRowError::EncodingRequired
                        | VectorRowError::UnsupportedArrayType(_)),
                    ) => {
                        return Err(LakeDiffError::InvalidContract(format!(
                            "vector column `{vec_col}`: {err}"
                        )));
                    }
                    Err(VectorRowError::OutOfBounds { .. }) => {}
                }
            }
        }

        Ok(())
    }

    fn finish(self) -> Result<VectorAndStitchingOutput> {
        let mut vector_profiles = BTreeMap::new();
        for (col, opt_prof) in self.vector_profilers {
            if let Some(mut prof) = opt_prof {
                vector_profiles.insert(col, prof.to_profile()?);
            }
        }
        let mut stitching_profiles = BTreeMap::new();
        for ((vec_col, tab_col), stitch) in self.stitching_profilers {
            stitching_profiles.insert(format!("{vec_col}::{tab_col}"), stitch.to_profile());
        }
        Ok(VectorAndStitchingOutput {
            vector_profiles,
            stitching_profiles,
            dim_mismatch_rows: self.dim_mismatch_rows,
        })
    }
}

/// Profile an entire `LakeSource` in a single pass.
async fn profile_source(
    source: &dyn LakeSource,
    budget: Arc<MemoryBudget>,
    vector_columns: &[VectorSpec],
) -> Result<TableProfile> {
    let meta = source.snapshot_meta().await?;
    let mut profilers: BTreeMap<String, ColumnProfiler> = BTreeMap::new();
    seed_profilers_from_meta(&meta, &mut profilers);
    let mut vec_state =
        VectorAndStitchingState::new(meta.arrow_schema.as_deref(), vector_columns, None)?;

    let mut rx = source.open_scan(ScanOptions::with_budget(budget))?;
    let mut row_count: u64 = 0;

    while let Some(batch_res) = rx.recv().await {
        let batch = batch_res?;
        row_count += batch.num_rows() as u64;
        let schema = batch.schema();
        for (idx, field) in schema.fields().iter().enumerate() {
            let prof = profilers
                .entry(field.name().clone())
                .or_insert_with(|| ColumnProfiler::for_data_type(field.data_type()));
            prof.update_array(batch.column(idx).as_ref());
        }
        vec_state.observe_batch(&batch)?;
    }

    let columns = profilers
        .into_iter()
        .map(|(name, prof)| (name, prof.to_profile()))
        .collect();
    let vec_out = vec_state.finish()?;

    Ok(TableProfile {
        row_count,
        columns,
        vector_profiles: vec_out.vector_profiles,
        stitching_profiles: vec_out.stitching_profiles,
    })
}

/// Tier 1 single-pass contract validation, exact spill-backed uniqueness, and distribution drift check.
pub async fn check(source: &dyn LakeSource, opts: &CheckOptions) -> Result<CheckReport> {
    if let Some(save_path) = &opts.save_profile {
        lakediff_core::output::ensure_output_outside_inputs(
            save_path,
            &source.local_input_paths(),
        )?;
    }
    let (contract, odcs_diagnostics) = match &opts.contract_path {
        Some(path) => {
            let (c, diags) =
                Contract::from_file_with_object(path, opts.contract_object.as_deref())?;
            (Some(c), diags)
        }
        None => (None, Vec::new()),
    };

    if let Some(c) = &contract
        && c.needs_as_of()
        && opts.as_of.is_none()
    {
        return Err(LakeDiffError::InvalidContract(
            "contract uses relative freshness rules (`max_age_days` / `forbid_future`) which require \
             `--as-of <RFC3339 instant>`; lakediff never falls back to wall-clock time"
                .to_owned(),
        ));
    }

    let (baseline_profile, baseline_row_count, baseline_uri) = match &opts.baseline {
        Some(BaselineInput::ProfileFile(path)) => {
            let content = std::fs::read_to_string(path)?;
            let profile: TableProfile = serde_json::from_str(&content).map_err(|err| {
                LakeDiffError::External(format!(
                    "failed to parse baseline profile `{}`: {err}",
                    path.display()
                ))
            })?;
            (Some(profile), None, Some(path.display().to_string()))
        }
        Some(BaselineInput::Source(base_src)) => {
            let profile = profile_source(
                base_src.as_ref(),
                Arc::clone(&opts.budget),
                &opts.vector_columns,
            )
            .await?;
            (Some(profile), None, Some(base_src.uri_display().to_owned()))
        }
        Some(BaselineInput::RowCount { row_count, uri }) => {
            (None, Some(*row_count), Some(uri.clone()))
        }
        None => (None, None, None),
    };

    let meta = source.snapshot_meta().await?;
    let need_profile = opts.save_profile.is_some() || baseline_profile.is_some();

    let existing_cols: HashSet<&str> = meta
        .schema_fields
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();

    // Determine projected columns (and whether scan can be skipped entirely).
    let mut skip_scan = false;
    let projected_columns: Option<Vec<String>> = if need_profile {
        None
    } else if let Some(c) = &contract {
        if c.table.max_null_rate.is_some() {
            None
        } else {
            let mut seen = HashSet::new();
            let mut cols = Vec::new();
            for (col_name, col_contract) in &c.columns {
                if existing_cols.contains(col_name.as_str()) && seen.insert(col_name.clone()) {
                    cols.push(col_name.clone());
                }
                if let Some(companion) = &col_contract.null_requires_non_null
                    && existing_cols.contains(companion.as_str())
                    && seen.insert(companion.clone())
                {
                    cols.push(companion.clone());
                }
            }
            let key_groups = c
                .table
                .composite_unique
                .iter()
                .map(Vec::as_slice)
                .chain([c.table.primary_key.as_slice(), c.table.sorted_by.as_slice()]);
            for group in key_groups {
                for col_name in group {
                    if existing_cols.contains(col_name.as_str()) && seen.insert(col_name.clone()) {
                        cols.push(col_name.clone());
                    }
                }
            }
            let rule_cols = c
                .conditional_rules
                .iter()
                .flat_map(|r| [r.when_column.as_str(), r.target_column.as_str()])
                .chain(
                    c.column_comparisons
                        .iter()
                        .flat_map(|cmp| [cmp.left.as_str(), cmp.right.as_str()]),
                );
            for col_name in rule_cols {
                if existing_cols.contains(col_name) && seen.insert(col_name.to_owned()) {
                    cols.push(col_name.to_owned());
                }
            }
            if cols.is_empty() {
                // Project first column if available so row counts/batches stream cleanly.
                meta.schema_fields
                    .first()
                    .map(|(name, _)| vec![name.clone()])
            } else {
                Some(cols)
            }
        }
    } else if let Some(schema) = &meta.arrow_schema {
        let float_cols: Vec<String> = schema
            .fields()
            .iter()
            .filter(|f| contains_float(f.data_type()))
            .map(|f| f.name().clone())
            .collect();
        if float_cols.is_empty() {
            if all_files_have_footer_stats(&meta) {
                skip_scan = true;
                None
            } else {
                meta.schema_fields
                    .first()
                    .map(|(name, _)| vec![name.clone()])
            }
        } else {
            Some(float_cols)
        }
    } else {
        None
    };

    // Prepare column rule states & unique trackers.
    let mut col_rules: Vec<ColumnRuleState> = Vec::new();
    let mut null_requires_rules: Vec<NullRequiresRuleState> = Vec::new();
    let mut unique_targets: Vec<UniqueTarget> = Vec::new();
    let mut missing_contract_cols: Vec<String> = Vec::new();
    let mut forbid_rules: Vec<ForbidRegexState> = Vec::new();
    let mut fresh_rules: Vec<FreshState> = Vec::new();
    let mut conditional_rules: Vec<ConditionalState> = Vec::new();
    let mut comparison_rules: Vec<ComparisonState> = Vec::new();
    let mut sorted_rule: Option<SortedByState> = None;
    let schema_types: HashMap<String, DataType> = meta
        .arrow_schema
        .as_ref()
        .map(|schema| {
            schema
                .fields()
                .iter()
                .map(|f| (f.name().clone(), f.data_type().clone()))
                .collect()
        })
        .unwrap_or_default();
    let col_present = |name: &str| existing_cols.is_empty() || existing_cols.contains(name);
    let mut sample_limit = DEFAULT_DUPLICATE_KEY_SAMPLE_LIMIT;
    let mut redacted_cols: BTreeSet<String> = BTreeSet::new();

    if let Some(c) = &contract {
        sample_limit = c
            .table
            .duplicate_key_sample_limit
            .unwrap_or(DEFAULT_DUPLICATE_KEY_SAMPLE_LIMIT);
        redacted_cols = c.redacted_columns().into_iter().collect();

        for (col_name, col_contract) in &c.columns {
            if !col_present(col_name) {
                push_missing(&mut missing_contract_cols, col_name);
                continue;
            }
            if let Some(ref companion) = col_contract.null_requires_non_null {
                if !col_present(companion) {
                    push_missing(&mut missing_contract_cols, companion);
                } else {
                    null_requires_rules.push(NullRequiresRuleState {
                        col_name: col_name.clone(),
                        companion_name: companion.clone(),
                        failed_count: 0,
                    });
                }
            }
            if col_contract.unique {
                let columns = vec![col_name.clone()];
                let source = if let Some(pre) = opts
                    .precomputed_duplicates
                    .as_ref()
                    .filter(|p| precomputed_matches(p, &columns, meta.total_rows))
                {
                    DupSource::Reused(pre.clone())
                } else if let Some(pre) = tier0_unique_precheck(&meta, col_name) {
                    DupSource::Precheck(pre)
                } else {
                    DupSource::Tracker(UniqueTracker::new(
                        Arc::clone(&opts.budget),
                        Some(meta.total_rows),
                    ))
                };
                unique_targets.push(UniqueTarget {
                    rule_id: "contract.unique".to_owned(),
                    column_label: col_name.clone(),
                    columns,
                    source,
                    ratchet: None,
                });
            }
            if let Some(st) = ForbidRegexState::new(col_name, col_contract)? {
                forbid_rules.push(st);
            }
            if let Some(st) = FreshState::new(
                col_name,
                col_contract,
                opts.as_of.as_ref(),
                schema_types.get(col_name),
            )? {
                fresh_rules.push(st);
            }
            col_rules.push(ColumnRuleState::new(
                col_name.clone(),
                col_contract.clone(),
            )?);
        }

        let mut dup_groups: Vec<(&'static str, &Vec<String>, Option<f64>)> = Vec::new();
        if !c.table.primary_key.is_empty() {
            dup_groups.push((
                "contract.primary_key",
                &c.table.primary_key,
                Some(c.table.max_duplicate_key_pct.unwrap_or(0.0)),
            ));
        }
        let composite_ratchet = if c.table.primary_key.is_empty() {
            c.table.max_duplicate_key_pct
        } else {
            None
        };
        for group in &c.table.composite_unique {
            dup_groups.push(("contract.composite_unique", group, composite_ratchet));
        }
        for (rule_id, group, ratchet) in dup_groups {
            if !group.iter().all(|g| col_present(g)) {
                push_missing(&mut missing_contract_cols, &group.join(","));
                continue;
            }
            let source = if let Some(pre) = opts
                .precomputed_duplicates
                .as_ref()
                .filter(|p| precomputed_matches(p, group, meta.total_rows))
            {
                DupSource::Reused(pre.clone())
            } else {
                DupSource::Tracker(UniqueTracker::new(
                    Arc::clone(&opts.budget),
                    Some(meta.total_rows),
                ))
            };
            unique_targets.push(UniqueTarget {
                rule_id: rule_id.to_owned(),
                column_label: group.join(","),
                columns: group.clone(),
                source,
                ratchet,
            });
        }

        for rule in &c.conditional_rules {
            let mut ok = true;
            for name in [&rule.when_column, &rule.target_column] {
                if !col_present(name) {
                    push_missing(&mut missing_contract_cols, name);
                    ok = false;
                }
            }
            if ok {
                let target_redacted = c
                    .columns
                    .get(&rule.target_column)
                    .is_some_and(|cc| cc.redact_samples);
                conditional_rules.push(ConditionalState::new(rule, target_redacted)?);
            }
        }

        for cmp in &c.column_comparisons {
            let mut ok = true;
            for name in [&cmp.left, &cmp.right] {
                if !col_present(name) {
                    push_missing(&mut missing_contract_cols, name);
                    ok = false;
                }
            }
            if ok {
                comparison_rules.push(ComparisonState::new(
                    cmp,
                    schema_types.get(&cmp.left),
                    schema_types.get(&cmp.right),
                ));
            }
        }

        if !c.table.sorted_by.is_empty() {
            if c.table.sorted_by.iter().all(|n| col_present(n)) {
                sorted_rule = Some(SortedByState::new(
                    &c.table.sorted_by,
                    c.table.nulls_order,
                    (opts.budget.state_limit() / 4).max(1024 * 1024),
                ));
            } else {
                for name in c.table.sorted_by.iter().filter(|n| !col_present(n)) {
                    push_missing(&mut missing_contract_cols, name);
                }
            }
        }
    }

    // Single-pass streaming scan (skipped when no contract, no profile, no float cols, and footer stats exist).
    let mut scanned_rows: u64 = 0;
    let mut total_scanned_cells: u64 = 0;
    let mut total_scanned_nulls: u64 = 0;
    let mut canonicalized_float_count: u64 = 0;
    let mut hasher = ColumnarHasher::new();
    let mut profilers: BTreeMap<String, ColumnProfiler> = BTreeMap::new();
    let mut vec_state = if need_profile {
        seed_profilers_from_meta(&meta, &mut profilers);
        Some(VectorAndStitchingState::new(
            meta.arrow_schema.as_deref(),
            &opts.vector_columns,
            baseline_profile.as_ref(),
        )?)
    } else {
        None
    };

    if !skip_scan {
        // Columns present in the merged dataset schema but absent from an individual file are
        // evaluated as all-null (schema-evolution semantics) instead of silently skipping rules.
        let fill_fields = missing_fill_fields(&meta, projected_columns.as_deref());
        let mut scan_opts = ScanOptions::with_budget(Arc::clone(&opts.budget));
        scan_opts.projected_columns = projected_columns;

        let mut rx = source.open_indexed_scan(scan_opts)?;
        while let Some(batch_res) = rx.recv().await {
            let indexed = batch_res?;
            let file_idx = indexed.file_idx;
            let row_offsets = indexed.row_offsets;
            let raw_batch = indexed.batch;
            let num_rows = raw_batch.num_rows() as u64;
            scanned_rows += num_rows;

            {
                let raw_schema = raw_batch.schema();
                let mut seen_names: HashSet<&str> =
                    HashSet::with_capacity(raw_schema.fields().len());
                for (idx, field) in raw_schema.fields().iter().enumerate() {
                    let is_first_for_name = seen_names.insert(field.name().as_str());
                    let col = raw_batch.column(idx);
                    total_scanned_cells += num_rows;
                    total_scanned_nulls += col.null_count() as u64;

                    if is_first_for_name {
                        canonicalized_float_count = canonicalized_float_count
                            .saturating_add(count_canonicalized_floats(col.as_ref()));
                    }

                    if need_profile {
                        let prof = profilers
                            .entry(field.name().clone())
                            .or_insert_with(|| ColumnProfiler::for_data_type(field.data_type()));
                        prof.update_array(col.as_ref());
                    }
                }
            }

            if let Some(vs) = vec_state.as_mut() {
                vs.observe_batch(&raw_batch)?;
            }

            let batch = null_fill_missing(raw_batch, &fill_fields)?;
            let schema = batch.schema();
            let mut name_to_idx: HashMap<&str, usize> =
                HashMap::with_capacity(schema.fields().len());
            for (idx, field) in schema.fields().iter().enumerate() {
                name_to_idx.entry(field.name().as_str()).or_insert(idx);
            }

            for rule_state in &mut col_rules {
                if let Some(&col_idx) = name_to_idx.get(rule_state.name.as_str()) {
                    rule_state.process_array(batch.column(col_idx).as_ref());
                }
            }

            for nr_state in &mut null_requires_rules {
                if let (Some(&col_idx), Some(&comp_idx)) = (
                    name_to_idx.get(nr_state.col_name.as_str()),
                    name_to_idx.get(nr_state.companion_name.as_str()),
                ) {
                    let col_arr = batch.column(col_idx).as_ref();
                    if col_arr.null_count() > 0 {
                        let comp_arr = batch.column(comp_idx).as_ref();
                        for i in 0..batch.num_rows() {
                            if col_arr.is_null(i)
                                && (comp_arr.is_null(i) || is_blank_string_at(comp_arr, i))
                            {
                                nr_state.failed_count += 1;
                            }
                        }
                    }
                }
            }

            let ctx = BatchCtx {
                file_idx,
                origin: &row_offsets,
                batch: &batch,
                names: &name_to_idx,
            };
            for st in &mut forbid_rules {
                if let Some(array) = ctx.raw_col(st.column()) {
                    st.process(&ctx, array.as_ref())?;
                }
            }
            for st in &mut fresh_rules {
                if let Some(array) = ctx.raw_col(st.column()) {
                    st.process(&ctx, array)?;
                }
            }
            for st in &mut conditional_rules {
                st.process(&ctx)?;
            }
            for st in &mut comparison_rules {
                st.process(&ctx)?;
            }
            if let Some(st) = sorted_rule.as_mut() {
                st.process(&ctx)?;
            }

            for target in &mut unique_targets {
                let DupSource::Tracker(tracker) = &mut target.source else {
                    continue;
                };
                let mut indices = Vec::with_capacity(target.columns.len());
                let mut names = Vec::with_capacity(target.columns.len());
                let mut ok = true;
                for col_name in &target.columns {
                    if let Some(&idx) = name_to_idx.get(col_name.as_str()) {
                        indices.push(idx);
                        names.push(col_name.as_str());
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let hashes = hasher.hash_columns(&batch, &indices, &names)?;
                    tracker.push_hashes(hashes)?;
                }
            }
        }
    }

    let total_rows = if scanned_rows > 0 {
        scanned_rows
    } else {
        meta.total_rows
    };

    // Build current profile if needed.
    let (current_profile, dim_mismatch_rows) = if let Some(vs) = vec_state {
        let columns = profilers
            .into_iter()
            .map(|(name, prof)| (name, prof.to_profile()))
            .collect();
        let vec_out = vs.finish()?;
        (
            Some(TableProfile {
                row_count: total_rows,
                columns,
                vector_profiles: vec_out.vector_profiles,
                stitching_profiles: vec_out.stitching_profiles,
            }),
            vec_out.dim_mismatch_rows,
        )
    } else {
        (None, BTreeMap::new())
    };

    if let (Some(save_path), Some(profile)) = (&opts.save_profile, &current_profile) {
        let json = serde_json::to_string_pretty(profile).map_err(|err| {
            LakeDiffError::External(format!("failed to serialize table profile: {err}"))
        })?;
        let (staged, mut file) = lakediff_core::output::StagedFile::create(save_path)?;
        std::io::Write::write_all(&mut file, json.as_bytes())?;
        drop(file);
        staged.commit()?;
    }

    let mut rules: Vec<RuleResult> = Vec::new();
    let mut findings: Vec<Finding> = Vec::new();
    let mut unique_spill_triggered = false;

    for diag in odcs_diagnostics {
        findings.push(Finding {
            rule_id: "odcs_unsupported".to_owned(),
            severity: Severity::Warning,
            column: None,
            message: format!("{}: {}", diag.path, diag.message),
            location: None,
        });
    }

    for missing_col in missing_contract_cols {
        push_rule_and_finding(
            &mut rules,
            &mut findings,
            "contract.missing_column",
            Some(missing_col.clone()),
            false,
            1,
            format!("contract column `{missing_col}` not found in dataset"),
        );
    }

    // Evaluate table rules.
    if let Some(c) = &contract {
        if let Some(min_rows) = c.table.row_count_min {
            let passed = total_rows >= min_rows;
            let failed_count = if passed { 0 } else { min_rows - total_rows };
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.row_count_min",
                None,
                passed,
                failed_count,
                format!("row_count={total_rows}, required min={min_rows}"),
            );
        }

        if let Some(max_rows) = c.table.row_count_max {
            let passed = total_rows <= max_rows;
            let failed_count = if passed { 0 } else { total_rows - max_rows };
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.row_count_max",
                None,
                passed,
                failed_count,
                format!("row_count={total_rows}, required max={max_rows}"),
            );
        }

        if let Some(max_drop_pct) = c.table.max_row_count_drop_pct
            && let Some(base_rows) = baseline_profile
                .as_ref()
                .map(|p| p.row_count)
                .or(baseline_row_count)
        {
            let drop_pct = if base_rows > 0 && total_rows < base_rows {
                ((base_rows - total_rows) as f64 / base_rows as f64) * 100.0
            } else {
                0.0
            };
            let passed = drop_pct <= max_drop_pct;
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.max_row_count_drop_pct",
                None,
                passed,
                if passed { 0 } else { 1 },
                format!(
                    "row_count drop={drop_pct:.2}% (baseline={base_rows}, current={total_rows}, max={max_drop_pct:.2}%)"
                ),
            );
        }

        if let Some(max_null_rate) = c.table.max_null_rate {
            let rate = if total_scanned_cells == 0 {
                0.0
            } else {
                total_scanned_nulls as f64 / total_scanned_cells as f64
            };
            let passed = rate <= max_null_rate;
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.max_null_rate",
                None,
                passed,
                if passed { 0 } else { total_scanned_nulls },
                format!(
                    "table null_rate={rate:.6} ({total_scanned_nulls}/{total_scanned_cells} cells, max={max_null_rate:.6})"
                ),
            );
        }

        if let Some(mode) = &c.table.schema_mode
            && let (Some(base), Some(curr)) = (&baseline_profile, &current_profile)
        {
            let added: Vec<&String> = curr
                .columns
                .keys()
                .filter(|k| !base.columns.contains_key(*k))
                .collect();
            let removed: Vec<&String> = base
                .columns
                .keys()
                .filter(|k| !curr.columns.contains_key(*k))
                .collect();
            let kind_changed: Vec<&String> = base
                .columns
                .iter()
                .filter_map(|(k, b_col)| {
                    curr.columns.get(k).and_then(|c_col| {
                        let same_kind = matches!(
                            (b_col, c_col),
                            (ColumnProfile::Numeric(_), ColumnProfile::Numeric(_))
                                | (ColumnProfile::Categorical(_), ColumnProfile::Categorical(_))
                        );
                        if same_kind { None } else { Some(k) }
                    })
                })
                .collect();

            let passed = match mode.as_str() {
                "strict" => added.is_empty() && removed.is_empty() && kind_changed.is_empty(),
                "evolve" | "intersect" => kind_changed.is_empty(),
                _ => true,
            };
            let failed_count = if passed {
                0
            } else {
                (added.len() + removed.len() + kind_changed.len()) as u64
            };
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.schema_mode",
                None,
                passed,
                failed_count,
                format!(
                    "schema_mode={mode}: added={}, removed={}, kind_changed={}",
                    added.len(),
                    removed.len(),
                    kind_changed.len()
                ),
            );
        }
    }

    // Evaluate column rules.
    for state in col_rules {
        if state.contract.not_null {
            let passed = state.null_failures == 0;
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.not_null",
                Some(state.name.clone()),
                passed,
                state.null_failures,
                format!("null_count={} on `{}`", state.null_failures, state.name),
            );
        }
        if let Some(max_null_rate) = state.contract.max_null_rate {
            let rate = if state.total_rows == 0 {
                0.0
            } else {
                state.null_count as f64 / state.total_rows as f64
            };
            let passed = rate <= max_null_rate;
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.max_null_rate",
                Some(state.name.clone()),
                passed,
                if passed { 0 } else { state.null_count },
                format!(
                    "null_rate={rate:.6} ({}/{} rows, max={max_null_rate:.6}) on `{}`",
                    state.null_count, state.total_rows, state.name
                ),
            );
        }
        if state.non_numeric_error {
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.min_max_type",
                Some(state.name.clone()),
                false,
                1,
                format!("min/max configured on non-numeric column `{}`", state.name),
            );
        } else {
            if let Some(min_v) = state.contract.min {
                let passed = state.min_failures == 0;
                push_rule_and_finding(
                    &mut rules,
                    &mut findings,
                    "contract.min",
                    Some(state.name.clone()),
                    passed,
                    state.min_failures,
                    format!(
                        "{} values < {min_v} (or NaN) on `{}`",
                        state.min_failures, state.name
                    ),
                );
            }
            if let Some(max_v) = state.contract.max {
                let passed = state.max_failures == 0;
                push_rule_and_finding(
                    &mut rules,
                    &mut findings,
                    "contract.max",
                    Some(state.name.clone()),
                    passed,
                    state.max_failures,
                    format!(
                        "{} values > {max_v} (or NaN) on `{}`",
                        state.max_failures, state.name
                    ),
                );
            }
            if let Some(ex_min_v) = state.contract.exclusive_min {
                let passed = state.exclusive_min_failures == 0;
                push_rule_and_finding(
                    &mut rules,
                    &mut findings,
                    "contract.exclusive_min",
                    Some(state.name.clone()),
                    passed,
                    state.exclusive_min_failures,
                    format!(
                        "{} values <= {ex_min_v} (or NaN) on `{}`",
                        state.exclusive_min_failures, state.name
                    ),
                );
            }
            if let Some(ex_max_v) = state.contract.exclusive_max {
                let passed = state.exclusive_max_failures == 0;
                push_rule_and_finding(
                    &mut rules,
                    &mut findings,
                    "contract.exclusive_max",
                    Some(state.name.clone()),
                    passed,
                    state.exclusive_max_failures,
                    format!(
                        "{} values >= {ex_max_v} (or NaN) on `{}`",
                        state.exclusive_max_failures, state.name
                    ),
                );
            }
        }
        if state.contract.allowed_values.is_some() {
            let passed = state.allowed_failures == 0;
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.allowed_values",
                Some(state.name.clone()),
                passed,
                state.allowed_failures,
                format!(
                    "{} values outside allowed_values on `{}`",
                    state.allowed_failures, state.name
                ),
            );
        }
        if state.contract.forbid_blank {
            let passed = state.blank_failures == 0;
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.forbid_blank",
                Some(state.name.clone()),
                passed,
                state.blank_failures,
                format!("{} blank values on `{}`", state.blank_failures, state.name),
            );
        }
        if state.contract.forbid_values.is_some() {
            let passed = state.forbid_failures == 0;
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.forbid_values",
                Some(state.name.clone()),
                passed,
                state.forbid_failures,
                format!(
                    "{} forbidden values on `{}`",
                    state.forbid_failures, state.name
                ),
            );
        }
        if state.contract.regex.is_some() {
            let passed = state.regex_failures == 0;
            push_rule_and_finding(
                &mut rules,
                &mut findings,
                "contract.regex",
                Some(state.name.clone()),
                passed,
                state.regex_failures,
                format!(
                    "{} values failed regex on `{}`",
                    state.regex_failures, state.name
                ),
            );
        }
    }

    for nr_state in null_requires_rules {
        let passed = nr_state.failed_count == 0;
        push_rule_and_finding(
            &mut rules,
            &mut findings,
            "contract.null_requires_non_null",
            Some(nr_state.col_name.clone()),
            passed,
            nr_state.failed_count,
            format!(
                "{} rows have null `{}` without non-null/non-blank `{}`",
                nr_state.failed_count, nr_state.col_name, nr_state.companion_name
            ),
        );
    }

    // Finalize duplicate-key targets. Counts are exact; key samples need one key-only rescan
    // (only when duplicates exist, samples are enabled and the key is not redacted).
    let mut sample_requests: Vec<SampleRequest> = Vec::new();
    for target in unique_targets {
        let UniqueTarget {
            rule_id,
            column_label,
            columns,
            source: dup_source,
            ratchet,
        } = target;
        let redacted = columns.iter().any(|c| redacted_cols.contains(c));
        let mut reused = false;
        let mut constant_count: Option<u64> = None;
        let mut reused_samples: Vec<DuplicateKeySample> = Vec::new();
        let summary = match dup_source {
            DupSource::Precheck(pre) => {
                constant_count = Some(pre.saturating_add(1));
                DupSummary {
                    excess: pre,
                    participating: pre.saturating_add(1),
                    distinct: 1,
                    top: Vec::new(),
                    spilled: false,
                }
            }
            DupSource::Tracker(tracker) => tracker.finish(sample_limit)?,
            DupSource::Reused(p) => {
                // Fail closed if the reused counts were not computed over exactly the rows this
                // check scanned (stale or mismatched precomputed input).
                if !skip_scan && p.total_rows != total_rows {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "precomputed duplicate counts cover {} rows but check scanned {total_rows}; refusing to reuse them",
                        p.total_rows
                    )));
                }
                reused = true;
                reused_samples = p.samples;
                DupSummary {
                    excess: p.duplicate_pk_rows,
                    participating: p.participating_rows,
                    distinct: p.distinct_duplicate_keys,
                    top: Vec::new(),
                    spilled: false,
                }
            }
        };
        if summary.spilled {
            unique_spill_triggered = true;
        }
        let observed_pct = if total_rows == 0 {
            0.0
        } else {
            summary.excess as f64 * 100.0 / total_rows as f64
        };
        let passed = match ratchet {
            Some(threshold) if threshold > 0.0 => observed_pct <= threshold,
            _ => summary.excess == 0,
        };
        let mut message = format!(
            "{} duplicate keys detected on `{column_label}` (spilled={}); participating_rows={}, distinct_duplicate_keys={}, observed_pct={observed_pct:.4}%",
            summary.excess, summary.spilled, summary.participating, summary.distinct
        );
        if let Some(threshold) = ratchet {
            message.push_str(&format!(", max_duplicate_key_pct={threshold}"));
        }
        if reused {
            message.push_str(", reused_from_diff=true");
        }

        let mut samples: Vec<DuplicateKeySample> = Vec::new();
        let mut needs_rescan = false;
        if sample_limit > 0 && summary.excess > 0 {
            if reused {
                samples = reused_samples
                    .into_iter()
                    .take(sample_limit)
                    .map(|s| {
                        if redacted {
                            DuplicateKeySample {
                                key: OrderedJsonMap::default(),
                                count: s.count,
                                pk_hash: s.pk_hash,
                            }
                        } else {
                            s
                        }
                    })
                    .collect();
            } else if redacted {
                samples = summary
                    .top
                    .iter()
                    .map(|&(hash, count)| DuplicateKeySample {
                        key: OrderedJsonMap::default(),
                        count,
                        pk_hash: Some(format!("0x{hash:032x}")),
                    })
                    .collect();
            } else {
                needs_rescan = true;
            }
        }

        let mut res = RuleResult::new(
            rule_id,
            Some(column_label),
            passed,
            if passed { 0 } else { summary.excess },
            message,
        );
        res.duplicate_stats = Some(DuplicateKeyStats {
            key_columns: columns.clone(),
            total_rows,
            duplicate_pk_rows: summary.excess,
            participating_rows: summary.participating,
            distinct_duplicate_keys: summary.distinct,
            observed_pct,
            max_duplicate_key_pct: ratchet,
            reused_from_diff: reused,
        });
        res.duplicate_key_samples = samples;
        res.redacted = redacted;
        if needs_rescan {
            sample_requests.push(SampleRequest::new(
                rules.len(),
                columns,
                summary.top,
                constant_count,
            ));
        }
        push_rule_result(&mut rules, &mut findings, res);
    }
    if !sample_requests.is_empty() {
        collect_duplicate_samples(source, &meta, &opts.budget, &mut sample_requests).await?;
        for req in sample_requests {
            let idx = req.rule_idx;
            rules[idx].duplicate_key_samples = req.into_samples();
        }
    }

    // v0.7 row rules (evaluated in the main pass; finalized in contract order).
    for st in forbid_rules {
        push_rule_result(&mut rules, &mut findings, st.finish(&meta.files));
    }
    for st in conditional_rules {
        for res in st.finish(&meta.files) {
            push_rule_result(&mut rules, &mut findings, res);
        }
    }
    for st in comparison_rules {
        push_rule_result(&mut rules, &mut findings, st.finish(&meta.files));
    }
    for st in fresh_rules {
        for res in st.finish(&meta.files) {
            push_rule_result(&mut rules, &mut findings, res);
        }
    }
    if let Some(st) = sorted_rule {
        push_rule_result(&mut rules, &mut findings, st.finish(&meta.files));
    }

    // Compute drift vs baseline.
    let mut drift: BTreeMap<String, ColumnDriftReport> = BTreeMap::new();
    let mut vector_drift: Vec<VectorDriftReport> = Vec::new();
    let mut stitching_drift: Vec<StitchingDriftReport> = Vec::new();
    if let (Some(base), Some(curr)) = (&baseline_profile, &current_profile) {
        for (col_name, base_col) in &base.columns {
            let col_contract = contract.as_ref().and_then(|c| c.columns.get(col_name));
            let curr_col = curr.columns.get(col_name);

            let report = evaluate_column_drift(col_name, base_col, curr_col, col_contract);
            match report.status {
                DriftStatus::Drifted => {
                    findings.push(Finding {
                        rule_id: "drift.threshold_exceeded".to_owned(),
                        severity: Severity::Error,
                        column: Some(col_name.clone()),
                        message: report
                            .reason
                            .clone()
                            .unwrap_or_else(|| format!("drift threshold exceeded on `{col_name}`")),
                        location: None,
                    });
                }
                DriftStatus::Unknown => {
                    findings.push(Finding {
                        rule_id: "drift.unknown".to_owned(),
                        severity: Severity::Warning,
                        column: Some(col_name.clone()),
                        message: report
                            .reason
                            .clone()
                            .unwrap_or_else(|| format!("drift status unknown on `{col_name}`")),
                        location: None,
                    });
                }
                DriftStatus::Ok => {}
            }
            drift.insert(col_name.clone(), report);
        }

        for (col_name, base_vec) in &base.vector_profiles {
            let mismatch = dim_mismatch_rows.get(col_name).copied().unwrap_or(0);
            let report = evaluate_vector_drift(
                col_name,
                base_vec,
                curr.vector_profiles.get(col_name),
                mismatch,
            );
            if report.status == DriftStatus::Unknown {
                findings.push(Finding {
                    rule_id: "vector_drift.unknown".to_owned(),
                    severity: Severity::Warning,
                    column: Some(col_name.clone()),
                    message: report
                        .reason
                        .clone()
                        .unwrap_or_else(|| format!("vector drift status unknown on `{col_name}`")),
                    location: None,
                });
            }
            vector_drift.push(report);
        }

        for base_stitch in base.stitching_profiles.values() {
            let curr_stitch = curr.stitching_profiles.values().find(|s| {
                s.vector_column == base_stitch.vector_column
                    && s.tabular_column == base_stitch.tabular_column
            });
            let report = evaluate_stitching_drift(base_stitch, curr_stitch);
            if report.status == StitchingStatus::Unknown {
                findings.push(Finding {
                    rule_id: "stitching_drift.unknown".to_owned(),
                    severity: Severity::Warning,
                    column: Some(format!(
                        "{}:{}",
                        base_stitch.vector_column, base_stitch.tabular_column
                    )),
                    message: report.reason.clone().unwrap_or_else(|| {
                        format!(
                            "stitching drift status unknown for ({}, {})",
                            base_stitch.vector_column, base_stitch.tabular_column
                        )
                    }),
                    location: None,
                });
            }
            stitching_drift.push(report);
        }
    }

    let any_rule_failed = rules.iter().any(|r| !r.passed);
    let any_drifted = drift.values().any(|d| d.status == DriftStatus::Drifted);
    let outcome = if any_rule_failed || any_drifted {
        ExitOutcome::Finding
    } else {
        ExitOutcome::Clean
    };

    Ok(CheckReport {
        uri: meta.uri,
        baseline_uri,
        contract_path: opts.contract_path.as_ref().map(|p| p.display().to_string()),
        total_rows,
        total_files: meta.total_files,
        unique_spill_triggered,
        canonicalized_float_count,
        memory_limit_resolved_bytes: opts.budget.total_bytes(),
        memory_limit_source: String::new(),
        rules,
        drift,
        vector_drift,
        stitching_drift,
        findings,
        outcome,
    })
}

fn count_canonicalized_floats(array: &dyn Array) -> u64 {
    if array.is_empty() || array.null_count() == array.len() || !contains_float(array.data_type()) {
        return 0;
    }
    match array.data_type() {
        DataType::Float16 => {
            let Some(arr) = array.as_any().downcast_ref::<Float16Array>() else {
                return 0;
            };
            let mut count = 0u64;
            for i in 0..arr.len() {
                if arr.is_valid(i) && canonical_f32_bits_counted(arr.value(i).to_f32()).1 {
                    count += 1;
                }
            }
            count
        }
        DataType::Float32 => {
            let Some(arr) = array.as_any().downcast_ref::<Float32Array>() else {
                return 0;
            };
            let mut count = 0u64;
            for i in 0..arr.len() {
                if arr.is_valid(i) && canonical_f32_bits_counted(arr.value(i)).1 {
                    count += 1;
                }
            }
            count
        }
        DataType::Float64 => {
            let Some(arr) = array.as_any().downcast_ref::<Float64Array>() else {
                return 0;
            };
            let mut count = 0u64;
            for i in 0..arr.len() {
                if arr.is_valid(i) && canonical_f64_bits_counted(arr.value(i)).1 {
                    count += 1;
                }
            }
            count
        }
        DataType::Struct(_) => {
            let Some(s) = array.as_any().downcast_ref::<StructArray>() else {
                return 0;
            };
            if s.null_count() == 0 {
                s.columns()
                    .iter()
                    .filter(|c| contains_float(c.data_type()))
                    .map(|c| count_canonicalized_floats(c.as_ref()))
                    .sum()
            } else {
                let mut counts = vec![0u64; array.len()];
                count_canonicalized_floats_per_row(array, &mut counts);
                counts.into_iter().sum()
            }
        }
        _ => {
            let mut counts = vec![0u64; array.len()];
            count_canonicalized_floats_per_row(array, &mut counts);
            counts.into_iter().sum()
        }
    }
}

fn count_canonicalized_floats_per_row(array: &dyn Array, out: &mut [u64]) {
    if array.is_empty() {
        return;
    }
    if array.null_count() == array.len() || !contains_float(array.data_type()) {
        out.fill(0);
        return;
    }
    match array.data_type() {
        DataType::Float16 => {
            let Some(arr) = array.as_any().downcast_ref::<Float16Array>() else {
                out.fill(0);
                return;
            };
            for (i, o) in out.iter_mut().enumerate() {
                *o = u64::from(
                    arr.is_valid(i) && canonical_f32_bits_counted(arr.value(i).to_f32()).1,
                );
            }
        }
        DataType::Float32 => {
            let Some(arr) = array.as_any().downcast_ref::<Float32Array>() else {
                out.fill(0);
                return;
            };
            for (i, o) in out.iter_mut().enumerate() {
                *o = u64::from(arr.is_valid(i) && canonical_f32_bits_counted(arr.value(i)).1);
            }
        }
        DataType::Float64 => {
            let Some(arr) = array.as_any().downcast_ref::<Float64Array>() else {
                out.fill(0);
                return;
            };
            for (i, o) in out.iter_mut().enumerate() {
                *o = u64::from(arr.is_valid(i) && canonical_f64_bits_counted(arr.value(i)).1);
            }
        }
        DataType::Dictionary(key_dt, _) => match key_dt.as_ref() {
            DataType::Int8 => count_dict_canon_floats::<Int8Type>(array, out),
            DataType::Int16 => count_dict_canon_floats::<Int16Type>(array, out),
            DataType::Int32 => count_dict_canon_floats::<Int32Type>(array, out),
            DataType::Int64 => count_dict_canon_floats::<Int64Type>(array, out),
            DataType::UInt8 => count_dict_canon_floats::<UInt8Type>(array, out),
            DataType::UInt16 => count_dict_canon_floats::<UInt16Type>(array, out),
            DataType::UInt32 => count_dict_canon_floats::<UInt32Type>(array, out),
            DataType::UInt64 => count_dict_canon_floats::<UInt64Type>(array, out),
            _ => out.fill(0),
        },
        DataType::RunEndEncoded(run_ends_field, _) => match run_ends_field.data_type() {
            DataType::Int16 => count_ree_canon_floats::<Int16Type>(array, out),
            DataType::Int32 => count_ree_canon_floats::<Int32Type>(array, out),
            DataType::Int64 => count_ree_canon_floats::<Int64Type>(array, out),
            _ => out.fill(0),
        },
        DataType::List(_) => count_list_canon_floats::<i32>(array, out),
        DataType::LargeList(_) => count_list_canon_floats::<i64>(array, out),
        DataType::ListView(_) => count_list_view_canon_floats::<i32>(array, out),
        DataType::LargeListView(_) => count_list_view_canon_floats::<i64>(array, out),
        DataType::FixedSizeList(_, elem_size) => {
            let Some(list) = array.as_any().downcast_ref::<FixedSizeListArray>() else {
                out.fill(0);
                return;
            };
            let Ok(size) = usize::try_from(*elem_size) else {
                out.fill(0);
                return;
            };
            let values = list.values();
            let mut elem_counts = vec![0u64; values.len()];
            count_canonicalized_floats_per_row(values.as_ref(), &mut elem_counts);
            let list_offset = list.offset();
            for (i, o) in out.iter_mut().enumerate() {
                if list.is_null(i) {
                    *o = 0;
                } else {
                    let start = (list_offset + i) * size;
                    let end = start + size;
                    *o = elem_counts[start..end].iter().sum();
                }
            }
        }
        DataType::Struct(_) => {
            let Some(s) = array.as_any().downcast_ref::<StructArray>() else {
                out.fill(0);
                return;
            };
            out.fill(0);
            let mut child_counts = vec![0u64; s.len()];
            for col in s.columns() {
                if !contains_float(col.data_type()) {
                    continue;
                }
                count_canonicalized_floats_per_row(col.as_ref(), &mut child_counts);
                for (i, o) in out.iter_mut().enumerate() {
                    if s.is_valid(i) {
                        *o = o.saturating_add(child_counts[i]);
                    }
                }
            }
        }
        DataType::Map(_, _) => {
            let Some(map) = array.as_any().downcast_ref::<MapArray>() else {
                out.fill(0);
                return;
            };
            let keys = map.keys();
            let vals = map.values();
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
            if track_keys {
                count_canonicalized_floats_per_row(keys.as_ref(), &mut key_counts);
            }
            if track_vals {
                count_canonicalized_floats_per_row(vals.as_ref(), &mut val_counts);
            }
            let offsets = map.offsets();
            for (i, o) in out.iter_mut().enumerate() {
                if map.is_null(i) {
                    *o = 0;
                } else {
                    let start = offsets[i].as_usize();
                    let end = offsets[i + 1].as_usize();
                    let k_sum: u64 = if track_keys {
                        key_counts[start..end].iter().sum()
                    } else {
                        0
                    };
                    let v_sum: u64 = if track_vals {
                        val_counts[start..end].iter().sum()
                    } else {
                        0
                    };
                    *o = k_sum.saturating_add(v_sum);
                }
            }
        }
        _ => out.fill(0),
    }
}

fn count_dict_canon_floats<K: ArrowDictionaryKeyType>(array: &dyn Array, out: &mut [u64]) {
    let Some(dict) = array.as_any().downcast_ref::<DictionaryArray<K>>() else {
        out.fill(0);
        return;
    };
    let dict_values = dict.values();
    let mut dict_counts = vec![0u64; dict_values.len()];
    count_canonicalized_floats_per_row(dict_values.as_ref(), &mut dict_counts);
    let keys = dict.keys();
    for (i, o) in out.iter_mut().enumerate() {
        if dict.is_null(i) {
            *o = 0;
        } else {
            let k = keys.value(i).as_usize();
            *o = dict_counts.get(k).copied().unwrap_or(0);
        }
    }
}

fn count_ree_canon_floats<R: RunEndIndexType>(array: &dyn Array, out: &mut [u64]) {
    let Some(run_arr) = array.as_any().downcast_ref::<RunArray<R>>() else {
        out.fill(0);
        return;
    };
    let values = run_arr.values();
    let mut val_counts = vec![0u64; values.len()];
    count_canonicalized_floats_per_row(values.as_ref(), &mut val_counts);
    out.fill(0);
    let run_ends = run_arr.run_ends();
    let logical_offset = run_ends.offset();
    let logical_end = logical_offset + run_ends.len();
    let mut prev_end = 0usize;
    for (r, &re) in run_ends.values().iter().enumerate() {
        let re_usize = re.as_usize();
        if re_usize > logical_offset && prev_end < logical_end {
            let start = prev_end.max(logical_offset) - logical_offset;
            let end = re_usize.min(logical_end) - logical_offset;
            out[start..end].fill(val_counts.get(r).copied().unwrap_or(0));
        }
        prev_end = re_usize;
        if prev_end >= logical_end {
            break;
        }
    }
}

fn count_list_canon_floats<O: OffsetSizeTrait>(array: &dyn Array, out: &mut [u64]) {
    let Some(list) = array.as_any().downcast_ref::<GenericListArray<O>>() else {
        out.fill(0);
        return;
    };
    let values = list.values();
    let mut elem_counts = vec![0u64; values.len()];
    count_canonicalized_floats_per_row(values.as_ref(), &mut elem_counts);
    let offsets = list.offsets();
    for (i, o) in out.iter_mut().enumerate() {
        if list.is_null(i) {
            *o = 0;
        } else {
            let start = offsets[i].as_usize();
            let end = offsets[i + 1].as_usize();
            *o = elem_counts[start..end].iter().sum();
        }
    }
}

fn count_list_view_canon_floats<O: OffsetSizeTrait>(array: &dyn Array, out: &mut [u64]) {
    let Some(list) = array.as_any().downcast_ref::<GenericListViewArray<O>>() else {
        out.fill(0);
        return;
    };
    let values = list.values();
    let mut elem_counts = vec![0u64; values.len()];
    count_canonicalized_floats_per_row(values.as_ref(), &mut elem_counts);
    let offsets = list.offsets();
    let sizes = list.sizes();
    for (i, o) in out.iter_mut().enumerate() {
        if list.is_null(i) {
            *o = 0;
        } else {
            let start = offsets[i].as_usize();
            let size = sizes[i].as_usize();
            *o = elem_counts[start..start + size].iter().sum();
        }
    }
}

fn push_missing(missing: &mut Vec<String>, name: &str) {
    if !missing.iter().any(|m| m == name) {
        missing.push(name.to_owned());
    }
}

/// A suite keyed-diff duplicate pass is reusable only when it covered exactly this key column
/// set (order-insensitive) over the same number of rows.
fn precomputed_matches(p: &PrecomputedDuplicates, columns: &[String], total_rows: u64) -> bool {
    let want: BTreeSet<&str> = columns.iter().map(String::as_str).collect();
    let have: BTreeSet<&str> = p.key_columns.iter().map(String::as_str).collect();
    p.total_rows == total_rows && want == have
}

fn push_rule_result(rules: &mut Vec<RuleResult>, findings: &mut Vec<Finding>, res: RuleResult) {
    if !res.passed {
        findings.push(Finding {
            rule_id: res.rule_id.clone(),
            severity: Severity::Error,
            column: res.column.clone(),
            message: res.message.clone(),
            location: None,
        });
    }
    rules.push(res);
}

/// First-seen position and exact key values of one colliding key.
type CapturedKey = ((u32, u32), Vec<(String, serde_json::Value)>);

/// One pending key-sample capture for a duplicate-key rule.
struct SampleRequest {
    rule_idx: usize,
    columns: Vec<String>,
    /// Wanted colliding hashes, (count desc, hash asc).
    order: Vec<(u128, u64)>,
    wanted: HashSet<u128>,
    /// `Some(row_count)` when every row shares one key (tier-0 proof): sample the first row.
    constant: Option<u64>,
    captured: HashMap<u128, CapturedKey>,
    const_capture: Option<CapturedKey>,
}

impl SampleRequest {
    fn new(
        rule_idx: usize,
        columns: Vec<String>,
        order: Vec<(u128, u64)>,
        constant: Option<u64>,
    ) -> Self {
        Self {
            rule_idx,
            columns,
            wanted: order.iter().map(|&(h, _)| h).collect(),
            order,
            constant,
            captured: HashMap::new(),
            const_capture: None,
        }
    }

    fn into_samples(self) -> Vec<DuplicateKeySample> {
        if let Some(count) = self.constant {
            return self
                .const_capture
                .map(|(_, key)| DuplicateKeySample {
                    key: OrderedJsonMap(key),
                    count,
                    pk_hash: None,
                })
                .into_iter()
                .collect();
        }
        let mut captured = self.captured;
        self.order
            .into_iter()
            .map(|(hash, count)| match captured.remove(&hash) {
                Some((_, key)) => DuplicateKeySample {
                    key: OrderedJsonMap(key),
                    count,
                    pk_hash: None,
                },
                // Not seen again (data changed between passes): report the hash, never guess.
                None => DuplicateKeySample {
                    key: OrderedJsonMap::default(),
                    count,
                    pk_hash: Some(format!("0x{hash:032x}")),
                },
            })
            .collect()
    }
}

/// Merged-schema fields (restricted to `projected` when given) that a batch may lack.
fn missing_fill_fields(
    meta: &TableSnapshotMeta,
    projected: Option<&[String]>,
) -> Vec<(String, DataType)> {
    let Some(schema) = meta.arrow_schema.as_deref() else {
        return Vec::new();
    };
    schema
        .fields()
        .iter()
        .filter(|f| projected.is_none_or(|cols| cols.iter().any(|c| c == f.name())))
        .map(|f| (f.name().clone(), f.data_type().clone()))
        .collect()
}

/// Append all-null columns (merged-schema type) for fields absent from this file's batch, so every
/// rule sees schema-evolution null semantics instead of skipping the batch (fail closed).
fn null_fill_missing(batch: RecordBatch, fields: &[(String, DataType)]) -> Result<RecordBatch> {
    let schema = batch.schema();
    let missing: Vec<&(String, DataType)> = fields
        .iter()
        .filter(|(name, _)| schema.index_of(name).is_err())
        .collect();
    if missing.is_empty() {
        return Ok(batch);
    }
    let n = batch.num_rows();
    let mut out_fields: Vec<arrow_schema::FieldRef> = schema.fields().iter().cloned().collect();
    let mut columns: Vec<arrow_array::ArrayRef> = batch.columns().to_vec();
    for (name, dt) in missing {
        out_fields.push(Arc::new(arrow_schema::Field::new(name, dt.clone(), true)));
        columns.push(arrow_array::new_null_array(dt, n));
    }
    RecordBatch::try_new_with_options(
        Arc::new(Schema::new(out_fields)),
        columns,
        &arrow_array::RecordBatchOptions::new().with_row_count(Some(n)),
    )
    .map_err(|e| LakeDiffError::External(format!("failed to null-fill missing columns: {e}")))
}

/// Key-only rescan used to materialize colliding key values. Runs only on the duplicate path:
/// projects just the key columns of the targets that need samples, hashes rows with the same
/// `ColumnarHasher::hash_columns` call as the main pass, and keeps the first (smallest
/// `(file_idx, row_offset)`) occurrence of each wanted hash, so the result never depends on
/// batch arrival order.
async fn collect_duplicate_samples(
    source: &dyn LakeSource,
    meta: &TableSnapshotMeta,
    budget: &Arc<MemoryBudget>,
    requests: &mut [SampleRequest],
) -> Result<()> {
    let mut union: Vec<String> = Vec::new();
    for req in requests.iter() {
        for col in &req.columns {
            if !union.contains(col) {
                union.push(col.clone());
            }
        }
    }
    let fill_fields = missing_fill_fields(meta, Some(&union));
    let mut scan_opts = ScanOptions::with_budget(Arc::clone(budget));
    scan_opts.projected_columns = Some(union);
    let mut rx = source.open_indexed_scan(scan_opts)?;
    let mut hasher = ColumnarHasher::new();
    while let Some(batch_res) = rx.recv().await {
        let indexed = batch_res?;
        let filled = null_fill_missing(indexed.batch.clone(), &fill_fields)?;
        let batch = &filled;
        if batch.num_rows() == 0 {
            continue;
        }
        let schema = batch.schema();
        let mut name_to_idx: HashMap<&str, usize> = HashMap::with_capacity(schema.fields().len());
        for (idx, field) in schema.fields().iter().enumerate() {
            name_to_idx.insert(field.name().as_str(), idx);
        }
        for req in requests.iter_mut() {
            let mut indices = Vec::with_capacity(req.columns.len());
            let mut names = Vec::with_capacity(req.columns.len());
            for col in &req.columns {
                if let Some(&idx) = name_to_idx.get(col.as_str()) {
                    indices.push(idx);
                    names.push(col.as_str());
                }
            }
            if indices.len() != req.columns.len() {
                continue;
            }
            let key_at = |row: usize| -> Vec<(String, serde_json::Value)> {
                req.columns
                    .iter()
                    .zip(&indices)
                    .map(|(name, &idx)| {
                        (
                            name.clone(),
                            crate::arrow_fmt::arrow_cell_to_json(batch.column(idx).as_ref(), row),
                        )
                    })
                    .collect()
            };
            if req.constant.is_some() {
                let pos = (indexed.file_idx, indexed.row_offsets.row_offset(0));
                if req.const_capture.as_ref().is_none_or(|(p, _)| pos < *p) {
                    let key = key_at(0);
                    req.const_capture = Some((pos, key));
                }
                continue;
            }
            let hashes = hasher.hash_columns(batch, &indices, &names)?;
            let mut updates: Vec<(u128, (u32, u32), usize)> = Vec::new();
            for (row, h) in hashes.iter().enumerate() {
                if req.wanted.contains(h) {
                    let pos = (indexed.file_idx, indexed.row_offsets.row_offset(row));
                    if req.captured.get(h).is_none_or(|(p, _)| pos < *p) {
                        updates.push((*h, pos, row));
                    }
                }
            }
            for (h, pos, row) in updates {
                if req.captured.get(&h).is_none_or(|(p, _)| pos < *p) {
                    let key = key_at(row);
                    req.captured.insert(h, (pos, key));
                }
            }
        }
    }
    Ok(())
}

fn push_rule_and_finding(
    rules: &mut Vec<RuleResult>,
    findings: &mut Vec<Finding>,
    rule_id: &str,
    column: Option<String>,
    passed: bool,
    failed_count: u64,
    message: String,
) {
    let res = RuleResult::new(rule_id, column, passed, failed_count, message);
    push_rule_result(rules, findings, res);
}

fn evaluate_column_drift(
    col_name: &str,
    base_col: &ColumnProfile,
    curr_col: Option<&ColumnProfile>,
    col_contract: Option<&ColumnContract>,
) -> ColumnDriftReport {
    let Some(curr_col) = curr_col else {
        return ColumnDriftReport {
            column: col_name.to_owned(),
            status: DriftStatus::Unknown,
            numeric: None,
            baseline_ndv: None,
            current_ndv: None,
            ndv_change_pct: None,
            reason: Some(format!("column `{col_name}` missing in current dataset")),
        };
    };

    match (base_col, curr_col) {
        (ColumnProfile::Numeric(b), ColumnProfile::Numeric(c)) => {
            let mut metrics = compute_numeric_drift(b, c);
            let mut status = metrics.status;
            let mut reasons = Vec::new();
            if let Some(r) = &metrics.reason {
                reasons.push(r.clone());
            }

            if status != DriftStatus::Unknown
                && let Some(cc) = col_contract
            {
                if let Some(max_psi) = cc.max_psi {
                    match metrics.psi {
                        Some(psi) if psi > max_psi => {
                            status = DriftStatus::Drifted;
                            reasons.push(format!("PSI {psi:.4} > max_psi {max_psi:.4}"));
                        }
                        None => {
                            status = DriftStatus::Unknown;
                            reasons.push("PSI unavailable".to_owned());
                        }
                        _ => {}
                    }
                }
                if let Some(max_w1) = cc.max_w1_sigma {
                    match metrics.w1_over_sigma {
                        Some(w1) if w1 > max_w1 => {
                            status = DriftStatus::Drifted;
                            reasons.push(format!("W1/sigma {w1:.4} > max_w1_sigma {max_w1:.4}"));
                        }
                        None => {
                            status = DriftStatus::Unknown;
                            reasons.push("W1/sigma unavailable".to_owned());
                        }
                        _ => {}
                    }
                }
            }

            metrics.status = status;
            let reason = if reasons.is_empty() {
                None
            } else {
                Some(reasons.join("; "))
            };
            if metrics.reason.is_none() {
                metrics.reason.clone_from(&reason);
            }

            ColumnDriftReport {
                column: col_name.to_owned(),
                status,
                numeric: Some(metrics),
                baseline_ndv: None,
                current_ndv: None,
                ndv_change_pct: None,
                reason,
            }
        }
        (ColumnProfile::Categorical(b), ColumnProfile::Categorical(c)) => {
            let ndv_change = compute_ndv_drift(b.ndv_estimate, c.ndv_estimate);
            let mut status = DriftStatus::Ok;
            let mut reason = None;

            if let Some(max_ndv) = col_contract.and_then(|cc| cc.max_ndv_change_pct) {
                match ndv_change {
                    Some(pct) if pct > max_ndv => {
                        status = DriftStatus::Drifted;
                        reason = Some(format!(
                            "NDV change {pct:.2}% > max_ndv_change_pct {max_ndv:.2}%"
                        ));
                    }
                    None => {
                        status = DriftStatus::Unknown;
                        reason =
                            Some("NDV change unavailable (zero or non-finite baseline)".to_owned());
                    }
                    _ => {}
                }
            }

            ColumnDriftReport {
                column: col_name.to_owned(),
                status,
                numeric: None,
                baseline_ndv: Some(b.ndv_estimate),
                current_ndv: Some(c.ndv_estimate),
                ndv_change_pct: ndv_change,
                reason,
            }
        }
        _ => ColumnDriftReport {
            column: col_name.to_owned(),
            status: DriftStatus::Unknown,
            numeric: None,
            baseline_ndv: None,
            current_ndv: None,
            ndv_change_pct: None,
            reason: Some(format!(
                "column `{col_name}` changed between numeric and categorical"
            )),
        },
    }
}

fn evaluate_vector_drift(
    col_name: &str,
    base: &VectorColumnProfile,
    curr: Option<&VectorColumnProfile>,
    dim_mismatch_rows: u64,
) -> VectorDriftReport {
    let mut report = VectorDriftReport {
        column: col_name.to_owned(),
        status: DriftStatus::Unknown,
        dim: Some(base.dim),
        baseline_count: base.total_count,
        current_count: curr.map_or(0, |c| c.total_count),
        baseline_null_count: base.null_count,
        current_null_count: curr.map_or(0, |c| c.null_count),
        baseline_zero_count: base.zero_count,
        current_zero_count: curr.map_or(0, |c| c.zero_count),
        baseline_nan_count: base.nan_count,
        current_nan_count: curr.map_or(0, |c| c.nan_count),
        dim_mismatch_rows,
        sw2: None,
        reason: None,
    };

    let Some(curr_prof) = curr else {
        report.reason = Some(format!(
            "vector column `{col_name}` missing in current dataset"
        ));
        return report;
    };

    if dim_mismatch_rows > 0 {
        report.reason = Some(format!(
            "{dim_mismatch_rows} rows had mismatched vector dimension on `{col_name}`"
        ));
        return report;
    }

    if base.dim != curr_prof.dim {
        report.dim = Some(curr_prof.dim);
        report.reason = Some(format!(
            "vector dimension mismatch on `{col_name}`: baseline={}, current={}",
            base.dim, curr_prof.dim
        ));
        return report;
    }

    let base_finite = base
        .total_count
        .saturating_sub(base.null_count)
        .saturating_sub(base.nan_count);
    let curr_finite = curr_prof
        .total_count
        .saturating_sub(curr_prof.null_count)
        .saturating_sub(curr_prof.nan_count);
    if base_finite == 0 || curr_finite == 0 {
        report.reason = Some(format!(
            "insufficient finite vector samples on `{col_name}` (baseline_finite={base_finite}, current_finite={curr_finite})"
        ));
        return report;
    }

    match compute_sw2(&base.sw2, &curr_prof.sw2) {
        Ok(sw2) => {
            report.status = DriftStatus::Ok;
            report.sw2 = Some(sw2);
        }
        Err(err) => {
            report.reason = Some(err.to_string());
        }
    }
    report
}

fn evaluate_stitching_drift(
    base: &StitchingProfile,
    curr: Option<&StitchingProfile>,
) -> StitchingDriftReport {
    let report = match curr {
        Some(curr_prof) if base.overflowed || curr_prof.overflowed => StitchingReport {
            status: StitchingStatus::Unknown,
            cjsd_bits: 0.0,
            mi_corr_left: 0.0,
            mi_corr_right: 0.0,
            n_left: base.total_count,
            n_right: curr_prof.total_count,
            active_cells: 0,
            reason: Some(format!(
                "stitching bucket capacity overflowed for ({}, {})",
                base.vector_column, base.tabular_column
            )),
        },
        Some(curr_prof) => compute_stitching_drift(base, curr_prof),
        None => StitchingReport {
            status: StitchingStatus::Unknown,
            cjsd_bits: 0.0,
            mi_corr_left: 0.0,
            mi_corr_right: 0.0,
            n_left: base.total_count,
            n_right: 0,
            active_cells: 0,
            reason: Some(format!(
                "missing stitching profile for ({}, {}) in current dataset",
                base.vector_column, base.tabular_column
            )),
        },
    };
    StitchingDriftReport {
        vector_column: base.vector_column.clone(),
        tabular_column: base.tabular_column.clone(),
        status: report.status,
        cjsd_bits: report.cjsd_bits,
        mi_corr_left: report.mi_corr_left,
        mi_corr_right: report.mi_corr_right,
        n_left: report.n_left,
        n_right: report.n_right,
        active_cells: report.active_cells,
        reason: report.reason,
    }
}

pub(crate) struct NumericBounds {
    pub(crate) min: Option<NumericBound>,
    pub(crate) max: Option<NumericBound>,
    pub(crate) exclusive_min: Option<NumericBound>,
    pub(crate) exclusive_max: Option<NumericBound>,
}

#[inline]
fn eval_bound_flags(
    bounds: &NumericBounds,
    cmp: impl Fn(&NumericBound) -> Option<Ordering>,
) -> [bool; 4] {
    [
        bounds
            .min
            .as_ref()
            .is_some_and(|b| matches!(cmp(b), Some(Ordering::Less) | None)),
        bounds
            .max
            .as_ref()
            .is_some_and(|b| matches!(cmp(b), Some(Ordering::Greater) | None)),
        bounds
            .exclusive_min
            .as_ref()
            .is_some_and(|b| matches!(cmp(b), Some(Ordering::Less | Ordering::Equal) | None)),
        bounds
            .exclusive_max
            .as_ref()
            .is_some_and(|b| matches!(cmp(b), Some(Ordering::Greater | Ordering::Equal) | None)),
    ]
}

#[inline]
fn add_bound_flags(fails: &mut [u64; 4], flags: [bool; 4], count: u64) {
    for (f, flag) in fails.iter_mut().zip(flags) {
        if flag {
            *f += count;
        }
    }
}

fn check_numeric_bounds(array: &dyn Array, bounds: &NumericBounds, fails: &mut [u64; 4]) -> bool {
    check_numeric_bounds_inner(array, bounds, &mut |opt_flags, count| {
        if let Some(flags) = opt_flags {
            add_bound_flags(fails, flags, count);
        }
    })
}

pub(crate) fn check_numeric_bounds_inner(
    array: &dyn Array,
    bounds: &NumericBounds,
    on_elem: &mut dyn FnMut(Option<[bool; 4]>, u64),
) -> bool {
    match array.data_type() {
        DataType::Int8 => check_prim_int_bounds::<Int8Type>(array, bounds, on_elem),
        DataType::Int16 => check_prim_int_bounds::<Int16Type>(array, bounds, on_elem),
        DataType::Int32 => check_prim_int_bounds::<Int32Type>(array, bounds, on_elem),
        DataType::Int64 => check_prim_int_bounds::<Int64Type>(array, bounds, on_elem),
        DataType::UInt8 => check_prim_int_bounds::<UInt8Type>(array, bounds, on_elem),
        DataType::UInt16 => check_prim_int_bounds::<UInt16Type>(array, bounds, on_elem),
        DataType::UInt32 => check_prim_int_bounds::<UInt32Type>(array, bounds, on_elem),
        DataType::UInt64 => check_prim_int_bounds::<UInt64Type>(array, bounds, on_elem),
        DataType::Float16 => {
            let Some(arr) = array.as_any().downcast_ref::<Float16Array>() else {
                return false;
            };
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    on_elem(None, 1);
                } else {
                    let v = f64::from(arr.value(i).to_f32());
                    on_elem(Some(eval_bound_flags(bounds, |b| b.cmp_f64(v))), 1);
                }
            }
            true
        }
        DataType::Float32 => {
            let Some(arr) = array.as_any().downcast_ref::<Float32Array>() else {
                return false;
            };
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    on_elem(None, 1);
                } else {
                    let v = f64::from(arr.value(i));
                    on_elem(Some(eval_bound_flags(bounds, |b| b.cmp_f64(v))), 1);
                }
            }
            true
        }
        DataType::Float64 => {
            let Some(arr) = array.as_any().downcast_ref::<Float64Array>() else {
                return false;
            };
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    on_elem(None, 1);
                } else {
                    let v = arr.value(i);
                    on_elem(Some(eval_bound_flags(bounds, |b| b.cmp_f64(v))), 1);
                }
            }
            true
        }
        DataType::Decimal32(_, scale) => {
            let Some(arr) = array.as_any().downcast_ref::<Decimal32Array>() else {
                return false;
            };
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    on_elem(None, 1);
                } else {
                    let v = i128::from(arr.value(i));
                    on_elem(
                        Some(eval_bound_flags(bounds, |b| b.cmp_decimal128(v, *scale))),
                        1,
                    );
                }
            }
            true
        }
        DataType::Decimal64(_, scale) => {
            let Some(arr) = array.as_any().downcast_ref::<Decimal64Array>() else {
                return false;
            };
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    on_elem(None, 1);
                } else {
                    let v = i128::from(arr.value(i));
                    on_elem(
                        Some(eval_bound_flags(bounds, |b| b.cmp_decimal128(v, *scale))),
                        1,
                    );
                }
            }
            true
        }
        DataType::Decimal128(_, scale) => {
            let Some(arr) = array.as_any().downcast_ref::<Decimal128Array>() else {
                return false;
            };
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    on_elem(None, 1);
                } else {
                    let v = arr.value(i);
                    on_elem(
                        Some(eval_bound_flags(bounds, |b| b.cmp_decimal128(v, *scale))),
                        1,
                    );
                }
            }
            true
        }
        DataType::Decimal256(_, scale) => {
            let Some(arr) = array.as_any().downcast_ref::<Decimal256Array>() else {
                return false;
            };
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    on_elem(None, 1);
                } else {
                    let s = arr.value(i).to_string();
                    on_elem(
                        Some(eval_bound_flags(bounds, |b| b.cmp_decimal256(&s, *scale))),
                        1,
                    );
                }
            }
            true
        }
        DataType::Dictionary(key_dt, _) => match key_dt.as_ref() {
            DataType::Int8 => check_dict_bounds::<Int8Type>(array, bounds, on_elem),
            DataType::Int16 => check_dict_bounds::<Int16Type>(array, bounds, on_elem),
            DataType::Int32 => check_dict_bounds::<Int32Type>(array, bounds, on_elem),
            DataType::Int64 => check_dict_bounds::<Int64Type>(array, bounds, on_elem),
            DataType::UInt8 => check_dict_bounds::<UInt8Type>(array, bounds, on_elem),
            DataType::UInt16 => check_dict_bounds::<UInt16Type>(array, bounds, on_elem),
            DataType::UInt32 => check_dict_bounds::<UInt32Type>(array, bounds, on_elem),
            DataType::UInt64 => check_dict_bounds::<UInt64Type>(array, bounds, on_elem),
            _ => false,
        },
        DataType::RunEndEncoded(re_field, _) => match re_field.data_type() {
            DataType::Int16 => check_ree_bounds::<Int16Type>(array, bounds, on_elem),
            DataType::Int32 => check_ree_bounds::<Int32Type>(array, bounds, on_elem),
            DataType::Int64 => check_ree_bounds::<Int64Type>(array, bounds, on_elem),
            _ => false,
        },
        _ => false,
    }
}

fn check_prim_int_bounds<T: arrow_array::types::ArrowPrimitiveType>(
    array: &dyn Array,
    bounds: &NumericBounds,
    on_elem: &mut dyn FnMut(Option<[bool; 4]>, u64),
) -> bool
where
    T::Native: Into<i128>,
{
    let Some(arr) = array
        .as_any()
        .downcast_ref::<arrow_array::PrimitiveArray<T>>()
    else {
        return false;
    };
    for i in 0..arr.len() {
        if arr.is_null(i) {
            on_elem(None, 1);
        } else {
            let v: i128 = arr.value(i).into();
            on_elem(Some(eval_bound_flags(bounds, |b| b.cmp_i128(v))), 1);
        }
    }
    true
}

fn check_dict_bounds<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
    bounds: &NumericBounds,
    on_elem: &mut dyn FnMut(Option<[bool; 4]>, u64),
) -> bool {
    let Some(dict) = array.as_any().downcast_ref::<DictionaryArray<K>>() else {
        return false;
    };
    let mut dict_flags = Vec::with_capacity(dict.values().len());
    if !check_numeric_bounds_inner(dict.values().as_ref(), bounds, &mut |flags, count| {
        for _ in 0..count {
            dict_flags.push(flags);
        }
    }) {
        return false;
    }
    let keys = dict.keys();
    for i in 0..dict.len() {
        if dict.is_null(i) {
            on_elem(None, 1);
        } else {
            let k = keys.value(i).as_usize();
            on_elem(dict_flags.get(k).copied().flatten(), 1);
        }
    }
    true
}

fn check_ree_bounds<R: RunEndIndexType>(
    array: &dyn Array,
    bounds: &NumericBounds,
    on_elem: &mut dyn FnMut(Option<[bool; 4]>, u64),
) -> bool {
    let Some(run) = array.as_any().downcast_ref::<RunArray<R>>() else {
        return false;
    };
    let mut run_flags = Vec::with_capacity(run.values().len());
    if !check_numeric_bounds_inner(run.values().as_ref(), bounds, &mut |flags, count| {
        for _ in 0..count {
            run_flags.push(flags);
        }
    }) {
        return false;
    }
    let run_ends = run.run_ends();
    let logical_offset = run_ends.offset();
    let logical_end = logical_offset + run_ends.len();
    let mut prev_end = 0usize;
    for (r, &re) in run_ends.values().iter().enumerate() {
        let re_usize = re.as_usize();
        if re_usize > logical_offset && prev_end < logical_end {
            let start = prev_end.max(logical_offset);
            let end = re_usize.min(logical_end);
            let count = (end - start) as u64;
            on_elem(run_flags.get(r).copied().flatten(), count);
        }
        prev_end = re_usize;
        if prev_end >= logical_end {
            break;
        }
    }
    true
}

fn is_blank_string_at(array: &dyn Array, idx: usize) -> bool {
    match array.data_type() {
        DataType::Utf8 => array
            .as_any()
            .downcast_ref::<StringArray>()
            .is_some_and(|a| !a.is_null(idx) && a.value(idx).trim().is_empty()),
        DataType::LargeUtf8 => array
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .is_some_and(|a| !a.is_null(idx) && a.value(idx).trim().is_empty()),
        DataType::Utf8View => array
            .as_any()
            .downcast_ref::<StringViewArray>()
            .is_some_and(|a| !a.is_null(idx) && a.value(idx).trim().is_empty()),
        DataType::Dictionary(key_dt, _) => match key_dt.as_ref() {
            DataType::Int8 => is_blank_dict_at::<Int8Type>(array, idx),
            DataType::Int16 => is_blank_dict_at::<Int16Type>(array, idx),
            DataType::Int32 => is_blank_dict_at::<Int32Type>(array, idx),
            DataType::Int64 => is_blank_dict_at::<Int64Type>(array, idx),
            DataType::UInt8 => is_blank_dict_at::<UInt8Type>(array, idx),
            DataType::UInt16 => is_blank_dict_at::<UInt16Type>(array, idx),
            DataType::UInt32 => is_blank_dict_at::<UInt32Type>(array, idx),
            DataType::UInt64 => is_blank_dict_at::<UInt64Type>(array, idx),
            _ => false,
        },
        _ => false,
    }
}

fn is_blank_dict_at<K: ArrowDictionaryKeyType>(array: &dyn Array, idx: usize) -> bool {
    let Some(dict) = array.as_any().downcast_ref::<DictionaryArray<K>>() else {
        return false;
    };
    if dict.is_null(idx) {
        return false;
    }
    let key = dict.keys().value(idx).as_usize();
    is_blank_string_at(dict.values().as_ref(), key)
}

fn visit_f64_values(array: &dyn Array, mut f: impl FnMut(Option<f64>)) -> bool {
    visit_f64_values_inner(array, &mut f)
}

fn visit_f64_values_inner(array: &dyn Array, f: &mut dyn FnMut(Option<f64>)) -> bool {
    match array.data_type() {
        DataType::Int8 => visit_prim::<Int8Type>(array, f, f64::from),
        DataType::Int16 => visit_prim::<Int16Type>(array, f, f64::from),
        DataType::Int32 => visit_prim::<Int32Type>(array, f, f64::from),
        DataType::Int64 => visit_prim::<Int64Type>(array, f, |v| v as f64),
        DataType::UInt8 => visit_prim::<UInt8Type>(array, f, f64::from),
        DataType::UInt16 => visit_prim::<UInt16Type>(array, f, f64::from),
        DataType::UInt32 => visit_prim::<UInt32Type>(array, f, f64::from),
        DataType::UInt64 => visit_prim::<UInt64Type>(array, f, |v| v as f64),
        DataType::Float16 => {
            let Some(arr) = array.as_any().downcast_ref::<Float16Array>() else {
                return false;
            };
            for i in 0..arr.len() {
                f(if arr.is_null(i) {
                    None
                } else {
                    Some(f64::from(arr.value(i).to_f32()))
                });
            }
            true
        }
        DataType::Float32 => {
            let Some(arr) = array.as_any().downcast_ref::<Float32Array>() else {
                return false;
            };
            for i in 0..arr.len() {
                f(if arr.is_null(i) {
                    None
                } else {
                    Some(f64::from(arr.value(i)))
                });
            }
            true
        }
        DataType::Float64 => {
            let Some(arr) = array.as_any().downcast_ref::<Float64Array>() else {
                return false;
            };
            for i in 0..arr.len() {
                f(if arr.is_null(i) {
                    None
                } else {
                    Some(arr.value(i))
                });
            }
            true
        }
        DataType::Decimal32(_, scale) => {
            let Some(arr) = array.as_any().downcast_ref::<Decimal32Array>() else {
                return false;
            };
            let div = 10_f64.powi(i32::from(*scale));
            for i in 0..arr.len() {
                f(if arr.is_null(i) {
                    None
                } else {
                    Some(f64::from(arr.value(i)) / div)
                });
            }
            true
        }
        DataType::Decimal64(_, scale) => {
            let Some(arr) = array.as_any().downcast_ref::<Decimal64Array>() else {
                return false;
            };
            let div = 10_f64.powi(i32::from(*scale));
            for i in 0..arr.len() {
                f(if arr.is_null(i) {
                    None
                } else {
                    Some((arr.value(i) as f64) / div)
                });
            }
            true
        }
        DataType::Decimal128(_, scale) => {
            let Some(arr) = array.as_any().downcast_ref::<Decimal128Array>() else {
                return false;
            };
            let div = 10_f64.powi(i32::from(*scale));
            for i in 0..arr.len() {
                f(if arr.is_null(i) {
                    None
                } else {
                    Some((arr.value(i) as f64) / div)
                });
            }
            true
        }
        DataType::Decimal256(_, scale) => {
            let Some(arr) = array.as_any().downcast_ref::<Decimal256Array>() else {
                return false;
            };
            let div = 10_f64.powi(i32::from(*scale));
            for i in 0..arr.len() {
                f(if arr.is_null(i) {
                    None
                } else {
                    arr.value(i)
                        .to_string()
                        .parse::<f64>()
                        .ok()
                        .map(|v| v / div)
                });
            }
            true
        }
        DataType::Dictionary(key_dt, _) => match key_dt.as_ref() {
            DataType::Int8 => visit_dict_f64::<Int8Type>(array, f),
            DataType::Int16 => visit_dict_f64::<Int16Type>(array, f),
            DataType::Int32 => visit_dict_f64::<Int32Type>(array, f),
            DataType::Int64 => visit_dict_f64::<Int64Type>(array, f),
            DataType::UInt8 => visit_dict_f64::<UInt8Type>(array, f),
            DataType::UInt16 => visit_dict_f64::<UInt16Type>(array, f),
            DataType::UInt32 => visit_dict_f64::<UInt32Type>(array, f),
            DataType::UInt64 => visit_dict_f64::<UInt64Type>(array, f),
            _ => false,
        },
        DataType::RunEndEncoded(re_field, _) => match re_field.data_type() {
            DataType::Int16 => visit_ree_f64::<Int16Type>(array, f),
            DataType::Int32 => visit_ree_f64::<Int32Type>(array, f),
            DataType::Int64 => visit_ree_f64::<Int64Type>(array, f),
            _ => false,
        },
        _ => false,
    }
}

fn visit_prim<T: arrow_array::types::ArrowPrimitiveType>(
    array: &dyn Array,
    f: &mut dyn FnMut(Option<f64>),
    conv: fn(T::Native) -> f64,
) -> bool {
    let Some(arr) = array
        .as_any()
        .downcast_ref::<arrow_array::PrimitiveArray<T>>()
    else {
        return false;
    };
    for i in 0..arr.len() {
        f(if arr.is_null(i) {
            None
        } else {
            Some(conv(arr.value(i)))
        });
    }
    true
}

fn visit_dict_f64<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
    f: &mut dyn FnMut(Option<f64>),
) -> bool {
    let Some(dict) = array.as_any().downcast_ref::<DictionaryArray<K>>() else {
        return false;
    };
    let mut dict_vals = Vec::with_capacity(dict.values().len());
    if !visit_f64_values_inner(dict.values().as_ref(), &mut |v| dict_vals.push(v)) {
        return false;
    }
    let keys = dict.keys();
    for i in 0..dict.len() {
        if dict.is_null(i) {
            f(None);
        } else {
            let k = keys.value(i).as_usize();
            f(dict_vals.get(k).copied().flatten());
        }
    }
    true
}

fn visit_ree_f64<R: RunEndIndexType>(array: &dyn Array, f: &mut dyn FnMut(Option<f64>)) -> bool {
    let Some(run) = array.as_any().downcast_ref::<RunArray<R>>() else {
        return false;
    };
    let mut run_vals = Vec::with_capacity(run.values().len());
    if !visit_f64_values_inner(run.values().as_ref(), &mut |v| run_vals.push(v)) {
        return false;
    }
    let run_ends = run.run_ends();
    let logical_offset = run_ends.offset();
    let logical_end = logical_offset + run_ends.len();
    let mut prev_end = 0usize;
    for (r, &re) in run_ends.values().iter().enumerate() {
        let re_usize = re.as_usize();
        if re_usize > logical_offset && prev_end < logical_end {
            let start = prev_end.max(logical_offset);
            let end = re_usize.min(logical_end);
            let val = run_vals.get(r).copied().flatten();
            for _ in start..end {
                f(val);
            }
        }
        prev_end = re_usize;
        if prev_end >= logical_end {
            break;
        }
    }
    true
}

/// How a non-text cell becomes text.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CellText {
    /// Rule evaluation: the full display text (ISO 8601 temporals, nested values untruncated), so
    /// no value can hide from a text rule.
    Exact,
    /// Profile sketch tokens and stitch tabs: the frozen v0.6 encoding (raw temporal integers,
    /// nested values capped at 256 items / 4096 chars) so saved `--baseline` profiles still match.
    Compact,
}

pub(crate) fn visit_str_values(
    array: &dyn Array,
    mode: CellText,
    mut f: impl FnMut(Option<Cow<'_, str>>),
) {
    visit_str_values_inner(array, mode, &mut f);
}

fn visit_str_values_inner(
    array: &dyn Array,
    mode: CellText,
    f: &mut dyn FnMut(Option<Cow<'_, str>>),
) {
    match array.data_type() {
        DataType::Utf8 => {
            if let Some(arr) = array.as_any().downcast_ref::<StringArray>() {
                for i in 0..arr.len() {
                    f(if arr.is_null(i) {
                        None
                    } else {
                        Some(Cow::Borrowed(arr.value(i)))
                    });
                }
            }
        }
        DataType::LargeUtf8 => {
            if let Some(arr) = array.as_any().downcast_ref::<LargeStringArray>() {
                for i in 0..arr.len() {
                    f(if arr.is_null(i) {
                        None
                    } else {
                        Some(Cow::Borrowed(arr.value(i)))
                    });
                }
            }
        }
        DataType::Utf8View => {
            if let Some(arr) = array.as_any().downcast_ref::<StringViewArray>() {
                for i in 0..arr.len() {
                    f(if arr.is_null(i) {
                        None
                    } else {
                        Some(Cow::Borrowed(arr.value(i)))
                    });
                }
            }
        }
        DataType::Boolean => {
            if let Some(arr) = array.as_any().downcast_ref::<BooleanArray>() {
                for i in 0..arr.len() {
                    f(if arr.is_null(i) {
                        None
                    } else {
                        Some(Cow::Borrowed(if arr.value(i) { "true" } else { "false" }))
                    });
                }
            }
        }
        DataType::Int8 => visit_display::<Int8Type>(array, f),
        DataType::Int16 => visit_display::<Int16Type>(array, f),
        DataType::Int32 => visit_display::<Int32Type>(array, f),
        DataType::Int64 => visit_display::<Int64Type>(array, f),
        DataType::UInt8 => visit_display::<UInt8Type>(array, f),
        DataType::UInt16 => visit_display::<UInt16Type>(array, f),
        DataType::UInt32 => visit_display::<UInt32Type>(array, f),
        DataType::UInt64 => visit_display::<UInt64Type>(array, f),
        DataType::Float16 => {
            if let Some(arr) = array.as_any().downcast_ref::<Float16Array>() {
                for i in 0..arr.len() {
                    f(if arr.is_null(i) {
                        None
                    } else {
                        Some(Cow::Owned(arr.value(i).to_f32().to_string()))
                    });
                }
            }
        }
        DataType::Float32 => visit_display::<Float32Type>(array, f),
        DataType::Float64 => visit_display::<Float64Type>(array, f),
        DataType::Date32 if mode == CellText::Compact => visit_display::<Date32Type>(array, f),
        DataType::Date64 if mode == CellText::Compact => visit_display::<Date64Type>(array, f),
        DataType::Timestamp(unit, _) if mode == CellText::Compact => match unit {
            TimeUnit::Second => visit_display::<TimestampSecondType>(array, f),
            TimeUnit::Millisecond => visit_display::<TimestampMillisecondType>(array, f),
            TimeUnit::Microsecond => visit_display::<TimestampMicrosecondType>(array, f),
            TimeUnit::Nanosecond => visit_display::<TimestampNanosecondType>(array, f),
        },
        DataType::Dictionary(key_dt, _) => match key_dt.as_ref() {
            DataType::Int8 => visit_dict_str::<Int8Type>(array, mode, f),
            DataType::Int16 => visit_dict_str::<Int16Type>(array, mode, f),
            DataType::Int32 => visit_dict_str::<Int32Type>(array, mode, f),
            DataType::Int64 => visit_dict_str::<Int64Type>(array, mode, f),
            DataType::UInt8 => visit_dict_str::<UInt8Type>(array, mode, f),
            DataType::UInt16 => visit_dict_str::<UInt16Type>(array, mode, f),
            DataType::UInt32 => visit_dict_str::<UInt32Type>(array, mode, f),
            DataType::UInt64 => visit_dict_str::<UInt64Type>(array, mode, f),
            _ => {}
        },
        DataType::RunEndEncoded(re_field, _) => match re_field.data_type() {
            DataType::Int16 => visit_ree_str::<Int16Type>(array, mode, f),
            DataType::Int32 => visit_ree_str::<Int32Type>(array, mode, f),
            DataType::Int64 => visit_ree_str::<Int64Type>(array, mode, f),
            _ => {}
        },
        _ => {
            let (max_items, max_chars) = match mode {
                CellText::Exact => (usize::MAX, usize::MAX),
                CellText::Compact => (256, 4096),
            };
            for i in 0..array.len() {
                if array.is_null(i) {
                    f(None);
                } else {
                    f(Some(Cow::Owned(crate::arrow_fmt::format_arrow_cell(
                        array, i, max_items, max_chars,
                    ))));
                }
            }
        }
    }
}

fn visit_display<T: arrow_array::types::ArrowPrimitiveType>(
    array: &dyn Array,
    f: &mut dyn FnMut(Option<Cow<'_, str>>),
) where
    T::Native: fmt::Display,
{
    if let Some(arr) = array
        .as_any()
        .downcast_ref::<arrow_array::PrimitiveArray<T>>()
    {
        for i in 0..arr.len() {
            f(if arr.is_null(i) {
                None
            } else {
                Some(Cow::Owned(arr.value(i).to_string()))
            });
        }
    }
}

fn visit_dict_str<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
    mode: CellText,
    f: &mut dyn FnMut(Option<Cow<'_, str>>),
) {
    let Some(dict) = array.as_any().downcast_ref::<DictionaryArray<K>>() else {
        return;
    };
    let values = dict.values().as_ref();
    // String dictionaries (the common case) are read in place; owning a copy of every value
    // per batch made dictionary columns allocation-bound.
    if let Some(v) = values.as_any().downcast_ref::<StringArray>() {
        return emit_dict_keys(
            dict,
            |k| (k < v.len() && v.is_valid(k)).then(|| v.value(k)),
            f,
        );
    }
    if let Some(v) = values.as_any().downcast_ref::<LargeStringArray>() {
        return emit_dict_keys(
            dict,
            |k| (k < v.len() && v.is_valid(k)).then(|| v.value(k)),
            f,
        );
    }
    if let Some(v) = values.as_any().downcast_ref::<StringViewArray>() {
        return emit_dict_keys(
            dict,
            |k| (k < v.len() && v.is_valid(k)).then(|| v.value(k)),
            f,
        );
    }
    let mut dict_vals: Vec<Option<String>> = Vec::with_capacity(values.len());
    visit_str_values_inner(values, mode, &mut |v| {
        dict_vals.push(v.map(Cow::into_owned));
    });
    emit_dict_keys(dict, |k| dict_vals.get(k).and_then(|o| o.as_deref()), f);
}

fn emit_dict_keys<'v, K: ArrowDictionaryKeyType>(
    dict: &DictionaryArray<K>,
    lookup: impl Fn(usize) -> Option<&'v str>,
    f: &mut dyn FnMut(Option<Cow<'_, str>>),
) {
    let keys = dict.keys();
    for i in 0..dict.len() {
        if dict.is_null(i) {
            f(None);
        } else {
            f(lookup(keys.value(i).as_usize()).map(Cow::Borrowed));
        }
    }
}

fn visit_ree_str<R: RunEndIndexType>(
    array: &dyn Array,
    mode: CellText,
    f: &mut dyn FnMut(Option<Cow<'_, str>>),
) {
    let Some(run) = array.as_any().downcast_ref::<RunArray<R>>() else {
        return;
    };
    // Logical row span of each run inside this array's window.
    let run_ends = run.run_ends();
    let logical_offset = run_ends.offset();
    let logical_end = logical_offset + run_ends.len();
    let mut spans: Vec<usize> = Vec::with_capacity(run.values().len());
    let mut prev_end = 0usize;
    for &re in run_ends.values() {
        let re_usize = re.as_usize();
        let start = prev_end.max(logical_offset);
        let end = re_usize.min(logical_end);
        spans.push(end.saturating_sub(start));
        prev_end = re_usize;
        if prev_end >= logical_end {
            break;
        }
    }
    // Each run's value is visited once (borrowed where possible) and repeated over its rows.
    let mut r = 0usize;
    visit_str_values_inner(run.values().as_ref(), mode, &mut |v| {
        for _ in 0..spans.get(r).copied().unwrap_or(0) {
            f(v.clone());
        }
        r += 1;
    });
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::fs::File;
    use std::path::Path;

    use arrow_array::{Float64Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use lakediff_source::open_source;
    use parquet::arrow::ArrowWriter;

    use super::*;

    fn visited(array: &dyn Array, mode: CellText) -> Vec<Option<String>> {
        let mut out = Vec::new();
        visit_str_values(array, mode, |v| out.push(v.map(Cow::into_owned)));
        out
    }

    #[test]
    fn dictionary_and_run_end_strings_visit_like_plain_strings() {
        let logical = [
            Some("a"),
            Some(" "),
            None,
            Some("a"),
            Some("b"),
            Some("b"),
            None,
        ];
        let plain = StringArray::from(logical.to_vec());
        let dict: DictionaryArray<Int32Type> = logical.iter().copied().collect();
        // Run ends 2,3,4,6,7 over values [a, " ", null, a, b, null] -> a," ",null,a,b,b,null.
        let ree = RunArray::<Int16Type>::try_new(
            &arrow_array::Int16Array::from(vec![1, 2, 3, 4, 6, 7]),
            &StringArray::from(vec![Some("a"), Some(" "), None, Some("a"), Some("b"), None]),
        )
        .unwrap();
        // A valid key may point at a null dictionary value: still a null cell.
        let null_valued_dict = DictionaryArray::<Int32Type>::try_new(
            arrow_array::Int32Array::from(vec![
                Some(0),
                Some(1),
                None,
                Some(0),
                Some(2),
                Some(2),
                Some(1),
            ]),
            Arc::new(StringArray::from(vec![Some("a"), None, Some("b")])),
        )
        .unwrap();
        let null_valued_want: Vec<Option<String>> =
            [Some("a"), None, None, Some("a"), Some("b"), Some("b"), None]
                .iter()
                .map(|v| v.map(str::to_owned))
                .collect();
        // Non-string dictionary values take the owned path.
        let int_dict = DictionaryArray::<Int32Type>::try_new(
            arrow_array::Int32Array::from(vec![Some(1), None, Some(0)]),
            Arc::new(Int64Array::from(vec![7, 8])),
        )
        .unwrap();
        for mode in [CellText::Exact, CellText::Compact] {
            let want = visited(&plain, mode);
            assert_eq!(visited(&dict, mode), want);
            assert_eq!(visited(&ree, mode), want);
            // A sliced run-end array visits only its window.
            assert_eq!(visited(&ree.slice(2, 4), mode), want[2..6].to_vec());
            assert_eq!(visited(&null_valued_dict, mode), null_valued_want);
            assert_eq!(
                visited(&int_dict, mode),
                vec![Some("8".to_owned()), None, Some("7".to_owned())]
            );
        }
    }

    fn write_parquet(path: &Path, batch: &RecordBatch) {
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    #[tokio::test]
    async fn check_contract_rules_and_nan_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("events.parquet");
        let contract_path = dir.path().join("contract.toml");

        let schema = Arc::new(Schema::new(vec![
            Field::new("tenant", DataType::Utf8, false),
            Field::new("event_id", DataType::Int64, false),
            Field::new("amount", DataType::Float64, true),
            Field::new("status", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["t1", "t1", "t2", "t2"])),
                Arc::new(Int64Array::from(vec![1, 1, 2, 3])), // (t1, 1) duplicated!
                Arc::new(Float64Array::from(vec![
                    Some(10.0),
                    Some(f64::NAN), // NaN must fail min/max!
                    Some(-5.0),     // < 0.0 must fail min!
                    None,           // null must fail not_null!
                ])),
                Arc::new(StringArray::from(vec![
                    "paid",
                    "pending",
                    "bad_status",
                    "paid",
                ])),
            ],
        )
        .unwrap();
        write_parquet(&data_path, &batch);

        std::fs::write(
            &contract_path,
            r#"
[table]
row_count_min = 4
row_count_max = 10
max_null_rate = 0.05
composite_unique = [["tenant", "event_id"]]

[columns.amount]
not_null = true
min = 0.0
max = 100.0

[columns.status]
allowed_values = ["paid", "pending"]
regex = "^(paid|pending)$"
"#,
        )
        .unwrap();

        let src = open_source(data_path.to_str().unwrap()).await.unwrap();
        let report = check(
            src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();

        assert_eq!(report.outcome, ExitOutcome::Finding);
        let by_id: HashMap<(&str, Option<&str>), &RuleResult> = report
            .rules
            .iter()
            .map(|r| ((r.rule_id.as_str(), r.column.as_deref()), r))
            .collect();

        assert!(by_id[&("contract.row_count_min", None)].passed);
        assert!(by_id[&("contract.row_count_max", None)].passed);
        assert!(!by_id[&("contract.max_null_rate", None)].passed);
        assert!(!by_id[&("contract.composite_unique", Some("tenant,event_id"))].passed);
        assert_eq!(
            by_id[&("contract.composite_unique", Some("tenant,event_id"))].failed_count,
            1
        );
        assert!(!by_id[&("contract.not_null", Some("amount"))].passed);
        assert_eq!(
            by_id[&("contract.not_null", Some("amount"))].failed_count,
            1
        );
        assert!(!by_id[&("contract.min", Some("amount"))].passed);
        assert_eq!(by_id[&("contract.min", Some("amount"))].failed_count, 2); // NaN + -5.0
        assert!(!by_id[&("contract.max", Some("amount"))].passed);
        assert_eq!(by_id[&("contract.max", Some("amount"))].failed_count, 1); // NaN
        assert!(!by_id[&("contract.allowed_values", Some("status"))].passed);
        assert!(!by_id[&("contract.regex", Some("status"))].passed);
    }

    #[tokio::test]
    async fn test_unique_spill_1mib() {
        let dir = tempfile::tempdir().unwrap();
        let dup_path = dir.path().join("dup_100k.parquet");
        let uniq_path = dir.path().join("uniq_100k.parquet");
        let contract_path = dir.path().join("unique.toml");

        std::fs::write(
            &contract_path,
            "[columns.id]\nnot_null = true\nunique = true\n",
        )
        .unwrap();

        let n = 100_000i64;
        let mut dup_ids: Vec<i64> = (0..n).collect();
        dup_ids[99_999] = 0; // Distant duplicate across row 0 and row 99_999!

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let dup_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(dup_ids))],
        )
        .unwrap();
        write_parquet(&dup_path, &dup_batch);

        let uniq_ids: Vec<i64> = (0..n).collect();
        let uniq_batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(uniq_ids))]).unwrap();
        write_parquet(&uniq_path, &uniq_batch);

        let dup_src = open_source(dup_path.to_str().unwrap()).await.unwrap();
        let in_mem = check(
            dup_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path.clone()),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert!(!in_mem.unique_spill_triggered);
        assert_eq!(in_mem.outcome, ExitOutcome::Finding);

        let spilled = check(
            dup_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path.clone()),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::new(1024 * 1024)), // Forced 1 MiB budget!
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert!(spilled.unique_spill_triggered);
        assert_eq!(spilled.outcome, ExitOutcome::Finding);
        let in_mem_uniq = in_mem
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.unique")
            .unwrap();
        let spilled_uniq = spilled
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.unique")
            .unwrap();
        assert_eq!(in_mem_uniq.failed_count, 1);
        assert_eq!(spilled_uniq.failed_count, in_mem_uniq.failed_count);

        let uniq_src = open_source(uniq_path.to_str().unwrap()).await.unwrap();
        let uniq_spilled = check(
            uniq_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::new(1024 * 1024)),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert!(uniq_spilled.unique_spill_triggered);
        assert_eq!(uniq_spilled.outcome, ExitOutcome::Clean);
    }

    #[tokio::test]
    async fn save_profile_and_baseline_drift_detection() {
        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("base.parquet");
        let curr_path = dir.path().join("curr.parquet");
        let profile_path = dir.path().join("baseline.json");
        let contract_path = dir.path().join("drift.toml");

        let schema = Arc::new(Schema::new(vec![
            Field::new("amount", DataType::Float64, false),
            Field::new("cat", DataType::Utf8, false),
        ]));

        let base_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Float64Array::from(
                    (0..500).map(|i| f64::from(i) / 10.0).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    (0..500)
                        .map(|i| format!("c_{}", i % 10))
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        write_parquet(&base_path, &base_batch);

        // Shifted distribution (+25.0)
        let curr_batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Float64Array::from(
                    (0..500)
                        .map(|i| f64::from(i) / 10.0 + 25.0)
                        .collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    (0..500)
                        .map(|i| format!("c_{}", i % 10))
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        write_parquet(&curr_path, &curr_batch);

        std::fs::write(
            &contract_path,
            "[columns.amount]\nmax_psi = 0.2\nmax_w1_sigma = 0.5\n[columns.cat]\nmax_ndv_change_pct = 20.0\n",
        )
        .unwrap();

        let base_src = open_source(base_path.to_str().unwrap()).await.unwrap();
        let save_res = check(
            base_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: None,
                contract_object: None,
                baseline: None,
                save_profile: Some(profile_path.clone()),
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(save_res.outcome, ExitOutcome::Clean);
        assert!(profile_path.exists());

        let curr_src = open_source(curr_path.to_str().unwrap()).await.unwrap();
        let drift_res = check(
            curr_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path),
                contract_object: None,
                baseline: Some(BaselineInput::ProfileFile(profile_path)),
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(drift_res.outcome, ExitOutcome::Finding);
        assert_eq!(drift_res.drift["amount"].status, DriftStatus::Drifted);
        assert_eq!(drift_res.drift["cat"].status, DriftStatus::Ok);
    }

    #[tokio::test]
    async fn tier1_check_overlapping_unique_float_no_double_count() {
        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("overlap_unique.parquet");
        let contract_path = dir.path().join("contract.toml");

        let schema = Arc::new(Schema::new(vec![
            Field::new("u1", DataType::Int64, false),
            Field::new("u2", DataType::Float64, false),
        ]));
        let payload_nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(Float64Array::from(vec![
                    -0.0,
                    f64::NAN,
                    payload_nan,
                    1.5,
                    2.5,
                ])),
            ],
        )
        .unwrap();
        write_parquet(&data_path, &batch);

        std::fs::write(
            &contract_path,
            r#"
[table]
composite_unique = [["u1", "u2"]]

[columns.u1]
unique = true

[columns.u2]
unique = true
"#,
        )
        .unwrap();

        let src = open_source(data_path.to_str().unwrap()).await.unwrap();
        let report = check(
            src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();

        assert_eq!(report.canonicalized_float_count, 3);
    }

    #[tokio::test]
    async fn tier1_check_nested_and_dictionary_float_canonicalization() {
        use arrow_array::builder::{Float64Builder, ListBuilder, MapBuilder, StringBuilder};
        use arrow_array::{ArrayRef, Int32Array};
        use arrow_buffer::NullBuffer;
        use arrow_schema::{Field, Fields};

        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("nested_floats.parquet");
        let contract_path = dir.path().join("contract.toml");

        // Row 0: List [-0.0, NaN], Dict -> -0.0
        // Row 1: List [1.0],       Dict -> NaN
        let mut list_builder = ListBuilder::new(Float64Builder::new());
        list_builder.values().append_value(-0.0);
        list_builder.values().append_value(f64::NAN);
        list_builder.append(true);
        list_builder.values().append_value(1.0);
        list_builder.append(true);
        let lf: ArrayRef = Arc::new(list_builder.finish());

        let dict_vals = Arc::new(Float64Array::from(vec![-0.0, f64::NAN]));
        let dict_keys = Int32Array::from(vec![0, 1]);
        let df: ArrayRef = Arc::new(DictionaryArray::new(dict_keys, dict_vals));

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("lf", lf.data_type().clone(), true),
            Field::new("df", df.data_type().clone(), true),
        ]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1, 2])), lf, df])
                .unwrap();
        write_parquet(&data_path, &batch);

        std::fs::write(&contract_path, "[table]\nmax_null_rate = 0.5\n").unwrap();

        let src = open_source(data_path.to_str().unwrap()).await.unwrap();
        let report = check(
            src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(report.canonicalized_float_count, 4);

        // Verify masked-out NULL Struct / Dictionary / List / Map / REE logical-row semantics directly:
        // 1) Struct with parent NULL masking underlying -0.0 and NaN in child Float64Array
        let child_f = Arc::new(Float64Array::from(vec![
            Some(-0.0),
            Some(f64::NAN),
            Some(-0.0),
        ])) as ArrayRef;
        let struct_arr = StructArray::new(
            Fields::from(vec![Field::new("f", DataType::Float64, true)]),
            vec![child_f],
            Some(NullBuffer::from(vec![false, true, false])), // only row 1 valid -> 1 canon
        );
        assert_eq!(count_canonicalized_floats(&struct_arr), 1);

        // 2) Dictionary with NULL key masking underlying -0.0, plus unused dictionary value NaN
        let d_vals = Arc::new(Float64Array::from(vec![-0.0, f64::NAN, 1.0]));
        let d_keys = Int32Array::from(vec![Some(0), None, Some(2), Some(0)]);
        let masked_dict = DictionaryArray::new(d_keys, d_vals);
        // Valid rows: idx 0 (-0.0 -> 1), idx 2 (1.0 -> 0), idx 0 (-0.0 -> 1) => 2 (row 1 is NULL, dict idx 1 unreferenced)
        assert_eq!(count_canonicalized_floats(&masked_dict), 2);

        // 3) RunEndEncoded<Int32, Float64> sliced with offset=1, len=3
        let re_ends = Int32Array::from(vec![2, 4, 5]);
        let re_vals = Float64Array::from(vec![-0.0, 2.0, f64::NAN]);
        let ree = RunArray::try_new(&re_ends, &re_vals).unwrap();
        let sliced_ree = ree.slice(1, 3); // logical values: [-0.0, 2.0, 2.0] => 1
        assert_eq!(count_canonicalized_floats(&sliced_ree), 1);

        // 4) Map<Utf8, Float64> with a NULL map row masking -0.0
        let mut map_builder = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
        map_builder.keys().append_value("a");
        map_builder.values().append_value(-0.0);
        map_builder.append(true).unwrap();
        map_builder.keys().append_value("b");
        map_builder.values().append_value(f64::NAN);
        map_builder.append(false).unwrap(); // NULL map row!
        let map_arr = map_builder.finish();
        assert_eq!(count_canonicalized_floats(&map_arr), 1);

        // 5) FixedSizeList<Float64>(2) with NULL row masking [-0.0, NaN]
        let fsl_vals = Arc::new(Float64Array::from(vec![-0.0, f64::NAN, 1.0, -0.0])) as ArrayRef;
        let fsl = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float64, true)),
            2,
            fsl_vals,
            Some(NullBuffer::from(vec![false, true])),
        );
        assert_eq!(count_canonicalized_floats(&fsl), 1);

        // 6) LargeList<Float64>
        let mut ll_builder = arrow_array::builder::LargeListBuilder::new(Float64Builder::new());
        ll_builder.values().append_value(-0.0);
        ll_builder.append(false); // NULL row!
        ll_builder.values().append_value(f64::NAN);
        ll_builder.append(true);
        let ll = ll_builder.finish();
        assert_eq!(count_canonicalized_floats(&ll), 1);
    }

    #[tokio::test]
    async fn check_formats_decimal_and_binary_values_for_rules_and_ndv() {
        use arrow_array::{BinaryArray, Decimal128Array};

        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("dec_bin.parquet");
        let contract_path = dir.path().join("contract.toml");
        let profile_path = dir.path().join("profile.json");

        let schema = Arc::new(Schema::new(vec![
            Field::new("amt", DataType::Decimal128(10, 2), false),
            Field::new("bin", DataType::Binary, false),
        ]));
        let dec = Decimal128Array::from(vec![1234, 9999, 1234, 9999])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let bin = BinaryArray::from(vec![
            b"alpha".as_slice(),
            b"beta".as_slice(),
            b"gamma".as_slice(),
            b"delta".as_slice(),
        ]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(dec), Arc::new(bin)]).unwrap();
        write_parquet(&data_path, &batch);

        std::fs::write(
            &contract_path,
            r#"
[columns.amt]
allowed_values = ["12.34"]
regex = "^12\\.34$"

[columns.bin]
regex = "^Binary$"
"#,
        )
        .unwrap();

        let src = open_source(data_path.to_str().unwrap()).await.unwrap();
        let report = check(
            src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path),
                contract_object: None,
                baseline: None,
                save_profile: Some(profile_path.clone()),
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();

        assert_eq!(report.outcome, ExitOutcome::Finding);
        let amt_allowed = report
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.allowed_values" && r.column.as_deref() == Some("amt"))
            .unwrap();
        assert!(!amt_allowed.passed);
        assert_eq!(amt_allowed.failed_count, 2);

        let amt_regex = report
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.regex" && r.column.as_deref() == Some("amt"))
            .unwrap();
        assert!(!amt_regex.passed);
        assert_eq!(amt_regex.failed_count, 2);

        let bin_regex = report
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.regex" && r.column.as_deref() == Some("bin"))
            .unwrap();
        assert!(!bin_regex.passed);
        assert_eq!(bin_regex.failed_count, 4);

        let prof_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&profile_path).unwrap()).unwrap();
        let ndv = prof_json["columns"]["bin"]["ndv_estimate"]
            .as_f64()
            .unwrap();
        assert!((ndv - 4.0).abs() <= 0.6, "expected NDV ~ 4.0, got {ndv}");
    }

    #[test]
    fn tier0_unique_precheck_skips_when_inlined_or_unindexed_rows_present() {
        use lakediff_source::{ColumnStatsMeta, FileMeta, RowGroupMeta, StatsStatus};

        let constant_col = ColumnStatsMeta {
            name: "id".to_owned(),
            arrow_type: "Int64".to_owned(),
            null_count: Some(0),
            distinct_count: None,
            nan_count: None,
            min_display: Some("1".to_owned()),
            max_display: Some("1".to_owned()),
            min_f64: Some(1.0),
            max_f64: Some(1.0),
            min_is_exact: true,
            max_is_exact: true,
            status: StatsStatus::Exact,
            has_bloom_filter: false,
            has_column_index: false,
            has_offset_index: false,
            is_sorted_asc: false,
            compressed_bytes: 0,
        };

        let parquet_file = FileMeta {
            path: "part-0.parquet".to_owned(),
            num_rows: 1,
            num_row_groups: 1,
            file_size_bytes: Some(128),
            row_groups: vec![RowGroupMeta {
                index: 0,
                num_rows: 1,
                total_byte_size: 128,
                compressed_size: 128,
                columns: vec![constant_col],
            }],
            max_estimated_page_bytes: 0,
            max_estimated_page_column: None,
        };
        let inlined_file = FileMeta {
            path: "inlined://ducklake_inlined_data_1_1".to_owned(),
            num_rows: 1,
            num_row_groups: 1,
            file_size_bytes: None,
            row_groups: Vec::new(),
            max_estimated_page_bytes: 0,
            max_estimated_page_column: None,
        };

        let mixed_meta = TableSnapshotMeta {
            uri: "ducklake:sqlite:test.sqlite".to_owned(),
            schema_fields: vec![("id".to_owned(), "Int64".to_owned())],
            arrow_schema: None,
            total_rows: 2,
            total_files: 2,
            files: vec![parquet_file.clone(), inlined_file],
            max_rg_uncompressed_bytes: 0,
            est_row_bytes: 0,
            ..Default::default()
        };
        assert_eq!(tier0_unique_precheck(&mixed_meta, "id"), None);

        // Two identical single-row Parquet files (no unindexed rows) still short-circuit.
        let dup_meta = TableSnapshotMeta {
            uri: "ducklake:sqlite:test.sqlite".to_owned(),
            schema_fields: vec![("id".to_owned(), "Int64".to_owned())],
            arrow_schema: None,
            total_rows: 2,
            total_files: 2,
            files: vec![parquet_file.clone(), parquet_file],
            max_rg_uncompressed_bytes: 0,
            est_row_bytes: 0,
            ..Default::default()
        };
        assert_eq!(tier0_unique_precheck(&dup_meta, "id"), Some(1));
    }

    #[tokio::test]
    async fn r5_b1_zero_row_parquet_save_profile_and_strict_schema_mode() {
        let dir = tempfile::tempdir().unwrap();
        let zero_path = dir.path().join("zero.parquet");
        let nonzero_path = dir.path().join("nonzero.parquet");
        let diff_path = dir.path().join("diff_schema.parquet");
        let prof_path = dir.path().join("zero_profile.json");
        let strict_contract = dir.path().join("strict.toml");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Float64, true),
            Field::new("tag", DataType::Utf8, false),
        ]));
        let empty_batch = RecordBatch::new_empty(Arc::clone(&schema));
        write_parquet(&zero_path, &empty_batch);

        let nonzero_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..20_i64)),
                Arc::new(Float64Array::from_iter_values((0..20).map(f64::from))),
                Arc::new(StringArray::from_iter_values(
                    (0..20).map(|i| format!("t_{}", i % 4)),
                )),
            ],
        )
        .unwrap();
        write_parquet(&nonzero_path, &nonzero_batch);

        let diff_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Float64, true),
            Field::new("extra", DataType::Utf8, false),
        ]));
        let diff_batch = RecordBatch::try_new(
            diff_schema,
            vec![
                Arc::new(Int64Array::from_iter_values(0..10_i64)),
                Arc::new(Float64Array::from_iter_values((0..10).map(f64::from))),
                Arc::new(StringArray::from_iter_values((0..10).map(|_| "x"))),
            ],
        )
        .unwrap();
        write_parquet(&diff_path, &diff_batch);

        std::fs::write(&strict_contract, "[table]\nschema_mode = \"strict\"\n").unwrap();

        let zero_src = open_source(zero_path.to_str().unwrap()).await.unwrap();
        let nonzero_src = open_source(nonzero_path.to_str().unwrap()).await.unwrap();
        let diff_src = open_source(diff_path.to_str().unwrap()).await.unwrap();

        // 1. --save-profile on 0-row Parquet must emit all schema columns with correct kinds.
        let save_rep = check(
            zero_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: None,
                contract_object: None,
                baseline: None,
                save_profile: Some(prof_path.clone()),
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(save_rep.outcome, ExitOutcome::Clean);
        let saved: TableProfile =
            serde_json::from_str(&std::fs::read_to_string(&prof_path).unwrap()).unwrap();
        assert_eq!(saved.row_count, 0);
        assert_eq!(saved.columns.len(), 3);
        assert!(matches!(saved.columns["id"], ColumnProfile::Numeric(_)));
        assert!(matches!(saved.columns["v"], ColumnProfile::Numeric(_)));
        assert!(matches!(
            saved.columns["tag"],
            ColumnProfile::Categorical(_)
        ));

        // 2. 0-row baseline (Source and ProfileFile) vs non-empty current with identical schema + strict.
        for baseline in [
            BaselineInput::Source(open_source(zero_path.to_str().unwrap()).await.unwrap()),
            BaselineInput::ProfileFile(prof_path.clone()),
        ] {
            let rep = check(
                nonzero_src.as_ref(),
                &CheckOptions {
                    as_of: None,
                    precomputed_duplicates: None,
                    contract_path: Some(strict_contract.clone()),
                    contract_object: None,
                    baseline: Some(baseline),
                    save_profile: None,
                    budget: Arc::new(MemoryBudget::default()),
                    vector_columns: Vec::new(),
                },
            )
            .await
            .unwrap();
            assert_eq!(rep.outcome, ExitOutcome::Clean);
            let schema_rule = rep
                .rules
                .iter()
                .find(|r| r.rule_id == "contract.schema_mode")
                .unwrap();
            assert!(schema_rule.passed, "{}", schema_rule.message);
            assert_eq!(schema_rule.failed_count, 0);
            assert_eq!(rep.drift["id"].status, DriftStatus::Unknown);
            assert_eq!(rep.drift["v"].status, DriftStatus::Unknown);
            assert_eq!(rep.drift["tag"].status, DriftStatus::Ok);
            assert!(rep.drift["tag"].ndv_change_pct.is_none());
        }

        // 3. Non-empty baseline vs 0-row current with identical schema + strict.
        let rev_rep = check(
            zero_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(strict_contract.clone()),
                contract_object: None,
                baseline: Some(BaselineInput::Source(
                    open_source(nonzero_path.to_str().unwrap()).await.unwrap(),
                )),
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(rev_rep.outcome, ExitOutcome::Clean);
        let rev_rule = rev_rep
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.schema_mode")
            .unwrap();
        assert!(rev_rule.passed, "{}", rev_rule.message);
        assert_eq!(rev_rule.failed_count, 0);
        assert_eq!(rev_rep.drift["id"].status, DriftStatus::Unknown);
        assert_eq!(rev_rep.drift["v"].status, DriftStatus::Unknown);
        assert_eq!(rev_rep.drift["tag"].status, DriftStatus::Ok);
        assert_eq!(rev_rep.drift["tag"].ndv_change_pct, Some(100.0));

        // 4. 0-row baseline vs different-schema current with strict must still fail (ExitOutcome::Finding).
        let diff_rep = check(
            diff_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(strict_contract.clone()),
                contract_object: None,
                baseline: Some(BaselineInput::Source(
                    open_source(zero_path.to_str().unwrap()).await.unwrap(),
                )),
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(diff_rep.outcome, ExitOutcome::Finding);
        let diff_rule = diff_rep
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.schema_mode")
            .unwrap();
        assert!(!diff_rule.passed);
        assert_eq!(diff_rule.failed_count, 2);

        // 5. Different-schema baseline vs 0-row current with strict must also fail.
        let diff_rev_rep = check(
            zero_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(strict_contract),
                contract_object: None,
                baseline: Some(BaselineInput::Source(
                    open_source(diff_path.to_str().unwrap()).await.unwrap(),
                )),
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(diff_rev_rep.outcome, ExitOutcome::Finding);
        let diff_rev_rule = diff_rev_rep
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.schema_mode")
            .unwrap();
        assert!(!diff_rev_rule.passed);
        assert_eq!(diff_rev_rule.failed_count, 2);
    }

    #[test]
    fn tier0_unique_precheck_requires_exact_stats_status() {
        use lakediff_source::{ColumnStatsMeta, FileMeta, RowGroupMeta};

        let mk_meta = |status: StatsStatus| TableSnapshotMeta {
            uri: "mem://test".to_owned(),
            schema_fields: vec![("id".to_owned(), "Int64".to_owned())],
            arrow_schema: None,
            total_rows: 10,
            total_files: 1,
            max_rg_uncompressed_bytes: 0,
            est_row_bytes: 8,
            files: vec![FileMeta {
                path: "p0.parquet".to_owned(),
                num_rows: 10,
                num_row_groups: 1,
                file_size_bytes: Some(128),
                max_estimated_page_bytes: 0,
                max_estimated_page_column: None,
                row_groups: vec![RowGroupMeta {
                    index: 0,
                    num_rows: 10,
                    total_byte_size: 80,
                    compressed_size: 80,
                    columns: vec![ColumnStatsMeta {
                        name: "id".to_owned(),
                        arrow_type: "Int64".to_owned(),
                        null_count: Some(0),
                        distinct_count: None,
                        nan_count: Some(0),
                        min_display: Some("42".to_owned()),
                        max_display: Some("42".to_owned()),
                        min_f64: Some(42.0),
                        max_f64: Some(42.0),
                        min_is_exact: true,
                        max_is_exact: true,
                        status,
                        has_bloom_filter: false,
                        has_column_index: false,
                        has_offset_index: false,
                        is_sorted_asc: false,
                        compressed_bytes: 0,
                    }],
                }],
            }],
            ..Default::default()
        };

        assert_eq!(
            tier0_unique_precheck(&mk_meta(StatsStatus::Exact), "id"),
            Some(9)
        );
        for non_exact in [
            StatsStatus::Truncated,
            StatsStatus::Unknown,
            StatsStatus::NanContaminated,
        ] {
            assert_eq!(
                tier0_unique_precheck(&mk_meta(non_exact), "id"),
                None,
                "expected None for {non_exact:?}"
            );
        }
    }

    #[test]
    fn column_profiler_handles_binary_arrays_without_hex_allocation() {
        let bin = BinaryArray::from(vec![Some(b"\x01\x02".as_slice()), None]);
        let lbin = LargeBinaryArray::from(vec![Some(b"\x03\x04".as_slice()), None]);
        let vbin = BinaryViewArray::from(vec![Some(b"\x05\x06".as_slice()), None]);
        let fbin =
            FixedSizeBinaryArray::try_from_iter(vec![b"\x07\x08".as_slice()].into_iter()).unwrap();

        for (dt, arr) in [
            (DataType::Binary, &bin as &dyn Array),
            (DataType::LargeBinary, &lbin as &dyn Array),
            (DataType::BinaryView, &vbin as &dyn Array),
            (DataType::FixedSizeBinary(2), &fbin as &dyn Array),
        ] {
            let mut prof = ColumnProfiler::for_data_type(&dt);
            prof.update_array(arr);
            let ColumnProfile::Categorical(cat) = prof.to_profile() else {
                panic!("expected categorical profile for {dt:?}");
            };
            assert!(cat.ndv_estimate >= 1.0);
        }
    }

    #[tokio::test]
    async fn column_max_null_rate_and_exclusive_bounds_and_odcs_object() {
        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("data.parquet");
        let contract_toml = dir.path().join("contract.toml");
        let odcs_yaml = dir.path().join("odcs.yaml");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(Float64Array::from(vec![
                    Some(0.0),
                    Some(5.0),
                    Some(10.0),
                    None,
                ])),
            ],
        )
        .unwrap();
        let file = File::create(&data_path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        std::fs::write(
            &contract_toml,
            r#"
[columns.score]
max_null_rate = 0.1
exclusive_min = 0.0
exclusive_max = 10.0
"#,
        )
        .unwrap();

        let src = open_source(data_path.to_str().unwrap()).await.unwrap();
        let report = check(
            src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_toml),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();

        assert_eq!(report.outcome, ExitOutcome::Finding);
        let null_rule = report
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.max_null_rate" && r.column.as_deref() == Some("score"))
            .unwrap();
        assert!(!null_rule.passed);
        assert_eq!(null_rule.failed_count, 1);

        let ex_min_rule = report
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.exclusive_min" && r.column.as_deref() == Some("score"))
            .unwrap();
        assert!(!ex_min_rule.passed);
        assert_eq!(ex_min_rule.failed_count, 1);

        let ex_max_rule = report
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.exclusive_max" && r.column.as_deref() == Some("score"))
            .unwrap();
        assert!(!ex_max_rule.passed);
        assert_eq!(ex_max_rule.failed_count, 1);

        std::fs::write(
            &odcs_yaml,
            r#"
apiVersion: v3.2.0
kind: DataContract
schema:
  - name: users
    properties:
      - name: id
        required: true
  - name: scores
    properties:
      - name: score
        logicalTypeOptions:
          exclusiveMinimum: -1.0
          exclusiveMaximum: 11.0
          customUnsupportedKey: true
"#,
        )
        .unwrap();

        let odcs_report = check(
            src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(odcs_yaml),
                contract_object: Some("scores".to_owned()),
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(odcs_report.outcome, ExitOutcome::Clean);
        assert!(
            odcs_report
                .findings
                .iter()
                .any(|f| f.rule_id == "odcs_unsupported" && f.severity == Severity::Warning)
        );
    }

    #[tokio::test]
    async fn tier1_check_vector_sw2_and_stitching_drift() {
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};

        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("vec_base.parquet");
        let curr_path = dir.path().join("vec_curr.parquet");

        let make_batch = |shift: f32, flip_stitch: bool| {
            let mut list_builder = FixedSizeListBuilder::new(Float32Builder::new(), 4);
            let mut bin_vals: Vec<Vec<u8>> = Vec::with_capacity(64);
            let mut cats: Vec<&str> = Vec::with_capacity(64);

            for i in 0..64 {
                let is_a = i % 2 == 0;
                let base_v = if is_a { 1.0_f32 } else { -1.0_f32 };
                let v = [
                    base_v + shift,
                    base_v * 0.5 + shift,
                    -base_v * 0.25,
                    (i as f32) * 0.01,
                ];
                for &x in &v {
                    list_builder.values().append_value(x);
                }
                list_builder.append(true);

                let mut bytes = Vec::with_capacity(16);
                for &x in &v {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                bin_vals.push(bytes);

                let cat = if flip_stitch {
                    if is_a { "b" } else { "a" }
                } else if is_a {
                    "a"
                } else {
                    "b"
                };
                cats.push(cat);
            }

            let list_arr = Arc::new(list_builder.finish());
            let bin_refs: Vec<&[u8]> = bin_vals.iter().map(Vec::as_slice).collect();
            let bin_arr = Arc::new(BinaryArray::from_vec(bin_refs));
            let cat_arr = Arc::new(StringArray::from(cats));

            let schema = Arc::new(Schema::new(vec![
                Field::new(
                    "emb_list",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        4,
                    ),
                    false,
                ),
                Field::new("emb_bin", DataType::Binary, false),
                Field::new("label", DataType::Utf8, false),
            ]));
            RecordBatch::try_new(schema, vec![list_arr, bin_arr, cat_arr]).unwrap()
        };

        write_parquet(&base_path, &make_batch(0.0, false));
        write_parquet(&curr_path, &make_batch(2.0, true));

        let base_src = open_source(base_path.to_str().unwrap()).await.unwrap();
        let vec_specs = vec![VectorSpec::parse("emb_bin:f32le").unwrap()];

        let curr_src = open_source(curr_path.to_str().unwrap()).await.unwrap();
        let drift_rep = check(
            curr_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: None,
                contract_object: None,
                baseline: Some(BaselineInput::Source(base_src)),
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: vec_specs,
            },
        )
        .await
        .unwrap();

        assert_eq!(drift_rep.vector_drift.len(), 2);
        for vd in &drift_rep.vector_drift {
            assert_eq!(vd.status, DriftStatus::Ok);
            assert_eq!(vd.dim, Some(4));
            assert_eq!(vd.dim_mismatch_rows, 0);
            let sw2 = vd.sw2.as_ref().expect("sw2 report");
            assert!(
                sw2.estimate > 0.5,
                "expected non-zero SW2 drift, got {}",
                sw2.estimate
            );
        }
        assert_eq!(drift_rep.stitching_drift.len(), 2);
        for sd in &drift_rep.stitching_drift {
            assert_eq!(sd.status, StitchingStatus::Ok);
            assert!(
                sd.cjsd_bits > 0.1,
                "expected cJSD > 0.1, got {}",
                sd.cjsd_bits
            );
        }
    }

    #[tokio::test]
    async fn tier1_check_vector_dim_mismatch_and_stitching_unknown_surface_findings() {
        use arrow_array::builder::{Float32Builder, ListBuilder};

        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("vec_base_small.parquet");
        let curr_path = dir.path().join("vec_curr_mismatch.parquet");

        let build_list_batch = |dims: &[usize]| {
            let mut builder = ListBuilder::new(Float32Builder::new());
            let mut cats = Vec::with_capacity(dims.len());
            for (i, &d) in dims.iter().enumerate() {
                for j in 0..d {
                    builder.values().append_value((i + j) as f32);
                }
                builder.append(true);
                cats.push(if i % 2 == 0 { "x" } else { "y" });
            }
            let schema = Arc::new(Schema::new(vec![
                Field::new(
                    "emb",
                    DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                    false,
                ),
                Field::new("cat", DataType::Utf8, false),
            ]));
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(builder.finish()),
                    Arc::new(StringArray::from(cats)),
                ],
            )
            .unwrap()
        };

        write_parquet(&base_path, &build_list_batch(&[4, 4, 4, 4]));
        write_parquet(&curr_path, &build_list_batch(&[4, 4, 3, 4]));

        let base_src = open_source(base_path.to_str().unwrap()).await.unwrap();
        let curr_src = open_source(curr_path.to_str().unwrap()).await.unwrap();
        let rep = check(
            curr_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: None,
                contract_object: None,
                baseline: Some(BaselineInput::Source(base_src)),
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();

        assert_eq!(rep.vector_drift.len(), 1);
        assert_eq!(rep.vector_drift[0].status, DriftStatus::Unknown);
        assert_eq!(rep.vector_drift[0].dim_mismatch_rows, 1);
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "vector_drift.unknown" && f.severity == Severity::Warning)
        );

        assert_eq!(rep.stitching_drift.len(), 1);
        assert_eq!(rep.stitching_drift[0].status, StitchingStatus::Unknown);
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "stitching_drift.unknown" && f.severity == Severity::Warning)
        );
    }

    #[tokio::test]
    async fn tier1_check_all_nan_vector_emits_unknown_and_warning() {
        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("vec_finite_base.parquet");
        let curr_path = dir.path().join("vec_all_nan_curr.parquet");

        let build_fsl_batch = |all_nan: bool| {
            let n = 32usize;
            let dim = 4usize;
            let mut flat = Vec::with_capacity(n * dim);
            for i in 0..n {
                for d in 0..dim {
                    if all_nan {
                        flat.push(f32::NAN);
                    } else {
                        flat.push(((i * dim + d) as f32) * 0.1 + 1.0);
                    }
                }
            }
            let values = Arc::new(Float32Array::from(flat));
            let item_field = Arc::new(Field::new("item", DataType::Float32, true));
            let fsl = FixedSizeListArray::try_new(item_field, dim as i32, values, None).unwrap();
            let schema = Arc::new(Schema::new(vec![Field::new(
                "emb",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                false,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(fsl)]).unwrap()
        };

        write_parquet(&base_path, &build_fsl_batch(false));
        write_parquet(&curr_path, &build_fsl_batch(true));

        let base_src = open_source(base_path.to_str().unwrap()).await.unwrap();
        let curr_src = open_source(curr_path.to_str().unwrap()).await.unwrap();
        let rep = check(
            curr_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: None,
                contract_object: None,
                baseline: Some(BaselineInput::Source(base_src)),
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();

        assert_eq!(rep.vector_drift.len(), 1);
        let vd = &rep.vector_drift[0];
        assert_ne!(vd.status, DriftStatus::Ok);
        assert_eq!(vd.status, DriftStatus::Unknown);
        assert!(vd.sw2.is_none());
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "vector_drift.unknown" && f.severity == Severity::Warning)
        );
    }

    #[tokio::test]
    async fn tier1_check_stitching_overflow_emits_unknown_and_warning() {
        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("stitch_base.parquet");
        let curr_path = dir.path().join("stitch_overflow_curr.parquet");

        let build_batch = |distinct_cats: usize, rows: usize| {
            let dim = 4usize;
            let mut flat = Vec::with_capacity(rows * dim);
            let mut cats = Vec::with_capacity(rows);
            for i in 0..rows {
                for d in 0..dim {
                    flat.push(((i + d) as f32) * 0.01);
                }
                cats.push(format!("cat_{}", i % distinct_cats));
            }
            let values = Arc::new(Float32Array::from(flat));
            let item_field = Arc::new(Field::new("item", DataType::Float32, true));
            let fsl = FixedSizeListArray::try_new(item_field, dim as i32, values, None).unwrap();
            let cat_refs: Vec<&str> = cats.iter().map(String::as_str).collect();
            let schema = Arc::new(Schema::new(vec![
                Field::new(
                    "emb",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        4,
                    ),
                    false,
                ),
                Field::new("cat", DataType::Utf8, false),
            ]));
            RecordBatch::try_new(
                schema,
                vec![Arc::new(fsl), Arc::new(StringArray::from(cat_refs))],
            )
            .unwrap()
        };

        write_parquet(&base_path, &build_batch(4, 300));
        write_parquet(&curr_path, &build_batch(300, 300));

        let base_src = open_source(base_path.to_str().unwrap()).await.unwrap();
        let curr_src = open_source(curr_path.to_str().unwrap()).await.unwrap();
        let rep = check(
            curr_src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: None,
                contract_object: None,
                baseline: Some(BaselineInput::Source(base_src)),
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();

        assert_eq!(rep.stitching_drift.len(), 1);
        assert_eq!(rep.stitching_drift[0].status, StitchingStatus::Unknown);
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "stitching_drift.unknown" && f.severity == Severity::Warning)
        );
    }

    #[tokio::test]
    async fn forbid_blank_and_forbid_values_rules() {
        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("strings.parquet");
        let contract_path = dir.path().join("contract.toml");

        let schema = Arc::new(Schema::new(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("code", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![
                    Some("ok"),
                    Some(""),
                    Some("   "),
                    None,
                ])),
                Arc::new(StringArray::from(vec![
                    Some("100"),
                    Some("-999"),
                    Some("UNKNOWN"),
                    None,
                ])),
            ],
        )
        .unwrap();
        write_parquet(&data_path, &batch);

        std::fs::write(
            &contract_path,
            r#"
[columns.name]
forbid_blank = true

[columns.code]
forbid_values = ["-999", "UNKNOWN"]
"#,
        )
        .unwrap();

        let src = open_source(data_path.to_str().unwrap()).await.unwrap();
        let report = check(
            src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();

        assert_eq!(report.outcome, ExitOutcome::Finding);
        let by_id: HashMap<(&str, Option<&str>), &RuleResult> = report
            .rules
            .iter()
            .map(|r| ((r.rule_id.as_str(), r.column.as_deref()), r))
            .collect();

        let blank_rule = by_id[&("contract.forbid_blank", Some("name"))];
        assert!(!blank_rule.passed);
        assert_eq!(blank_rule.failed_count, 2);

        let forbid_rule = by_id[&("contract.forbid_values", Some("code"))];
        assert!(!forbid_rule.passed);
        assert_eq!(forbid_rule.failed_count, 2);
    }

    #[tokio::test]
    async fn null_requires_non_null_passes_fails_and_missing_companion() {
        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("data.parquet");
        let pass_contract = dir.path().join("pass.toml");
        let fail_contract = dir.path().join("fail.toml");
        let missing_contract = dir.path().join("missing.toml");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("alt_id", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1), None, None, None])),
                Arc::new(StringArray::from(vec![None, Some("ok"), None, Some("   ")])),
            ],
        )
        .unwrap();
        write_parquet(&data_path, &batch);

        // Passing table where null id always has non-blank alt_id
        let pass_data_path = dir.path().join("pass_data.parquet");
        let pass_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("alt_id", DataType::Utf8, true),
        ]));
        let pass_batch = RecordBatch::try_new(
            pass_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1), None])),
                Arc::new(StringArray::from(vec![None, Some("ok")])),
            ],
        )
        .unwrap();
        write_parquet(&pass_data_path, &pass_batch);

        std::fs::write(
            &pass_contract,
            "[columns.id]\nnull_requires_non_null = \"alt_id\"\n",
        )
        .unwrap();
        let src_pass = open_source(pass_data_path.to_str().unwrap()).await.unwrap();
        let report_pass = check(
            src_pass.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(pass_contract),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(report_pass.outcome, ExitOutcome::Clean);
        let nr_pass = report_pass
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.null_requires_non_null")
            .unwrap();
        assert!(nr_pass.passed);
        assert_eq!(nr_pass.failed_count, 0);

        std::fs::write(
            &fail_contract,
            "[columns.id]\nnull_requires_non_null = \"alt_id\"\n",
        )
        .unwrap();
        let src_fail = open_source(data_path.to_str().unwrap()).await.unwrap();
        let report_fail = check(
            src_fail.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(fail_contract),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(report_fail.outcome, ExitOutcome::Finding);
        let nr_fail = report_fail
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.null_requires_non_null")
            .unwrap();
        assert!(!nr_fail.passed);
        assert_eq!(nr_fail.failed_count, 2); // null+null and null+"   "

        std::fs::write(
            &missing_contract,
            "[columns.id]\nnull_requires_non_null = \"nonexistent\"\n",
        )
        .unwrap();
        let report_missing = check(
            src_fail.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(missing_contract),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(report_missing.outcome, ExitOutcome::Finding);
        assert!(report_missing.rules.iter().any(|r| {
            r.rule_id == "contract.missing_column"
                && r.column.as_deref() == Some("nonexistent")
                && !r.passed
        }));
    }

    #[tokio::test]
    async fn exact_numeric_bounds_int64_uint64_decimal128_and_nan() {
        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("exact.parquet");
        let contract_path = dir.path().join("exact.toml");

        let schema = Arc::new(Schema::new(vec![
            Field::new("i64_col", DataType::Int64, false),
            Field::new("u64_col", DataType::UInt64, false),
            Field::new("dec_col", DataType::Decimal128(38, 18), false),
            Field::new("f64_col", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![
                    9_007_199_254_740_992_i64,
                    9_007_199_254_740_993_i64,
                    9_007_199_254_740_993_i64,
                ])),
                Arc::new(arrow_array::UInt64Array::from(vec![
                    9_007_199_254_740_992_u64,
                    9_007_199_254_740_993_u64,
                    9_007_199_254_740_992_u64,
                ])),
                Arc::new(
                    Decimal128Array::from(vec![-1_i128, 0_i128, 1_i128])
                        .with_precision_and_scale(38, 18)
                        .unwrap(),
                ),
                Arc::new(Float64Array::from(vec![1.0, f64::NAN, 2.0])),
            ],
        )
        .unwrap();
        write_parquet(&data_path, &batch);

        std::fs::write(
            &contract_path,
            r#"
[columns.i64_col]
min = 9007199254740993

[columns.u64_col]
max = 9007199254740992

[columns.dec_col]
exclusive_min = 0.0
max = "0.000000000000000001"

[columns.f64_col]
min = 0.0
"#,
        )
        .unwrap();

        let src = open_source(data_path.to_str().unwrap()).await.unwrap();
        let report = check(
            src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();

        let by_id: HashMap<(&str, Option<&str>), &RuleResult> = report
            .rules
            .iter()
            .map(|r| ((r.rule_id.as_str(), r.column.as_deref()), r))
            .collect();

        assert_eq!(by_id[&("contract.min", Some("i64_col"))].failed_count, 1);
        assert_eq!(by_id[&("contract.max", Some("u64_col"))].failed_count, 1);
        assert_eq!(
            by_id[&("contract.exclusive_min", Some("dec_col"))].failed_count,
            2
        );
        assert!(by_id[&("contract.max", Some("dec_col"))].passed);
        assert_eq!(by_id[&("contract.min", Some("f64_col"))].failed_count, 1);
    }
    #[test]
    fn top_n_orders_by_count_desc_then_hash_asc_and_is_bounded() {
        let mut top = TopN::new(3);
        for (hash, count) in [(9u128, 2u64), (1, 5), (4, 5), (2, 2), (7, 9), (3, 2)] {
            top.offer(hash, count);
        }
        assert_eq!(top.into_sorted(), vec![(7, 9), (1, 5), (4, 5)]);
        let mut none = TopN::new(0);
        none.offer(1, 10);
        assert!(none.into_sorted().is_empty());
    }

    #[test]
    fn dup_acc_counts_excess_participating_and_distinct() {
        let mut acc = DupAcc::new(2);
        acc.scan_sorted(&[1, 2, 2, 2, 3, 3, 4]);
        let s = acc.into_summary(false);
        assert_eq!((s.excess, s.participating, s.distinct), (3, 5, 2));
        assert_eq!(s.top, vec![(2, 3), (3, 2)]);
    }

    #[test]
    fn tracker_summary_is_identical_in_memory_and_spilled() {
        let mut hashes: Vec<u128> = (0..60_000u128)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .collect();
        // duplicates: h0 x3, h1 x2
        hashes.extend([hashes[0], hashes[0], hashes[1]]);
        let run = |budget: Arc<MemoryBudget>| {
            let mut t = UniqueTracker::new(budget, Some(hashes.len() as u64));
            for chunk in hashes.chunks(4096) {
                t.push_hashes(chunk).unwrap();
            }
            t.finish(10).unwrap()
        };
        let in_mem = run(Arc::new(MemoryBudget::default()));
        let spilled = run(Arc::new(MemoryBudget::new(1024 * 1024)));
        assert!(!in_mem.spilled);
        assert!(spilled.spilled);
        assert_eq!(
            (in_mem.excess, in_mem.participating, in_mem.distinct),
            (3, 5, 2)
        );
        assert_eq!(in_mem.top, spilled.top);
        assert_eq!(
            (in_mem.excess, in_mem.participating, in_mem.distinct),
            (spilled.excess, spilled.participating, spilled.distinct)
        );
        assert_eq!(in_mem.top, vec![(hashes[0], 3), (hashes[1], 2)]);
    }

    #[test]
    fn precomputed_reuse_requires_same_column_set_and_row_count() {
        let p = PrecomputedDuplicates {
            key_columns: vec!["b".to_owned(), "a".to_owned()],
            total_rows: 10,
            duplicate_pk_rows: 1,
            participating_rows: 2,
            distinct_duplicate_keys: 1,
            samples: Vec::new(),
        };
        let cols = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        assert!(precomputed_matches(&p, &cols(&["a", "b"]), 10));
        assert!(!precomputed_matches(&p, &cols(&["a"]), 10));
        assert!(!precomputed_matches(&p, &cols(&["a", "b"]), 11));
    }
}
