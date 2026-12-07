use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};

use arrow_array::types::{
    ArrowDictionaryKeyType, Int8Type, Int16Type, Int32Type, Int64Type, RunEndIndexType, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, BooleanArray, Date32Array, Decimal32Array, Decimal64Array, Decimal128Array,
    Decimal256Array, DictionaryArray, Float16Array, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeStringArray, RecordBatch, RecordBatchOptions,
    RunArray, StringArray, StringViewArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_buffer::{ArrowNativeType, i256};
use arrow_schema::{DataType, Field, Schema};
use lakediff_core::canonical::is_variant_field;
use lakediff_core::drift::{ExactFloatSum, WelfordState};
use lakediff_core::expect::DiffExpectation;
use lakediff_core::hasher::{
    ColumnHashSpec, ColumnInput, ColumnarHasher, CompiledHashPlan, DefaultScalar, mix128,
};
use lakediff_core::iblt::{IBLT_D_MAX, Iblt, IbltDecode};
use lakediff_core::schema::{
    AlignedColumn, ColumnAlignSource, SchemaAlignOptions, SchemaAlignmentPlan, SchemaCompat,
    SchemaDiff, SchemaMode, align_schemas, align_schemas_keyless, diff_schemas, key_fingerprint,
    schema_fingerprint, validate_aligned_keys, validate_renames,
};
use lakediff_core::shapley::{
    DimensionAttributionReport, MAX_SHAPLEY_DIMS, MAX_SHAPLEY_METRICS, MAX_SHAPLEY_SLICES_PER_DIM,
    ShapleyMetric, SliceAccum, decompose_dimension_midpoint,
};
use lakediff_core::snap::{SnapBucketIter, SnapReader, SnapRecord};
use lakediff_core::spill::{
    ExternalSortedRunWriter, InFlightRecord, KWayLoserTreeMerger, NUM_BUCKETS, RecordSpillReader,
    RecordSpillWriter, RowLoc, SpillRecord, SpillableLocQueue, max_in_mem_rows,
};
use lakediff_core::vector_drift::{
    VectorEncoding, VectorPairMetrics, VectorRowError, VectorSpec, decode_vector_row,
};
use lakediff_core::{LakeDiffError, MemoryBudget, Result, StateBudgetGuard};
use lakediff_source::parquet_local::plan_local_page_skips;
use lakediff_source::traits::{PageSkipSummary, normalize_strong_32hex_md5_etag};
use lakediff_source::{
    BatchObserverFactory, ChunkHashOutcome, DuckLakeDataFileDiffMeta, DuckLakeDiffMetadata,
    ExactKeyInterval, FileContentIdentity, HashedBatchChunk, HydratedBatch, HydrationRequest,
    LakeSource, RowGroupChunkDescriptor, RowGroupKeyBounds, RowGroupMeta, ScanOptions,
    ScanPathOverride, StatsStatus, StoreKind, TableScanFootprint, TableSnapshotMeta,
    WorkerBatchObserver, should_use_one_col_path,
};
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::file::metadata::PageIndexPolicy;
use tokio::sync::mpsc;

use crate::diff_export::{
    DiffParquetWriter, ExportModifiedPair, ExportRemovedRow, build_hydration_requests,
    index_hydrated,
};
use crate::dirty_keys::DirtyKeysWriter;
use crate::report::{
    AttributionMode, ColumnAttributionDetail, ColumnTransitionSummary, DiffReport, DiffSample,
    DuplicateKeySample, DuplicateKeyStats, ExitOutcome, Finding, MaxDiffThreshold, OnDupPolicy,
    OrderedJsonMap, RuleResult, SampleKind, SegmentAttribution, Severity, TransitionPair,
    VectorDiffSummary,
};
use crate::snapshot::DUCKLAKE_ROW_ID_COL;
use crate::tier0_meta::compute_ducklake_prune_plan;
use crate::triage_export::{
    DEFAULT_TRIAGE_LIMIT, TriageCollector, TriageReason, TriageRecord, write_triage_pack,
};

/// Fixed overhead reserved inside `StatePool` for batch hash scratch, bitset alignment,
/// and spill/probe staging during Tier 2 in-memory probe-skip.
pub const IN_MEM_FIXED_OVERHEAD_BYTES: usize = 4 * 1024 * 1024;

/// Default L1 bucket byte threshold above which L2 `[112..120]` sub-partitioning engages.
pub const DEFAULT_L2_THRESHOLD_BYTES: usize = 2 * 1024 * 1024;

/// Floor on the items a [`SpillableSeq`] buffers before writing a sorted run.
const MIN_IN_MEM_SEQ_ITEMS: usize = 1024;
const ATTR_SPILL_FRAME_PAIRS: usize = 4096;
const SPILL_MIN_RESERVE: usize = NUM_BUCKETS * InFlightRecord::BYTE_LEN;
const MAX_TRANSITIONS_PER_COL: usize = 256;
const TRANSITION_VAL_MAX_CHARS: usize = 120;
const TOP_K_TRANSITIONS: usize = 25;

/// Options controlling Tier 2 primary-key diff execution.
#[derive(Debug, Clone)]
pub struct DiffOptions {
    pub key_columns: Vec<String>,
    pub schema_mode: SchemaMode,
    pub ignore_columns: Vec<String>,
    pub select_columns: Vec<String>,
    /// Maps `right_column_name -> left_column_name`.
    pub renames: BTreeMap<String, String>,
    pub coerce_naive_utc: bool,
    pub strict: bool,
    pub max_diff: Option<MaxDiffThreshold>,
    pub expect: Option<DiffExpectation>,
    pub shapley: bool,
    pub float_abs_tol: Option<f64>,
    pub float_rel_tol: Option<f64>,
    pub write_diff: Option<PathBuf>,
    pub on_dup: OnDupPolicy,
    pub sample_limit: usize,
    pub attribution_samples: usize,
    pub attribution_exact: bool,
    pub against_snap: Option<PathBuf>,
    pub budget: Arc<MemoryBudget>,
    pub force_spill: bool,
    pub l2_threshold_bytes: usize,
    pub disable_content_pruning: bool,
    pub keyless: bool,
    pub vector_columns: Vec<VectorSpec>,
    pub min_cosine: Option<f64>,
    pub norm_tol: Option<f64>,
    pub write_triage_pack: Option<PathBuf>,
    pub triage_limit: usize,
    /// Stream every dirty primary key (`added`/`removed`/`modified`) to `.parquet` or `.ndjson`.
    pub write_dirty_keys: Option<PathBuf>,
    /// Maximum distinct colliding key tuples reported per side (`--on-dup warn|match`).
    pub duplicate_sample_limit: usize,
    #[doc(hidden)]
    pub test_force_path: ScanPathOverride,
    #[doc(hidden)]
    pub test_right_force_path: Option<ScanPathOverride>,
    #[doc(hidden)]
    pub test_max_window_rows: Option<usize>,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self::with_budget(Arc::new(MemoryBudget::default()))
    }
}

impl DiffOptions {
    #[must_use]
    pub fn with_budget(budget: Arc<MemoryBudget>) -> Self {
        Self {
            key_columns: Vec::new(),
            schema_mode: SchemaMode::Evolve,
            ignore_columns: Vec::new(),
            select_columns: Vec::new(),
            renames: BTreeMap::new(),
            coerce_naive_utc: false,
            strict: false,
            max_diff: None,
            expect: None,
            shapley: false,
            float_abs_tol: None,
            float_rel_tol: None,
            write_diff: None,
            on_dup: OnDupPolicy::Error,
            sample_limit: 20,
            attribution_samples: 4096,
            attribution_exact: false,
            against_snap: None,
            budget,
            force_spill: false,
            l2_threshold_bytes: DEFAULT_L2_THRESHOLD_BYTES,
            disable_content_pruning: false,
            keyless: false,
            vector_columns: Vec::new(),
            min_cosine: None,
            norm_tol: None,
            write_triage_pack: None,
            triage_limit: 0,
            write_dirty_keys: None,
            duplicate_sample_limit: DEFAULT_DUPLICATE_SAMPLE_LIMIT,
            test_force_path: ScanPathOverride::Auto,
            test_right_force_path: None,
            test_max_window_rows: None,
        }
    }
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct L2Record(InFlightRecord);

impl SpillRecord<32> for L2Record {
    #[inline]
    fn bucket(&self) -> usize {
        self.0.l2_bucket() as usize
    }

    #[inline]
    fn sort_key(&self) -> u128 {
        self.0.pk_hash
    }

    #[inline]
    fn to_le_bytes(&self) -> [u8; 32] {
        self.0.to_le_bytes()
    }

    #[inline]
    fn from_le_bytes(bytes: &[u8; 32]) -> Self {
        Self(InFlightRecord::from_le_bytes(bytes))
    }
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct L2SnapRecord(SnapRecord);

impl SpillRecord<24> for L2SnapRecord {
    #[inline]
    fn bucket(&self) -> usize {
        self.0.l2_bucket() as usize
    }

    #[inline]
    fn sort_key(&self) -> u128 {
        self.0.pk_hash
    }

    #[inline]
    fn to_le_bytes(&self) -> [u8; 24] {
        self.0.to_le_bytes()
    }

    #[inline]
    fn from_le_bytes(bytes: &[u8; 24]) -> Self {
        Self(SnapRecord::from_le_bytes(bytes))
    }
}

/// Default number of distinct colliding key tuples reported per side.
pub const DEFAULT_DUPLICATE_SAMPLE_LIMIT: usize = 10;

/// Bounded top-N duplicate-key candidate (`count` desc, `pk_hash` asc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DupCandidate {
    pk_hash: u128,
    count: u64,
    /// A row carrying this key, and whether it lives in the left (`true`) or right source. Any
    /// row with the same canonical key hash has the same key values, so either side will do.
    loc: Option<(RowLoc, bool)>,
}

/// Exact per-side duplicate accounting plus a bounded, deterministic top-N candidate list.
#[derive(Clone, Debug, Default)]
struct DupSideAcc {
    participating_rows: u64,
    distinct_keys: u64,
    top: Vec<DupCandidate>,
}

impl DupSideAcc {
    fn record(&mut self, cand: DupCandidate, limit: usize) {
        self.participating_rows = self.participating_rows.saturating_add(cand.count);
        self.distinct_keys = self.distinct_keys.saturating_add(1);
        self.offer(cand, limit);
    }

    fn offer(&mut self, cand: DupCandidate, limit: usize) {
        if limit == 0 {
            return;
        }
        let rank = |c: &DupCandidate| (std::cmp::Reverse(c.count), c.pk_hash);
        if self.top.len() >= limit
            && self
                .top
                .last()
                .is_some_and(|worst| rank(&cand) >= rank(worst))
        {
            return;
        }
        let pos = self.top.partition_point(|c| rank(c) < rank(&cand));
        self.top.insert(pos, cand);
        self.top.truncate(limit);
    }

    fn merge(&mut self, other: Self, limit: usize) {
        self.participating_rows = self
            .participating_rows
            .saturating_add(other.participating_rows);
        self.distinct_keys = self.distinct_keys.saturating_add(other.distinct_keys);
        for cand in other.top {
            self.offer(cand, limit);
        }
    }
}

/// The `k` items with the smallest priority: a bottom-k sample. A row's priority hashes its
/// key hash and location ([`row_priority`]), so the kept set is a uniform sample of rows (copies
/// of a duplicated key rank independently) and the item breaks priority ties. The kept set does
/// not depend on offer order, so per-worker samples merge into exactly the sample a single pass
/// keeps, and the in-memory and spilled paths keep the same rows.
#[derive(Debug)]
struct BottomK<T: Ord + Copy> {
    k: usize,
    heap: BinaryHeap<(u128, T)>,
}

impl<T: Ord + Copy> BottomK<T> {
    fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k.min(64)),
        }
    }

    fn offer(&mut self, priority: u128, item: T) {
        let ranked = (priority, item);
        if self.heap.len() < self.k {
            self.heap.push(ranked);
        } else if let Some(mut largest) = self.heap.peek_mut()
            && ranked < *largest
        {
            *largest = ranked;
        }
    }

    fn merge(&mut self, other: Self) {
        for (priority, item) in other.heap {
            self.offer(priority, item);
        }
    }

    /// The kept items in ascending priority order.
    fn sorted(&self) -> Vec<T> {
        let mut ranked = self.heap.clone().into_vec();
        ranked.sort_unstable();
        ranked.into_iter().map(|(_, item)| item).collect()
    }
}

/// Separate priority streams so diff samples, attribution pairs and triage rows are
/// independent samples.
const SAMPLE_PRIORITY: u128 = 0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c834;
const ATTRIBUTION_PRIORITY: u128 = 0x6a09_e667_f3bc_c908_b2fb_1366_ea95_7d3e;
const TRIAGE_PRIORITY: u128 = 0x3c6e_f372_fe94_f82b_a54f_f53a_5f1d_36f1;

/// Sample priority of a row, from its key hash and its left and right locations.
fn row_priority(domain: u128, pk_hash: u128, left: Option<RowLoc>, right: Option<RowLoc>) -> u128 {
    let bits = |loc: Option<RowLoc>| {
        loc.map_or(0, |l| {
            (u128::from(l.file_idx) << 32) | u128::from(l.row_offset)
        })
    };
    mix128(mix128(pk_hash ^ domain) ^ ((bits(left) << 64) | bits(right)))
}

#[derive(Clone, Copy, Debug)]
enum RemovedCandidate {
    Loc(RowLoc),
    HashOnly(u128),
}

#[inline]
fn encode_row_loc(loc: RowLoc) -> [u8; 8] {
    let f = loc.file_idx.to_le_bytes();
    let r = loc.row_offset.to_le_bytes();
    [f[0], f[1], f[2], f[3], r[0], r[1], r[2], r[3]]
}

#[inline]
fn decode_row_loc(b: &[u8; 8]) -> RowLoc {
    RowLoc {
        file_idx: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        row_offset: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
    }
}

#[inline]
fn encode_attr_pair((l, r): (RowLoc, RowLoc)) -> [u8; 16] {
    let lf = l.file_idx.to_le_bytes();
    let lo = l.row_offset.to_le_bytes();
    let rf = r.file_idx.to_le_bytes();
    let ro = r.row_offset.to_le_bytes();
    [
        lf[0], lf[1], lf[2], lf[3], lo[0], lo[1], lo[2], lo[3], rf[0], rf[1], rf[2], rf[3], ro[0],
        ro[1], ro[2], ro[3],
    ]
}

#[inline]
fn decode_attr_pair(b: &[u8; 16]) -> (RowLoc, RowLoc) {
    (
        RowLoc {
            file_idx: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            row_offset: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        },
        RowLoc {
            file_idx: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            row_offset: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        },
    )
}

/// A modified row: its `pk_hash`, left location and right location.
type KeyedPair = (u128, RowLoc, RowLoc);

#[inline]
fn encode_keyed_pair((pk_hash, l, r): KeyedPair) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..16].copy_from_slice(&pk_hash.to_le_bytes());
    out[16..32].copy_from_slice(&encode_attr_pair((l, r)));
    out
}

#[inline]
fn decode_keyed_pair(b: &[u8; 32]) -> KeyedPair {
    let pk_hash = u128::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
        b[14], b[15],
    ]);
    let (l, r) = decode_attr_pair(&[
        b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23], b[24], b[25], b[26], b[27], b[28],
        b[29], b[30], b[31],
    ]);
    (pk_hash, l, r)
}

#[inline]
fn encode_removed_row(row: ExportRemovedRow) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..16].copy_from_slice(&row.pk_hash.to_le_bytes());
    if let Some(loc) = row.loc {
        out[16] = 1;
        out[17..21].copy_from_slice(&loc.file_idx.to_le_bytes());
        out[21..25].copy_from_slice(&loc.row_offset.to_le_bytes());
    }
    out
}

#[inline]
fn decode_removed_row(b: &[u8; 32]) -> ExportRemovedRow {
    let pk_hash = u128::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
        b[14], b[15],
    ]);
    let loc = if b[16] != 0 {
        Some(RowLoc {
            file_idx: u32::from_le_bytes([b[17], b[18], b[19], b[20]]),
            row_offset: u32::from_le_bytes([b[21], b[22], b[23], b[24]]),
        })
    } else {
        None
    };
    ExportRemovedRow { loc, pk_hash }
}

/// Raw bytes of one [`SpillableSeq`] item in an on-disk sorted run; the sequence's comparator
/// orders them.
#[derive(Clone, Copy)]
struct SeqBytes<const N: usize>([u8; N]);

impl<const N: usize> SpillRecord<N> for SeqBytes<N> {
    fn bucket(&self) -> usize {
        0
    }

    fn sort_key(&self) -> u128 {
        0
    }

    fn to_le_bytes(&self) -> [u8; N] {
        self.0
    }

    fn from_le_bytes(bytes: &[u8; N]) -> Self {
        Self(*bytes)
    }
}

/// Spillable fixed-width sequence of rows that reads back in ascending `cmp` order (row
/// location), so the rows come out in the same order however they were found: worker
/// scheduling, worker count and the in-memory or spilled path do not change it. Buffers encoded
/// items in RAM reserved from the state pool, up to `state_limit / 16` shared across the
/// possible workers, then sorts them into an on-disk run; runs are k-way merged on read.
struct SpillableSeq<T: Copy, const N: usize> {
    in_mem: Vec<SeqBytes<N>>,
    /// `in_mem` items whose bytes `reservation` holds.
    reserved_items: usize,
    max_in_mem: usize,
    reservation: StateBudgetGuard,
    budget: Arc<MemoryBudget>,
    runs: Option<ExternalSortedRunWriter<N>>,
    encode: fn(T) -> [u8; N],
    decode: fn(&[u8; N]) -> T,
    cmp: fn(&T, &T) -> Ordering,
}

impl<T: Copy, const N: usize> SpillableSeq<T, N> {
    fn new(
        budget: &Arc<MemoryBudget>,
        encode: fn(T) -> [u8; N],
        decode: fn(&[u8; N]) -> T,
        cmp: fn(&T, &T) -> Ordering,
    ) -> Self {
        let workers = budget.max_local_readers().max(1);
        // Reserve the minimum buffer now: sequences are created with the accumulator, before
        // phases that size themselves from the pool's free space (the in-memory probe) could
        // leave nothing for them.
        let mut reservation = StateBudgetGuard::new(Arc::clone(budget));
        let reserved_items = if reservation.try_reserve(MIN_IN_MEM_SEQ_ITEMS.saturating_mul(N)) {
            MIN_IN_MEM_SEQ_ITEMS
        } else {
            0
        };
        Self {
            in_mem: Vec::new(),
            reserved_items,
            max_in_mem: (budget.state_limit() / 16 / workers / N).max(MIN_IN_MEM_SEQ_ITEMS),
            reservation,
            budget: Arc::clone(budget),
            runs: None,
            encode,
            decode,
            cmp,
        }
    }

    /// Makes room for one more item: grows the reserved buffer, or else writes it out as a run.
    fn make_room(&mut self) -> Result<()> {
        if self.reserved_items < self.max_in_mem {
            let target = self
                .reserved_items
                .saturating_mul(2)
                .clamp(MIN_IN_MEM_SEQ_ITEMS, self.max_in_mem);
            let extra = target - self.reserved_items;
            if self.reservation.try_reserve(extra.saturating_mul(N)) {
                self.in_mem
                    .try_reserve_exact(target - self.in_mem.len())
                    .map_err(|e| {
                        LakeDiffError::BudgetExceeded(format!("sorted row sequence buffer: {e}"))
                    })?;
                self.reserved_items = target;
                return Ok(());
            }
        }
        if self.in_mem.is_empty() {
            return Err(LakeDiffError::BudgetExceeded(format!(
                "insufficient StatePool budget to buffer {MIN_IN_MEM_SEQ_ITEMS} sorted rows ({} bytes)",
                MIN_IN_MEM_SEQ_ITEMS.saturating_mul(N)
            )));
        }
        self.write_run()
    }

    fn sort_in_mem(&mut self) {
        let (decode, cmp) = (self.decode, self.cmp);
        self.in_mem
            .sort_unstable_by(|a, b| cmp(&decode(&a.0), &decode(&b.0)));
    }

    fn write_run(&mut self) -> Result<()> {
        if self.in_mem.is_empty() {
            return Ok(());
        }
        self.sort_in_mem();
        let writer = match self.runs.as_mut() {
            Some(writer) => writer,
            None => self
                .runs
                .insert(ExternalSortedRunWriter::new_temp(Some(Arc::clone(
                    &self.budget,
                )))?),
        };
        writer.write_run(&self.in_mem)?;
        self.in_mem.clear();
        Ok(())
    }

    fn push(&mut self, item: T) -> Result<()> {
        if self.in_mem.len() >= self.reserved_items {
            self.make_room()?;
        }
        self.in_mem.push(SeqBytes((self.encode)(item)));
        Ok(())
    }

    fn into_stream(mut self) -> Result<SeqStream<T, N>> {
        let (decode, cmp) = (self.decode, self.cmp);
        if self.runs.is_none() {
            self.sort_in_mem();
            let reservation = std::mem::replace(
                &mut self.reservation,
                StateBudgetGuard::new(Arc::clone(&self.budget)),
            );
            return Ok(SeqStream::InMemory {
                items: std::mem::take(&mut self.in_mem),
                cursor: 0,
                decode,
                _reservation: reservation,
            });
        }
        self.write_run()?;
        // The buffer is now on disk; hand its reservation back before the merge reserves its own.
        self.in_mem = Vec::new();
        self.reservation.release_all();
        let Some(runs) = self.runs.take() else {
            return Err(LakeDiffError::SpillCorrupt(
                "sorted row sequence lost its runs".to_owned(),
            ));
        };
        let merger = runs.finish_with_cmp(|a: &SeqBytes<N>, b: &SeqBytes<N>| {
            cmp(&decode(&a.0), &decode(&b.0))
        })?;
        Ok(SeqStream::Sorted {
            merger,
            decode,
            cmp,
        })
    }
}

enum SeqStream<T: Copy, const N: usize> {
    InMemory {
        items: Vec<SeqBytes<N>>,
        cursor: usize,
        decode: fn(&[u8; N]) -> T,
        /// State-pool bytes of `items`, released with them.
        _reservation: StateBudgetGuard,
    },
    Sorted {
        merger: KWayLoserTreeMerger<N>,
        decode: fn(&[u8; N]) -> T,
        cmp: fn(&T, &T) -> Ordering,
    },
}

impl<T: Copy, const N: usize> SeqStream<T, N> {
    fn next_chunk(&mut self, max_items: usize, out: &mut Vec<T>) -> Result<bool> {
        out.clear();
        if max_items == 0 {
            return Ok(false);
        }
        match self {
            Self::InMemory {
                items,
                cursor,
                decode,
                ..
            } => {
                if *cursor >= items.len() {
                    return Ok(false);
                }
                let end = cursor.saturating_add(max_items).min(items.len());
                out.extend(items[*cursor..end].iter().map(|b| decode(&b.0)));
                *cursor = end;
                Ok(!out.is_empty())
            }
            Self::Sorted {
                merger,
                decode,
                cmp,
            } => {
                let (decode, cmp) = (*decode, *cmp);
                while out.len() < max_items {
                    let next = merger.pop_next_by(|a: &SeqBytes<N>, b: &SeqBytes<N>| {
                        cmp(&decode(&a.0), &decode(&b.0))
                    })?;
                    let Some(SeqBytes(bytes)) = next else {
                        break;
                    };
                    out.push(decode(&bytes));
                }
                Ok(!out.is_empty())
            }
        }
    }
}

/// Row orders for [`SpillableSeq`]: by location, then by every remaining field so equal
/// locations cannot reorder.
fn cmp_row_loc(a: &RowLoc, b: &RowLoc) -> Ordering {
    a.cmp(b)
}

fn cmp_loc_pair(a: &(RowLoc, RowLoc), b: &(RowLoc, RowLoc)) -> Ordering {
    a.cmp(b)
}

fn cmp_keyed_pair(a: &KeyedPair, b: &KeyedPair) -> Ordering {
    (a.1, a.2, a.0).cmp(&(b.1, b.2, b.0))
}

fn cmp_removed_row(a: &ExportRemovedRow, b: &ExportRemovedRow) -> Ordering {
    (a.loc, a.pk_hash).cmp(&(b.loc, b.pk_hash))
}

struct DiffAccumulator {
    added: u64,
    removed: u64,
    modified: u64,
    duplicate_pk_count: u64,
    left_duplicate_pk_count: u64,
    right_duplicate_pk_count: u64,
    left_dup_side: DupSideAcc,
    right_dup_side: DupSideAcc,
    dup_sample_limit: usize,
    max_key_multiplicity: u64,
    on_dup: OnDupPolicy,
    added_cands: BottomK<(u128, RowLoc)>,
    /// `None` location: a `--against` snapshot row known only by its key hash.
    removed_cands: BottomK<(u128, Option<RowLoc>)>,
    mod_cands: BottomK<(u128, Option<RowLoc>, RowLoc)>,
    against_snap: bool,
    /// Sampled attribution (`--attribution-samples`), used when `attribution_seq` is `None`.
    attribution_pairs: BottomK<KeyedPair>,
    /// Every modified pair (exact attribution, tolerance, exports).
    attribution_seq: Option<SpillableSeq<KeyedPair, 32>>,
    export_added: Option<SpillableSeq<RowLoc, 8>>,
    export_removed: Option<SpillableSeq<ExportRemovedRow, 32>>,
    export_mod: Option<SpillableSeq<(RowLoc, RowLoc), 16>>,
    /// `--against` snapshot mode: right locations of modified rows (dirty-key export only).
    export_mod_snap: Option<SpillableSeq<RowLoc, 8>>,
    triage_added_cands: BottomK<(u128, RowLoc)>,
    triage_removed_cands: BottomK<(u128, RowLoc)>,
    budget: Arc<MemoryBudget>,
}

fn effective_triage_limit(triage_limit: usize) -> usize {
    if triage_limit == 0 {
        DEFAULT_TRIAGE_LIMIT
    } else {
        triage_limit
    }
}

impl DiffAccumulator {
    fn new(opts: &DiffOptions) -> Self {
        let tolerance_active = opts.float_abs_tol.is_some()
            || opts.float_rel_tol.is_some()
            || opts.min_cosine.is_some();
        let write_diff_active = opts.write_diff.is_some() || opts.write_dirty_keys.is_some();
        let live = opts.against_snap.is_none();
        let triage_limit = if opts.write_triage_pack.is_some() {
            effective_triage_limit(opts.triage_limit)
        } else {
            0
        };
        let budget = &opts.budget;
        let capture_all_attr = live
            && (opts.attribution_exact
                || tolerance_active
                || opts.write_triage_pack.is_some()
                || !opts.vector_columns.is_empty());
        Self {
            added: 0,
            removed: 0,
            modified: 0,
            duplicate_pk_count: 0,
            left_duplicate_pk_count: 0,
            right_duplicate_pk_count: 0,
            left_dup_side: DupSideAcc::default(),
            right_dup_side: DupSideAcc::default(),
            dup_sample_limit: opts.duplicate_sample_limit,
            max_key_multiplicity: 0,
            on_dup: opts.on_dup,
            added_cands: BottomK::new(opts.sample_limit),
            removed_cands: BottomK::new(opts.sample_limit),
            mod_cands: BottomK::new(opts.sample_limit),
            against_snap: !live,
            attribution_pairs: BottomK::new(opts.attribution_samples),
            attribution_seq: capture_all_attr.then(|| {
                SpillableSeq::new(budget, encode_keyed_pair, decode_keyed_pair, cmp_keyed_pair)
            }),
            export_added: write_diff_active
                .then(|| SpillableSeq::new(budget, encode_row_loc, decode_row_loc, cmp_row_loc)),
            export_removed: write_diff_active.then(|| {
                SpillableSeq::new(
                    budget,
                    encode_removed_row,
                    decode_removed_row,
                    cmp_removed_row,
                )
            }),
            export_mod: (write_diff_active && live && !tolerance_active).then(|| {
                SpillableSeq::new(budget, encode_attr_pair, decode_attr_pair, cmp_loc_pair)
            }),
            export_mod_snap: (opts.write_dirty_keys.is_some() && !live)
                .then(|| SpillableSeq::new(budget, encode_row_loc, decode_row_loc, cmp_row_loc)),
            budget: Arc::clone(budget),
            triage_added_cands: BottomK::new(triage_limit),
            triage_removed_cands: BottomK::new(triage_limit),
        }
    }

    fn record_dup(
        &mut self,
        pk_hash: u128,
        left_total: usize,
        right_total: usize,
        left_loc: Option<RowLoc>,
        right_loc: Option<RowLoc>,
        hint: Option<(RowLoc, bool)>,
    ) -> Result<()> {
        if left_total > 1 || right_total > 1 {
            let l = left_loc.map(|loc| (loc, true));
            let r = right_loc.map(|loc| (loc, false));
            match self.on_dup {
                OnDupPolicy::Error => {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "duplicate primary key detected for pk_hash 0x{pk_hash:032x} (left={left_total}, right={right_total})"
                    )));
                }
                OnDupPolicy::Warn | OnDupPolicy::Match => {
                    let left_excess = left_total.saturating_sub(1) as u64;
                    let right_excess = right_total.saturating_sub(1) as u64;
                    self.left_duplicate_pk_count =
                        self.left_duplicate_pk_count.saturating_add(left_excess);
                    self.right_duplicate_pk_count =
                        self.right_duplicate_pk_count.saturating_add(right_excess);
                    self.duplicate_pk_count = self
                        .duplicate_pk_count
                        .saturating_add(left_excess.saturating_add(right_excess));
                    self.max_key_multiplicity = self
                        .max_key_multiplicity
                        .max(left_total as u64)
                        .max(right_total as u64);
                    if left_total > 1 {
                        self.left_dup_side.record(
                            DupCandidate {
                                pk_hash,
                                count: left_total as u64,
                                loc: l.or(r).or(hint),
                            },
                            self.dup_sample_limit,
                        );
                    }
                    if right_total > 1 {
                        self.right_dup_side.record(
                            DupCandidate {
                                pk_hash,
                                count: right_total as u64,
                                loc: r.or(l).or(hint),
                            },
                            self.dup_sample_limit,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn merge_dup_sides_from(&mut self, other: &mut Self) {
        let limit = self.dup_sample_limit;
        self.left_dup_side
            .merge(std::mem::take(&mut other.left_dup_side), limit);
        self.right_dup_side
            .merge(std::mem::take(&mut other.right_dup_side), limit);
    }

    fn reset_dups(&mut self) {
        self.duplicate_pk_count = 0;
        self.left_duplicate_pk_count = 0;
        self.right_duplicate_pk_count = 0;
        self.left_dup_side = DupSideAcc::default();
        self.right_dup_side = DupSideAcc::default();
    }

    fn offer_added(&mut self, pk_hash: u128, loc: RowLoc) -> Result<()> {
        self.added = self.added.saturating_add(1);
        self.added_cands.offer(
            row_priority(SAMPLE_PRIORITY, pk_hash, None, Some(loc)),
            (pk_hash, loc),
        );
        self.triage_added_cands.offer(
            row_priority(TRIAGE_PRIORITY, pk_hash, None, Some(loc)),
            (pk_hash, loc),
        );
        if let Some(seq) = self.export_added.as_mut() {
            seq.push(loc)?;
        }
        Ok(())
    }

    fn offer_removed_loc(&mut self, pk_hash: u128, loc: RowLoc) -> Result<()> {
        self.removed = self.removed.saturating_add(1);
        self.removed_cands.offer(
            row_priority(SAMPLE_PRIORITY, pk_hash, Some(loc), None),
            (pk_hash, Some(loc)),
        );
        self.triage_removed_cands.offer(
            row_priority(TRIAGE_PRIORITY, pk_hash, Some(loc), None),
            (pk_hash, loc),
        );
        if let Some(seq) = self.export_removed.as_mut() {
            seq.push(ExportRemovedRow {
                loc: Some(loc),
                pk_hash,
            })?;
        }
        Ok(())
    }

    /// A removed `--against` snapshot row, known only by its key hash. `copy` numbers the
    /// removed copies of one key (0, 1, ...) so each gets its own sample priority: identical
    /// priorities would let one heavily duplicated key take every sample slot or none. Copy 0
    /// mixes in zero location bits, the priority a unique key had before copies were numbered.
    fn offer_removed_hash(&mut self, pk_hash: u128, copy: u32) -> Result<()> {
        self.removed = self.removed.saturating_add(1);
        let copy_loc = RowLoc {
            file_idx: 0,
            row_offset: copy,
        };
        self.removed_cands.offer(
            row_priority(SAMPLE_PRIORITY, pk_hash, Some(copy_loc), None),
            (pk_hash, None),
        );
        if let Some(seq) = self.export_removed.as_mut() {
            seq.push(ExportRemovedRow { loc: None, pk_hash })?;
        }
        Ok(())
    }

    fn offer_modified(
        &mut self,
        pk_hash: u128,
        left_loc: Option<RowLoc>,
        right_loc: RowLoc,
    ) -> Result<()> {
        self.modified = self.modified.saturating_add(1);
        self.mod_cands.offer(
            row_priority(SAMPLE_PRIORITY, pk_hash, left_loc, Some(right_loc)),
            (pk_hash, left_loc, right_loc),
        );
        if left_loc.is_none()
            && let Some(seq) = self.export_mod_snap.as_mut()
        {
            seq.push(right_loc)?;
        }
        if !self.against_snap
            && let Some(l_loc) = left_loc
        {
            if let Some(seq) = self.export_mod.as_mut() {
                seq.push((l_loc, right_loc))?;
            }
            if let Some(seq) = self.attribution_seq.as_mut() {
                seq.push((pk_hash, l_loc, right_loc))?;
            } else {
                self.attribution_pairs.offer(
                    row_priority(ATTRIBUTION_PRIORITY, pk_hash, Some(l_loc), Some(right_loc)),
                    (pk_hash, l_loc, right_loc),
                );
            }
        }
        Ok(())
    }

    /// Modified pairs for attribution, every pair or the sampled ones, in location order.
    fn take_attribution_stream(&mut self) -> Result<SeqStream<KeyedPair, 32>> {
        if let Some(seq) = self.attribution_seq.take() {
            seq.into_stream()
        } else {
            let mut seq = SpillableSeq::new(
                &self.budget,
                encode_keyed_pair,
                decode_keyed_pair,
                cmp_keyed_pair,
            );
            for pair in self.attribution_pairs.sorted() {
                seq.push(pair)?;
            }
            self.attribution_pairs = BottomK::new(0);
            seq.into_stream()
        }
    }

    fn take_export_added_stream(&mut self) -> Result<Option<SeqStream<RowLoc, 8>>> {
        self.export_added
            .take()
            .map(SpillableSeq::into_stream)
            .transpose()
    }

    fn take_export_removed_stream(&mut self) -> Result<Option<SeqStream<ExportRemovedRow, 32>>> {
        self.export_removed
            .take()
            .map(SpillableSeq::into_stream)
            .transpose()
    }

    fn take_export_mod_snap_stream(&mut self) -> Result<Option<SeqStream<RowLoc, 8>>> {
        self.export_mod_snap
            .take()
            .map(SpillableSeq::into_stream)
            .transpose()
    }

    fn take_export_mod_stream(&mut self) -> Result<Option<SeqStream<(RowLoc, RowLoc), 16>>> {
        self.export_mod
            .take()
            .map(SpillableSeq::into_stream)
            .transpose()
    }
}

/// Conservative "would these two output paths clobber each other?" check (canonical parent
/// directory + case-insensitive file name, so it also holds on case-insensitive filesystems).
fn same_output_target(a: &Path, b: &Path) -> bool {
    let key = |p: &Path| -> Option<(PathBuf, String)> {
        let parent = match p.parent() {
            Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
            _ => PathBuf::from("."),
        };
        let parent = std::fs::canonicalize(&parent).unwrap_or(parent);
        Some((
            parent,
            p.file_name()?.to_string_lossy().to_ascii_lowercase(),
        ))
    };
    a == b || matches!((key(a), key(b)), (Some(x), Some(y)) if x == y)
}

fn validate_tolerance_opts(opts: &DiffOptions) -> Result<Option<(f64, f64)>> {
    crate::suite::validate_optional_tolerance("float_abs_tol", opts.float_abs_tol)?;
    crate::suite::validate_optional_tolerance("float_rel_tol", opts.float_rel_tol)?;
    crate::suite::validate_optional_min_cosine("min_cosine", opts.min_cosine)?;
    crate::suite::validate_optional_tolerance("norm_tol", opts.norm_tol)?;
    if opts.norm_tol.is_some() && opts.min_cosine.is_none() {
        return Err(LakeDiffError::InvalidContract(
            "--norm-tol requires --min-cosine".to_owned(),
        ));
    }
    if opts.keyless && !opts.key_columns.is_empty() {
        return Err(LakeDiffError::InvalidContract(
            "cannot specify both --key and --keyless".to_owned(),
        ));
    }
    if opts.duplicate_sample_limit > lakediff_core::contract::MAX_DUPLICATE_KEY_SAMPLE_LIMIT {
        return Err(LakeDiffError::InvalidContract(format!(
            "--duplicate-sample-limit ({}) must be <= {}",
            opts.duplicate_sample_limit,
            lakediff_core::contract::MAX_DUPLICATE_KEY_SAMPLE_LIMIT
        )));
    }
    if opts.keyless && opts.write_dirty_keys.is_some() {
        return Err(LakeDiffError::InvalidContract(
            "--write-dirty-keys requires a keyed diff and cannot be combined with --keyless"
                .to_owned(),
        ));
    }
    if let Some(path) = &opts.write_dirty_keys {
        crate::dirty_keys::DirtyKeysFormat::from_path(path)?;
        for (flag, other) in [
            ("--write-diff", opts.write_diff.as_deref()),
            ("--write-triage-pack", opts.write_triage_pack.as_deref()),
        ] {
            if let Some(other) = other
                && same_output_target(path, other)
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "--write-dirty-keys and {flag} must point at different files (`{}`)",
                    path.display()
                )));
            }
        }
    }
    if opts.keyless && opts.against_snap.is_some() {
        return Err(LakeDiffError::InvalidContract(
            "--keyless is not supported with --against snapshot diffs".to_owned(),
        ));
    }
    if (opts.min_cosine.is_some() || opts.norm_tol.is_some()) && opts.against_snap.is_some() {
        return Err(LakeDiffError::InvalidContract(
            "--min-cosine and --norm-tol are not supported with --against snapshot diffs"
                .to_owned(),
        ));
    }
    if opts.float_abs_tol.is_some() || opts.float_rel_tol.is_some() {
        if opts.against_snap.is_some() {
            return Err(LakeDiffError::InvalidContract(
                "--float-tol and --rel-tol are not supported with --against snapshot diffs"
                    .to_owned(),
            ));
        }
        Ok(Some((
            opts.float_abs_tol.unwrap_or(0.0),
            opts.float_rel_tol.unwrap_or(0.0),
        )))
    } else {
        Ok(None)
    }
}

/// Paths and row counts produced by the streamed `--write-diff` / `--write-dirty-keys` exports.
#[derive(Default)]
struct ExportOutcome {
    diff: Option<(String, u64)>,
    dirty: Option<(String, u64)>,
}

/// Location streams captured during the merge-join, consumed exactly once by every export.
struct ExportStreams {
    added: Option<SeqStream<RowLoc, 8>>,
    removed: Option<SeqStream<ExportRemovedRow, 32>>,
    modified: Option<SeqStream<(RowLoc, RowLoc), 16>>,
    modified_snap: Option<SeqStream<RowLoc, 8>>,
}

/// Stream every requested row export in one bounded pass over the spillable location queues.
#[allow(clippy::too_many_arguments)]
async fn stream_exports(
    opts: &DiffOptions,
    left: Option<&dyn LakeSource>,
    right: &dyn LakeSource,
    left_schema: Option<&Schema>,
    right_schema: &Schema,
    plan: &SchemaAlignmentPlan,
    streams: ExportStreams,
    est_row_bytes: usize,
    tolerance: Option<(f64, f64)>,
) -> Result<ExportOutcome> {
    if opts.write_diff.is_none() && opts.write_dirty_keys.is_none() {
        return Ok(ExportOutcome::default());
    }
    let budget = opts.budget.as_ref();
    let mut diff_writer = match &opts.write_diff {
        Some(path) => Some(DiffParquetWriter::try_new(
            path,
            left_schema,
            right_schema,
            plan,
            budget,
            est_row_bytes,
        )?),
        None => None,
    };
    let mut dirty_writer = match &opts.write_dirty_keys {
        Some(path) => Some(DirtyKeysWriter::try_new(
            path,
            left_schema,
            right_schema,
            plan,
            budget,
            est_row_bytes,
            tolerance,
        )?),
        None => None,
    };
    // Locations cost 8-16 B each; read as many as the largest writer hydrates per request (each
    // writer re-chunks to its own size), so the narrow dirty-key writer is not throttled to the
    // full-row diff writer's request size.
    let stream_chunk = diff_writer
        .iter()
        .map(DiffParquetWriter::chunk_size)
        .chain(dirty_writer.iter().map(DirtyKeysWriter::chunk_size))
        .max()
        .unwrap_or(1);

    if let Some(mut stream) = streams.added {
        let mut buf = Vec::new();
        while stream.next_chunk(stream_chunk, &mut buf)? {
            if let Some(w) = diff_writer.as_mut() {
                w.write_added_chunk(right, &buf, budget).await?;
            }
            if let Some(w) = dirty_writer.as_mut() {
                w.write_added_chunk(right, &buf, budget).await?;
            }
        }
    }
    if let Some(mut stream) = streams.removed {
        let mut buf = Vec::new();
        while stream.next_chunk(stream_chunk, &mut buf)? {
            if let Some(w) = diff_writer.as_mut() {
                w.write_removed_chunk(left, &buf, budget).await?;
            }
            if let Some(w) = dirty_writer.as_mut() {
                w.write_removed_chunk(left, &buf, budget).await?;
            }
        }
    }
    if let Some(mut stream) = streams.modified {
        let mut raw_buf = Vec::new();
        let mut pairs = Vec::new();
        while stream.next_chunk(stream_chunk, &mut raw_buf)? {
            pairs.clear();
            pairs.extend(
                raw_buf
                    .iter()
                    .map(|&(l, r)| ExportModifiedPair { left: l, right: r }),
            );
            if let Some(w) = diff_writer.as_mut() {
                w.write_modified_chunk(left, right, &pairs, budget).await?;
            }
            if let Some(w) = dirty_writer.as_mut() {
                let left_src = left.ok_or_else(|| {
                    LakeDiffError::InvalidContract(
                        "cannot export modified dirty keys without the left source".to_owned(),
                    )
                })?;
                w.write_modified_chunk(left_src, right, &pairs, budget)
                    .await?;
            }
        }
    }
    if let Some(mut stream) = streams.modified_snap {
        let mut buf = Vec::new();
        while stream.next_chunk(stream_chunk, &mut buf)? {
            if let Some(w) = dirty_writer.as_mut() {
                w.write_modified_right_only_chunk(right, &buf, budget)
                    .await?;
            }
        }
    }

    let mut out = ExportOutcome::default();
    if let (Some(w), Some(path)) = (diff_writer, &opts.write_diff) {
        out.diff = Some((path.display().to_string(), w.finish()?));
    }
    if let (Some(w), Some(path)) = (dirty_writer, &opts.write_dirty_keys) {
        out.dirty = Some((path.display().to_string(), w.finish()?));
    }
    Ok(out)
}

/// Refuse outputs over or inside an input, then remove a previous run's outputs so an early
/// return (e.g. a breaking schema) can never leave stale files that look current.
fn prepare_outputs(
    opts: &DiffOptions,
    left: Option<&dyn LakeSource>,
    right: &dyn LakeSource,
) -> Result<()> {
    let mut inputs = right.local_input_paths();
    if let Some(left) = left {
        inputs.extend(left.local_input_paths());
    }
    inputs.extend(opts.against_snap.clone());
    let outputs = [
        &opts.write_diff,
        &opts.write_dirty_keys,
        &opts.write_triage_pack,
    ];
    for out in outputs.into_iter().flatten() {
        lakediff_core::output::ensure_output_outside_inputs(out, &inputs)?;
    }
    for out in outputs.into_iter().flatten() {
        match std::fs::remove_file(out) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(LakeDiffError::Io(err)),
        }
    }
    Ok(())
}

/// Execute a Tier 2 primary-key diff between two [`LakeSource`]s or between a `.snap` baseline
/// (`opts.against_snap`) and `right`.
pub async fn tier2_diff(
    left: Option<&dyn LakeSource>,
    right: &dyn LakeSource,
    opts: &DiffOptions,
) -> Result<DiffReport> {
    let tol = validate_tolerance_opts(opts)?;
    prepare_outputs(opts, left, right)?;
    if let Some(snap_path) = opts.against_snap.as_deref() {
        return diff_against_snap(snap_path, right, opts).await;
    }

    let left = left.ok_or_else(|| {
        LakeDiffError::InvalidContract(
            "diff requires both left and right sources unless --against is specified".to_owned(),
        )
    })?;

    let mut left_meta = left.snapshot_meta_for_diff().await?;
    let mut right_meta = right.snapshot_meta_for_diff().await?;

    let left_dl = left.ducklake_diff_metadata();
    let right_dl = right.ducklake_diff_metadata();

    let both_row_id = left_dl.is_some_and(|m| m.supports_row_id_key)
        && right_dl.is_some_and(|m| m.supports_row_id_key);
    let is_keyless_multiset = opts.key_columns.is_empty() && opts.keyless && !both_row_id;

    let effective_keys = if opts.key_columns.is_empty() {
        if both_row_id {
            vec![DUCKLAKE_ROW_ID_COL.to_owned()]
        } else if opts.keyless {
            Vec::new()
        } else {
            return Err(LakeDiffError::InvalidContract(
                "diff requires --key <columns> for non-DuckLake sources".to_owned(),
            ));
        }
    } else {
        opts.key_columns.clone()
    };

    let raw_left_schema = left_meta
        .arrow_schema
        .as_deref()
        .cloned()
        .unwrap_or_else(Schema::empty);
    let raw_right_schema = right_meta
        .arrow_schema
        .as_deref()
        .cloned()
        .unwrap_or_else(Schema::empty);

    let all_col_names =
        crate::tier0_meta::union_schema_column_names(&raw_left_schema, &raw_right_schema);
    let effective_ignore_columns = crate::tier0_meta::resolve_effective_ignore_columns(
        &all_col_names,
        &opts.select_columns,
        &opts.ignore_columns,
        &opts.key_columns,
        &opts.renames,
    )?;

    let expect_needs_exact = opts.expect.as_ref().is_some_and(|e| {
        !e.forbid_changes_on.is_empty()
            || !e.max_val_to_null_pct.is_empty()
            || !e.max_null_to_val_pct.is_empty()
    });
    let sum_delta_cols: Vec<String> = opts
        .expect
        .as_ref()
        .map(|e| {
            let mut cols: BTreeSet<String> = e.max_sum_delta_pct.keys().cloned().collect();
            cols.extend(e.max_abs_sum_delta.keys().cloned());
            cols.into_iter().collect()
        })
        .unwrap_or_default();
    let run_shapley_observer = opts.shapley || !sum_delta_cols.is_empty();
    let vector_or_triage_observer = opts.min_cosine.is_some()
        || !opts.vector_columns.is_empty()
        || opts.write_triage_pack.is_some();
    let full_scan_observer = run_shapley_observer || vector_or_triage_observer;
    let pruning_disabled_reason = if run_shapley_observer && vector_or_triage_observer {
        Some("full-scan observer active (shapley/max_sum_delta_pct and vector/triage)".to_owned())
    } else if run_shapley_observer {
        Some("full-scan observer active (shapley or max_sum_delta_pct)".to_owned())
    } else if vector_or_triage_observer {
        Some("full-scan observer active (vector_diff or write_triage_pack)".to_owned())
    } else {
        None
    };

    let mut effective_opts = opts.clone();
    if full_scan_observer {
        effective_opts.disable_content_pruning = true;
    }
    if expect_needs_exact {
        effective_opts.attribution_exact = true;
    }
    if is_keyless_multiset {
        effective_opts.on_dup = OnDupPolicy::Match;
    }
    let opts = &effective_opts;

    let metadata_diff = crate::tier0_meta::diff_kv_metadata(
        &left_meta.file_kv_metadata,
        &right_meta.file_kv_metadata,
    );

    let align_opts = SchemaAlignOptions {
        mode: opts.schema_mode,
        ignore_columns: effective_ignore_columns,
        renames: opts.renames.clone(),
        coerce_naive_utc: opts.coerce_naive_utc,
    };
    validate_renames(&raw_right_schema, &align_opts)?;
    let report_schema_diff = diff_schemas(&raw_left_schema, &raw_right_schema, &align_opts);

    let wants_row_id = effective_keys.iter().any(|k| k == DUCKLAKE_ROW_ID_COL);
    let align_left_schema = if wants_row_id && left_dl.is_some_and(|m| m.supports_row_id_key) {
        append_ducklake_row_id_field(&raw_left_schema)
    } else {
        raw_left_schema.clone()
    };
    let align_right_schema = if wants_row_id && right_dl.is_some_and(|m| m.supports_row_id_key) {
        append_ducklake_row_id_field(&raw_right_schema)
    } else {
        raw_right_schema.clone()
    };

    if !is_keyless_multiset {
        validate_tier2_key_columns(
            &align_left_schema,
            &align_right_schema,
            &effective_keys,
            &align_opts,
        )?;
    }

    if report_schema_diff.is_breaking(opts.schema_mode) {
        let mut findings = vec![Finding {
            rule_id: "diff.schema_breaking".to_owned(),
            severity: Severity::Error,
            column: None,
            message: format!(
                "schema differences are breaking under {:?} mode (added: {}, removed: {}, changed: {})",
                opts.schema_mode,
                report_schema_diff.added.len(),
                report_schema_diff.removed.len(),
                report_schema_diff.changed.len()
            ),
            location: None,
        }];
        findings.extend(build_schema_compat_findings(&report_schema_diff, opts));
        if let Some(f) = crate::tier0_meta::check_page_rss_hazard(
            &left_meta,
            opts.budget.scan_limit(),
            Some("left"),
        ) {
            findings.push(f);
        }
        if let Some(f) = crate::tier0_meta::check_page_rss_hazard(
            &right_meta,
            opts.budget.scan_limit(),
            Some("right"),
        ) {
            findings.push(f);
        }
        let strict_schema_error = opts.strict && report_schema_diff.has_lossy_or_tz_warnings();
        let outcome = if strict_schema_error {
            ExitOutcome::Error
        } else {
            ExitOutcome::Finding
        };
        return Ok(DiffReport {
            left_uri: left_meta.uri,
            right_uri: right_meta.uri,
            against_snap: None,
            key_columns: effective_keys,
            schema_mode: opts.schema_mode,
            left_files: left_meta.total_files,
            right_files: right_meta.total_files,
            left_rows: left_meta.total_rows,
            right_rows: right_meta.total_rows,
            added: 0,
            removed: 0,
            modified: 0,
            within_tolerance_rows: 0,
            exported_diff_path: None,
            exported_diff_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 0,
            pruned_rows: 0,
            scan_path: String::new(),
            memory_limit_resolved_bytes: opts.budget.total_bytes(),
            memory_limit_source: String::new(),
            spill_triggered: false,
            l2_spill_triggered: false,
            duplicate_pk_count: 0,
            left_duplicate_pk_count: 0,
            right_duplicate_pk_count: 0,
            left_duplicate_pk_samples: Vec::new(),
            right_duplicate_pk_samples: Vec::new(),
            left_duplicate_stats: None,
            right_duplicate_stats: None,
            canonicalized_float_count: 0,
            baseline_hash_only: false,
            schema_diff: report_schema_diff,
            attribution_mode: AttributionMode::Exact,
            column_attribution: BTreeMap::new(),
            column_attribution_details: Vec::new(),
            segment_attribution: Vec::new(),
            samples: Vec::new(),
            metadata_diff,
            pruning_disabled_reason,
            expect_results: Vec::new(),
            shapley_attributions: Vec::new(),
            transition_matrix: Vec::new(),
            keyless: is_keyless_multiset,
            iblt_fast_path: false,
            page_skip: None,
            vector_diff: Vec::new(),
            triage_pack_path: None,
            triage_pack_rows: 0,
            dirty_keys_path: None,
            dirty_key_count: None,
            findings,
            outcome,
        });
    }

    let empty_defaults = BTreeMap::new();
    let left_defaults = right_dl.map_or(&empty_defaults, |m| &m.initial_defaults);
    let right_defaults = left_dl.map_or(&empty_defaults, |m| &m.initial_defaults);

    let plan = Arc::new(if is_keyless_multiset {
        build_keyless_alignment_plan(
            &align_left_schema,
            &align_right_schema,
            &align_opts,
            left_defaults,
            right_defaults,
            &report_schema_diff,
        )?
    } else {
        align_schemas(
            &align_left_schema,
            &align_right_schema,
            &effective_keys,
            &align_opts,
            left_defaults,
            right_defaults,
        )?
    });

    let mut left_scan_opts = ScanOptions::with_budget(Arc::clone(&opts.budget));
    let mut right_scan_opts = ScanOptions::with_budget(Arc::clone(&opts.budget));
    left_scan_opts.projected_columns = Some(collect_projected_columns(&plan, true));
    right_scan_opts.projected_columns = Some(collect_projected_columns(&plan, false));
    left_scan_opts.force_path = opts.test_force_path;
    right_scan_opts.force_path = opts.test_right_force_path.unwrap_or(opts.test_force_path);
    left_scan_opts.max_window_rows = opts.test_max_window_rows;
    right_scan_opts.max_window_rows = opts.test_max_window_rows;

    let mut pruned_files = 0usize;
    let mut pruned_row_groups = 0usize;
    let mut pruned_rows = 0u64;
    if !opts.disable_content_pruning
        && let (Some(l_dl), Some(r_dl)) = (left_dl, right_dl)
    {
        let mut pairs: Vec<(&str, &str, Option<SchemaCompat>)> = Vec::new();
        for col in plan.key_columns.iter().chain(plan.value_columns.iter()) {
            if let (
                ColumnAlignSource::Present {
                    field_name: l_name, ..
                },
                ColumnAlignSource::Present {
                    field_name: r_name, ..
                },
            ) = (&col.left, &col.right)
            {
                pairs.push((l_name.as_str(), r_name.as_str(), col.compat));
            }
        }
        let prune = compute_ducklake_prune_plan(
            l_dl,
            r_dl,
            &left_meta,
            opts.schema_mode,
            &plan.diff,
            Some(&pairs),
        );
        pruned_files = prune.pruned_files;
        pruned_rows = prune.pruned_rows;
        left_scan_opts.skip_file_indices = prune.left_skip;
        right_scan_opts.skip_file_indices = prune.right_skip;
    }

    if !opts.disable_content_pruning {
        let content_prune = plan_content_verified_pruning(
            left,
            right,
            &left_meta,
            &right_meta,
            left_dl,
            right_dl,
            &plan,
            opts,
            &left_scan_opts.skip_file_indices,
            &right_scan_opts.skip_file_indices,
        )
        .await?;
        pruned_files = pruned_files.saturating_add(content_prune.pruned_files);
        pruned_row_groups = pruned_row_groups.saturating_add(content_prune.pruned_row_groups);
        pruned_rows = pruned_rows.saturating_add(content_prune.pruned_rows);
        left_scan_opts
            .skip_file_indices
            .extend(content_prune.left_skip_files);
        right_scan_opts
            .skip_file_indices
            .extend(content_prune.right_skip_files);
        for (fidx, rgs) in content_prune.left_skip_rgs {
            left_scan_opts
                .skip_row_groups
                .entry(fidx)
                .or_default()
                .extend(rgs);
        }
        for (fidx, rgs) in content_prune.right_skip_rgs {
            right_scan_opts
                .skip_row_groups
                .entry(fidx)
                .or_default()
                .extend(rgs);
        }
    }

    let (left_fp_res, right_fp_res) = tokio::join!(
        left.scan_footprint(left_scan_opts.projected_columns.as_deref()),
        right.scan_footprint(right_scan_opts.projected_columns.as_deref()),
    );
    let left_fp = left_fp_res?;
    let right_fp = right_fp_res?;
    let left_uses_path_b = should_use_one_col_path(left_fp, &left_scan_opts);
    let right_uses_path_b = should_use_one_col_path(right_fp, &right_scan_opts);
    let any_path_b = left_uses_path_b || right_uses_path_b;
    let scan_path = if any_path_b {
        "path_b".to_owned()
    } else {
        "path_a".to_owned()
    };

    let page_skip = if !opts.disable_content_pruning
        && !is_keyless_multiset
        && opts.against_snap.is_none()
        && left_dl.is_none()
        && right_dl.is_none()
    {
        if any_path_b {
            Some(PageSkipSummary {
                spans_skipped: 0,
                rows_skipped: 0,
                fallback_reason: Some("path_b_wide_scan_active".to_owned()),
            })
        } else {
            plan_and_verify_local_page_skips(
                PageSkipSide {
                    source: left,
                    meta: &left_meta,
                    scan_opts: &mut left_scan_opts,
                },
                PageSkipSide {
                    source: right,
                    meta: &right_meta,
                    scan_opts: &mut right_scan_opts,
                },
                &plan,
                opts,
            )
            .await?
        }
    } else {
        None
    };

    let left_eff_rows = left_meta.total_rows.saturating_sub(pruned_rows);
    let right_eff_rows = right_meta.total_rows.saturating_sub(pruned_rows);
    release_snapshot_col_stats(&mut left_meta);
    release_snapshot_col_stats(&mut right_meta);
    let n_min = left_eff_rows.min(right_eff_rows);
    let max_rows = max_in_mem_rows(
        opts.budget.state_limit(),
        std::mem::size_of::<InFlightRecord>(),
        IN_MEM_FIXED_OVERHEAD_BYTES,
    );
    let l2_threshold = (opts.budget.state_limit() / 2)
        .min(opts.l2_threshold_bytes)
        .max(InFlightRecord::BYTE_LEN);

    let fp_est_row_bytes = left_fp.est_row_bytes.max(right_fp.est_row_bytes);
    let est_row_bytes = if fp_est_row_bytes > 0 {
        fp_est_row_bytes
    } else {
        left_meta.est_row_bytes.max(right_meta.est_row_bytes)
    };

    let seg_shared = if est_row_bytes < 4096 {
        SegmentBaselineTracker::from_plan(&plan, &align_right_schema)
            .map(|t| Arc::new(std::sync::Mutex::new(t)))
    } else {
        None
    };
    if let Some(ref shared) = seg_shared {
        right_scan_opts.batch_observer = Some(Arc::new(SegmentObserverFactory {
            shared: Arc::clone(shared),
        }));
    }

    let mut acc = DiffAccumulator::new(opts);
    let mut canonicalized_float_count = 0u64;
    let mut spill_triggered = false;
    let mut l2_spill_triggered = false;
    let mut iblt_fast_path = false;

    if is_keyless_multiset {
        let needs_key_mult = opts
            .expect
            .as_ref()
            .is_some_and(|e| e.key_multiplicity_max.is_some());
        if !needs_key_mult && left_eff_rows.abs_diff(right_eff_rows) <= IBLT_D_MAX as u64 {
            iblt_fast_path = try_keyless_iblt_diff(
                KeylessIbltSide {
                    source: left,
                    scan_opts: &left_scan_opts,
                },
                KeylessIbltSide {
                    source: right,
                    scan_opts: &right_scan_opts,
                },
                &plan,
                opts,
                &mut canonicalized_float_count,
                &mut acc,
            )
            .await?;
        }
        if !iblt_fast_path {
            spill_triggered = true;
            run_full_spill_diff(
                left,
                right,
                &left_scan_opts,
                &right_scan_opts,
                left_fp,
                right_fp,
                any_path_b,
                &plan,
                l2_threshold,
                opts,
                &mut canonicalized_float_count,
                &mut acc,
                &mut l2_spill_triggered,
            )
            .await?;
        }
        acc.reset_dups();
    } else {
        let try_in_mem = !opts.force_spill
            && max_rows > 0
            && usize::try_from(n_min).is_ok_and(|n| n <= max_rows);

        let used_probe_skip = if try_in_mem {
            run_in_memory_probe_skip(
                left,
                right,
                &left_scan_opts,
                &right_scan_opts,
                &plan,
                left_eff_rows <= right_eff_rows,
                n_min as usize,
                usize::try_from(left_eff_rows.max(right_eff_rows)).unwrap_or(usize::MAX),
                max_rows,
                l2_threshold,
                est_row_bytes,
                any_path_b,
                opts,
                &mut canonicalized_float_count,
                &mut acc,
                &mut spill_triggered,
                &mut l2_spill_triggered,
            )
            .await?
        } else {
            false
        };

        if !used_probe_skip {
            spill_triggered = true;
            run_full_spill_diff(
                left,
                right,
                &left_scan_opts,
                &right_scan_opts,
                left_fp,
                right_fp,
                any_path_b,
                &plan,
                l2_threshold,
                opts,
                &mut canonicalized_float_count,
                &mut acc,
                &mut l2_spill_triggered,
            )
            .await?;
        }
    }

    right_scan_opts.batch_observer = None;
    let mut seg_tracker = seg_shared.and_then(|shared| {
        shared
            .lock()
            .ok()
            .map(|guard| SegmentBaselineTracker::clone_with_data(&guard))
    });

    if acc.modified >= 10
        && let Some(tracker) = seg_tracker.as_mut()
        && tracker.total_rows < right_meta.total_rows
    {
        let surviving_cols: Vec<String> = tracker
            .cols
            .iter()
            .filter(|c| !c.disabled)
            .map(|c| c.right_field_name.clone())
            .collect();
        if !surviving_cols.is_empty() {
            let mut full_seg_opts = ScanOptions::with_budget(Arc::clone(&opts.budget));
            full_seg_opts.projected_columns = Some(surviving_cols);
            full_seg_opts.force_path = opts.test_force_path;
            let mut exact_tracker = tracker.clone_empty();
            let mut rx = right.open_scan(full_seg_opts)?;
            while let Some(item) = rx.recv().await {
                let batch = item?;
                exact_tracker.update_batch(&batch);
            }
            *tracker = exact_tracker;
        }
    }

    let matched_rows = left_meta
        .total_rows
        .saturating_sub(acc.removed)
        .min(right_meta.total_rows.saturating_sub(acc.added));
    let phase2 = hydrate_phase2_live(
        left,
        right,
        &left_meta,
        &right_meta,
        &left_scan_opts,
        &right_scan_opts,
        left_fp,
        right_fp,
        est_row_bytes,
        &align_left_schema,
        &align_right_schema,
        &plan,
        opts,
        tol,
        &mut acc,
        matched_rows,
        seg_tracker.as_ref(),
    )
    .await?;

    let (triage_pack_path, triage_pack_rows) = if let Some(triage_path) = &opts.write_triage_pack {
        let mut collector = phase2
            .triage_collector
            .unwrap_or_else(|| TriageCollector::new(effective_triage_limit(opts.triage_limit)));
        collect_triage_added_removed(
            left,
            right,
            &plan,
            &acc.triage_added_cands.sorted(),
            &acc.triage_removed_cands.sorted(),
            &opts.budget,
            &mut collector,
        )
        .await?;
        let records = collector.finish();
        let rows = write_triage_pack(triage_path, &records)?;
        (Some(triage_path.display().to_string()), rows)
    } else {
        (None, 0)
    };

    let exports = stream_exports(
        opts,
        Some(left),
        right,
        Some(&align_left_schema),
        &align_right_schema,
        &plan,
        ExportStreams {
            added: acc.take_export_added_stream()?,
            removed: acc.take_export_removed_stream()?,
            modified: phase2.truly_modified_export,
            modified_snap: None,
        },
        est_row_bytes,
        tol,
    )
    .await?;
    let (exported_diff_path, exported_diff_rows) = match exports.diff {
        Some((p, rows)) => (Some(p), rows),
        None => (None, 0),
    };
    let (dirty_keys_path, dirty_key_count) = match exports.dirty {
        Some((p, rows)) => (Some(p), Some(rows)),
        None => (None, None),
    };
    let left_dup_samples = hydrate_dup_samples(
        Some(left),
        Some(right),
        &plan,
        &acc.left_dup_side.top,
        &opts.budget,
    )
    .await?;
    let right_dup_samples = hydrate_dup_samples(
        Some(left),
        Some(right),
        &plan,
        &acc.right_dup_side.top,
        &opts.budget,
    )
    .await?;
    let (left_dup_stats, right_dup_stats) =
        if opts.on_dup == OnDupPolicy::Error || is_keyless_multiset {
            (None, None)
        } else {
            (
                Some(dup_stats(
                    &effective_keys,
                    left_meta.total_rows,
                    acc.left_duplicate_pk_count,
                    &acc.left_dup_side,
                )),
                Some(dup_stats(
                    &effective_keys,
                    right_meta.total_rows,
                    acc.right_duplicate_pk_count,
                    &acc.right_dup_side,
                )),
            )
        };

    let (shapley_attributions, global_metric_sums) = if run_shapley_observer {
        run_shapley_and_sum_observer(
            ShapleySide {
                source: left,
                schema: &align_left_schema,
            },
            ShapleySide {
                source: right,
                schema: &align_right_schema,
            },
            &plan,
            opts,
            opts.shapley,
            &sum_delta_cols,
        )
        .await?
    } else {
        (Vec::new(), BTreeMap::new())
    };

    let mut findings = build_schema_compat_findings(&report_schema_diff, opts);
    if let Some(f) =
        crate::tier0_meta::check_page_rss_hazard(&left_meta, opts.budget.scan_limit(), Some("left"))
    {
        findings.push(f);
    }
    if let Some(f) = crate::tier0_meta::check_page_rss_hazard(
        &right_meta,
        opts.budget.scan_limit(),
        Some("right"),
    ) {
        findings.push(f);
    }
    if opts.on_dup == OnDupPolicy::Warn && acc.duplicate_pk_count > 0 {
        findings.push(Finding {
            rule_id: "diff.duplicate_pk".to_owned(),
            severity: Severity::Warning,
            column: None,
            message: format!(
                "{} duplicate primary key occurrence(s) detected",
                acc.duplicate_pk_count
            ),
            location: None,
        });
    }

    let total_diffs = acc
        .added
        .saturating_add(acc.removed)
        .saturating_add(acc.modified);
    let denom_rows = left_meta.total_rows.max(right_meta.total_rows);
    let exceeds_threshold = match opts.max_diff {
        Some(th) => th.exceeds(total_diffs, denom_rows),
        None => total_diffs > 0,
    };

    let evaluated_attr_cols: HashSet<&str> = if is_keyless_multiset {
        HashSet::new()
    } else {
        plan.value_columns
            .iter()
            .map(|c| c.canonical_name.as_str())
            .collect()
    };
    let (expect_results, expect_findings, expect_failed) = if let Some(exp) = &opts.expect {
        evaluate_expectations(
            exp,
            ExpectationCounts {
                left_rows: left_meta.total_rows,
                right_rows: right_meta.total_rows,
                matched_rows,
                acc: &acc,
            },
            &phase2.column_attribution,
            &phase2.column_attribution_details,
            &global_metric_sums,
            &evaluated_attr_cols,
        )
    } else {
        (Vec::new(), Vec::new(), false)
    };
    findings.extend(expect_findings);

    let strict_schema_error = opts.strict && report_schema_diff.has_lossy_or_tz_warnings();
    let outcome = if strict_schema_error {
        ExitOutcome::Error
    } else if exceeds_threshold {
        findings.push(Finding {
            rule_id: "diff.row_changes".to_owned(),
            severity: Severity::Error,
            column: None,
            message: format!(
                "detected {} row change(s) (added={}, removed={}, modified={})",
                total_diffs, acc.added, acc.removed, acc.modified
            ),
            location: None,
        });
        ExitOutcome::Finding
    } else if expect_failed {
        ExitOutcome::Finding
    } else {
        ExitOutcome::Clean
    };

    Ok(DiffReport {
        left_uri: left_meta.uri,
        right_uri: right_meta.uri,
        against_snap: None,
        key_columns: effective_keys,
        schema_mode: opts.schema_mode,
        left_files: left_meta.total_files,
        right_files: right_meta.total_files,
        left_rows: left_meta.total_rows,
        right_rows: right_meta.total_rows,
        added: acc.added,
        removed: acc.removed,
        modified: acc.modified,
        within_tolerance_rows: phase2.within_tolerance_rows,
        exported_diff_path,
        exported_diff_rows,
        pruned_files,
        pruned_row_groups,
        pruned_rows,
        scan_path,
        memory_limit_resolved_bytes: opts.budget.total_bytes(),
        memory_limit_source: String::new(),
        spill_triggered,
        l2_spill_triggered,
        duplicate_pk_count: acc.duplicate_pk_count,
        left_duplicate_pk_count: acc.left_duplicate_pk_count,
        right_duplicate_pk_count: acc.right_duplicate_pk_count,
        left_duplicate_pk_samples: left_dup_samples,
        right_duplicate_pk_samples: right_dup_samples,
        left_duplicate_stats: left_dup_stats,
        right_duplicate_stats: right_dup_stats,
        canonicalized_float_count,
        baseline_hash_only: false,
        schema_diff: report_schema_diff,
        attribution_mode: phase2.attribution_mode,
        column_attribution: phase2.column_attribution,
        column_attribution_details: phase2.column_attribution_details,
        segment_attribution: phase2.segment_attribution,
        samples: phase2.samples,
        metadata_diff,
        pruning_disabled_reason,
        expect_results,
        shapley_attributions,
        transition_matrix: phase2.transition_matrix,
        keyless: is_keyless_multiset,
        iblt_fast_path,
        page_skip,
        vector_diff: phase2.vector_diff,
        triage_pack_path,
        triage_pack_rows,
        dirty_keys_path,
        dirty_key_count,
        findings,
        outcome,
    })
}

async fn diff_against_snap(
    snap_path: &Path,
    right: &dyn LakeSource,
    opts: &DiffOptions,
) -> Result<DiffReport> {
    let right_meta = right.snapshot_meta_for_diff().await?;
    let right_dl = right.ducklake_diff_metadata();

    let effective_keys = if opts.key_columns.is_empty() {
        if right_dl.is_some_and(|m| m.supports_row_id_key) {
            vec![DUCKLAKE_ROW_ID_COL.to_owned()]
        } else {
            return Err(LakeDiffError::InvalidContract(
                "diff requires --key <columns> for non-DuckLake sources".to_owned(),
            ));
        }
    } else {
        opts.key_columns.clone()
    };

    let ignored: HashSet<&str> = opts.ignore_columns.iter().map(String::as_str).collect();
    let mut key_set: HashSet<&str> = HashSet::with_capacity(effective_keys.len());
    for k in &effective_keys {
        if !key_set.insert(k.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "duplicate key column `{k}`"
            )));
        }
        if ignored.contains(k.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "key column `{k}` cannot be ignored"
            )));
        }
    }

    let raw_right_schema = right_meta
        .arrow_schema
        .as_deref()
        .cloned()
        .unwrap_or_else(Schema::empty);
    let right_col_names: Vec<String> = raw_right_schema
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    let effective_ignore_columns = crate::tier0_meta::resolve_effective_ignore_columns(
        &right_col_names,
        &opts.select_columns,
        &opts.ignore_columns,
        &opts.key_columns,
        &opts.renames,
    )?;

    let ignored_set: HashSet<&str> = effective_ignore_columns
        .iter()
        .map(String::as_str)
        .collect();
    let has_variant = raw_right_schema
        .fields()
        .iter()
        .any(|f| !ignored_set.contains(f.name().as_str()) && is_variant_field(f));
    let snap_reader = SnapReader::open_with_variant(snap_path, has_variant)?;

    let expected_key_fp = key_fingerprint(&effective_keys);
    if snap_reader.header().key_fingerprint != expected_key_fp {
        return Err(LakeDiffError::InvalidContract(format!(
            "snapshot key fingerprint mismatch (expected 0x{expected_key_fp:032x}, snapshot has 0x{:032x})",
            snap_reader.header().key_fingerprint
        )));
    }
    let align_opts = SchemaAlignOptions {
        mode: opts.schema_mode,
        ignore_columns: effective_ignore_columns.clone(),
        renames: opts.renames.clone(),
        coerce_naive_utc: opts.coerce_naive_utc,
    };
    validate_renames(&raw_right_schema, &align_opts)?;

    let right_schema_fp =
        schema_fingerprint(&raw_right_schema, &effective_ignore_columns, &opts.renames);

    let mut findings = Vec::new();
    if snap_reader.header().schema_fingerprint != right_schema_fp {
        if opts.schema_mode == SchemaMode::Intersect {
            return Err(LakeDiffError::Unsupported(
                "`--schema-mode intersect` is not supported with `--against <.snap>` when the target schema differs from the snapshot baseline because `.snap` stores whole-row hashes without per-column hashes; use `--ignore-columns` instead"
                    .to_owned(),
            ));
        }
        if opts.schema_mode == SchemaMode::Strict {
            findings.push(Finding {
                rule_id: "diff.snap_schema_mismatch".to_owned(),
                severity: Severity::Error,
                column: None,
                message: format!(
                    "snapshot schema fingerprint mismatch under Strict mode (snapshot 0x{:032x} != target 0x{right_schema_fp:032x})",
                    snap_reader.header().schema_fingerprint
                ),
                location: None,
            });
            let schema_diff = diff_schemas(
                &raw_right_schema,
                &raw_right_schema,
                &SchemaAlignOptions {
                    mode: opts.schema_mode,
                    ignore_columns: opts.ignore_columns.clone(),
                    renames: BTreeMap::new(),
                    coerce_naive_utc: opts.coerce_naive_utc,
                },
            );
            return Ok(DiffReport {
                left_uri: snap_path.display().to_string(),
                right_uri: right_meta.uri,
                against_snap: Some(snap_path.display().to_string()),
                key_columns: effective_keys,
                schema_mode: opts.schema_mode,
                left_files: 0,
                right_files: right_meta.total_files,
                left_rows: snap_reader.header().row_count,
                right_rows: right_meta.total_rows,
                added: 0,
                removed: 0,
                modified: 0,
                within_tolerance_rows: 0,
                exported_diff_path: None,
                exported_diff_rows: 0,
                pruned_files: 0,
                pruned_row_groups: 0,
                pruned_rows: 0,
                scan_path: String::new(),
                memory_limit_resolved_bytes: opts.budget.total_bytes(),
                memory_limit_source: String::new(),
                spill_triggered: false,
                l2_spill_triggered: false,
                duplicate_pk_count: 0,
                left_duplicate_pk_count: 0,
                right_duplicate_pk_count: 0,
                left_duplicate_pk_samples: Vec::new(),
                right_duplicate_pk_samples: Vec::new(),
                left_duplicate_stats: None,
                right_duplicate_stats: None,
                canonicalized_float_count: 0,
                baseline_hash_only: true,
                schema_diff,
                attribution_mode: AttributionMode::Exact,
                column_attribution: BTreeMap::new(),
                column_attribution_details: Vec::new(),
                segment_attribution: Vec::new(),
                samples: Vec::new(),
                metadata_diff: Vec::new(),
                pruning_disabled_reason: None,
                expect_results: Vec::new(),
                shapley_attributions: Vec::new(),
                transition_matrix: Vec::new(),
                keyless: false,
                iblt_fast_path: false,
                page_skip: None,
                vector_diff: Vec::new(),
                triage_pack_path: None,
                triage_pack_rows: 0,
                dirty_keys_path: None,
                dirty_key_count: None,
                findings,
                outcome: ExitOutcome::Finding,
            });
        }
        findings.push(Finding {
            rule_id: "diff.snap_schema_mismatch".to_owned(),
            severity: Severity::Warning,
            column: None,
            message: format!(
                "target schema fingerprint (0x{right_schema_fp:032x}) differs from snapshot baseline (0x{:032x})",
                snap_reader.header().schema_fingerprint
            ),
            location: None,
        });
    }

    let align_right_schema = if effective_keys.iter().any(|k| k == DUCKLAKE_ROW_ID_COL)
        && right_dl.is_some_and(|m| m.supports_row_id_key)
    {
        append_ducklake_row_id_field(&raw_right_schema)
    } else {
        raw_right_schema.clone()
    };

    let plan = build_snap_right_plan(&align_right_schema, &effective_keys, opts)?;
    let mut right_scan_opts = ScanOptions::with_budget(Arc::clone(&opts.budget));
    right_scan_opts.projected_columns = Some(collect_projected_columns(&plan, false));
    right_scan_opts.force_path = opts.test_force_path;
    right_scan_opts.max_window_rows = opts.test_max_window_rows;

    let right_fp = right
        .scan_footprint(right_scan_opts.projected_columns.as_deref())
        .await?;
    let right_uses_path_b = should_use_one_col_path(right_fp, &right_scan_opts);
    let scan_path = if right_uses_path_b {
        "path_b".to_owned()
    } else {
        "path_a".to_owned()
    };
    let min_headroom = SPILL_MIN_RESERVE.saturating_add(if right_uses_path_b {
        opts.budget.path_b_reserve_bytes()
    } else {
        0
    });

    let max_rows = max_in_mem_rows(
        opts.budget.state_limit(),
        std::mem::size_of::<InFlightRecord>(),
        IN_MEM_FIXED_OVERHEAD_BYTES,
    );
    let l2_threshold = (opts.budget.state_limit() / 2)
        .min(opts.l2_threshold_bytes)
        .max(InFlightRecord::BYTE_LEN);

    let mut acc = DiffAccumulator::new(opts);
    let mut canonicalized_float_count = 0u64;
    let mut spill_triggered = false;
    let mut l2_spill_triggered = false;

    let can_try_ram = !opts.force_spill
        && max_rows > 0
        && usize::try_from(right_meta.total_rows).is_ok_and(|n| n <= max_rows);

    let mut right_vec: Vec<InFlightRecord> = Vec::new();
    let mut right_guard = StateBudgetGuard::new(Arc::clone(&opts.budget));
    let mut spill_writer: Option<RecordSpillWriter<32>> = None;

    if can_try_ram {
        let cap = right_meta.total_rows as usize;
        let bytes = cap.saturating_mul(std::mem::size_of::<InFlightRecord>());
        let avail = opts
            .budget
            .state_limit()
            .saturating_sub(opts.budget.state_used());
        if avail >= bytes.saturating_add(min_headroom)
            && right_guard.try_reserve(bytes)
            && right_vec.try_reserve_exact(cap).is_ok()
        {
            // Reserved in RAM.
        } else {
            right_guard.release_all();
            spill_triggered = true;
            spill_writer = Some(RecordSpillWriter::<32>::new_temp(Some(Arc::clone(
                &opts.budget,
            )))?);
        }
    } else {
        spill_triggered = true;
        spill_writer = Some(RecordSpillWriter::<32>::new_temp(Some(Arc::clone(
            &opts.budget,
        )))?);
    }

    let hash_plan = Arc::new(CompiledHashPlan::from_alignment(&plan, false));
    let mut right_rx = right.open_hashed_scan(right_scan_opts.clone(), hash_plan)?;

    while let Some(chunk_res) = right_rx.recv().await {
        let chunk = chunk_res?;
        canonicalized_float_count =
            canonicalized_float_count.saturating_add(chunk.canonicalized_float_count);
        let mut records = chunk.records;
        if records.is_empty() {
            continue;
        }
        if let Some(writer) = spill_writer.as_ref() {
            let mut batcher = writer.local_batcher();
            for rec in records.drain(..) {
                batcher.push(rec)?;
            }
            batcher.flush()?;
        } else if right_vec.len().saturating_add(records.len()) <= right_vec.capacity() {
            right_vec.extend(records);
        } else {
            let needed = right_vec.len().saturating_add(records.len());
            let mut grew = false;
            if needed <= max_rows {
                let target_cap = (right_vec.capacity().max(64) * 2).min(max_rows).max(needed);
                let delta = (target_cap - right_vec.capacity())
                    .saturating_mul(std::mem::size_of::<InFlightRecord>());
                let avail = opts
                    .budget
                    .state_limit()
                    .saturating_sub(opts.budget.state_used());
                if avail >= delta.saturating_add(min_headroom)
                    && right_guard.try_reserve(delta)
                    && right_vec
                        .try_reserve_exact(target_cap - right_vec.len())
                        .is_ok()
                {
                    right_vec.append(&mut records);
                    grew = true;
                } else {
                    right_guard.release_all();
                }
            }
            if !grew {
                spill_triggered = true;
                let writer = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&opts.budget)))?;
                {
                    let mut batcher = writer.local_batcher();
                    for rec in right_vec.drain(..) {
                        batcher.push(rec)?;
                    }
                    for rec in records.drain(..) {
                        batcher.push(rec)?;
                    }
                    batcher.flush()?;
                }
                right_vec = Vec::new();
                right_guard.release_all();
                spill_writer = Some(writer);
            }
        }
    }
    drop(right_rx);

    if let Some(writer) = spill_writer {
        let right_reader = writer.finish()?;
        let mut right_buf: Vec<InFlightRecord> = Vec::new();
        let mut snap_l2_buf: Vec<SnapRecord> = Vec::new();
        let mut snap_grp: Vec<SnapRecord> = Vec::new();

        let in_mem_l2_cap = (opts.budget.state_limit() / 2).max(InFlightRecord::BYTE_LEN * 2);
        for b in 0..NUM_BUCKETS {
            let snap_count = snap_reader.bucket_meta(b)?.row_count;
            let right_bytes =
                usize::try_from(try_file_len(&right_reader.bucket_path(b))?).unwrap_or(usize::MAX);
            if snap_count == 0 && right_bytes == 0 {
                continue;
            }
            if right_bytes > l2_threshold {
                l2_spill_triggered = true;
            }
            if right_bytes > l2_threshold && right_bytes > in_mem_l2_cap {
                let snap_l2_writer =
                    RecordSpillWriter::<24>::new_temp(Some(Arc::clone(&opts.budget)))?;
                {
                    let mut batcher = snap_l2_writer.local_batcher();
                    for rec_res in snap_reader.iter_bucket(b)? {
                        batcher.push(L2SnapRecord(rec_res?))?;
                    }
                    batcher.flush()?;
                }
                let snap_l2_reader = snap_l2_writer.finish()?;

                let right_l2_writer =
                    RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&opts.budget)))?;
                {
                    let mut batcher = right_l2_writer.local_batcher();
                    right_reader.for_each_bucket_record::<InFlightRecord, _>(b, |rec| {
                        batcher.push(L2Record(rec))
                    })?;
                    batcher.flush()?;
                }
                let right_l2_reader = right_l2_writer.finish()?;

                for b2 in 0..NUM_BUCKETS {
                    snap_l2_buf.clear();
                    right_buf.clear();
                    snap_l2_reader.read_bucket_into::<SnapRecord>(b2, &mut snap_l2_buf)?;
                    right_l2_reader.read_bucket_into::<InFlightRecord>(b2, &mut right_buf)?;
                    if snap_l2_buf.is_empty() && right_buf.is_empty() {
                        continue;
                    }
                    snap_l2_buf.sort_unstable_by_key(|s| (s.pk_hash, s.val_hash));
                    sort_records_in_place(&mut right_buf);
                    merge_join_snap_slice(&snap_l2_buf, &right_buf, &mut acc)?;
                }
            } else {
                right_buf.clear();
                right_reader.read_bucket_into(b, &mut right_buf)?;
                sort_records_in_place(&mut right_buf);
                let mut iter = snap_reader.iter_bucket(b)?;
                merge_join_snap_stream(&mut iter, &mut snap_grp, &right_buf, &mut acc)?;
            }
        }
    } else {
        sort_records_in_place(&mut right_vec);
        let mut snap_grp: Vec<SnapRecord> = Vec::new();
        let mut cursor = 0usize;
        for b in 0..NUM_BUCKETS {
            let end =
                cursor + right_vec[cursor..].partition_point(|r| (r.l1_bucket() as usize) <= b);
            let snap_count = snap_reader.bucket_meta(b)?.row_count;
            if snap_count > 0 || cursor < end {
                let mut iter = snap_reader.iter_bucket(b)?;
                merge_join_snap_stream(
                    &mut iter,
                    &mut snap_grp,
                    &right_vec[cursor..end],
                    &mut acc,
                )?;
            }
            cursor = end;
        }
        drop(right_vec);
        right_guard.release_all();
    }

    let samples = hydrate_phase2_against_snap(
        right,
        &right_meta,
        &right_scan_opts,
        right_fp,
        &plan,
        opts,
        &acc,
    )
    .await?;

    if opts.write_diff.is_some() && acc.modified > 0 {
        return Err(LakeDiffError::InvalidContract(
            "--write-diff cannot export modified rows in --against snapshot mode because baseline left values are not stored in .snap files"
                .to_owned(),
        ));
    }
    let snap_est_row_bytes = if right_fp.est_row_bytes > 0 {
        right_fp.est_row_bytes
    } else {
        right_meta.est_row_bytes
    };
    let exports = stream_exports(
        opts,
        None,
        right,
        Some(&align_right_schema),
        &align_right_schema,
        &plan,
        ExportStreams {
            added: acc.take_export_added_stream()?,
            removed: acc.take_export_removed_stream()?,
            modified: None,
            modified_snap: acc.take_export_mod_snap_stream()?,
        },
        snap_est_row_bytes,
        None,
    )
    .await?;
    let (exported_diff_path, exported_diff_rows) = match exports.diff {
        Some((p, rows)) => (Some(p), rows),
        None => (None, 0),
    };
    let (dirty_keys_path, dirty_key_count) = match exports.dirty {
        Some((p, rows)) => (Some(p), Some(rows)),
        None => (None, None),
    };
    let left_dup_samples = hydrate_dup_samples(
        None,
        Some(right),
        &plan,
        &acc.left_dup_side.top,
        &opts.budget,
    )
    .await?;
    let right_dup_samples = hydrate_dup_samples(
        None,
        Some(right),
        &plan,
        &acc.right_dup_side.top,
        &opts.budget,
    )
    .await?;

    if opts.on_dup == OnDupPolicy::Warn && acc.duplicate_pk_count > 0 {
        findings.push(Finding {
            rule_id: "diff.duplicate_pk".to_owned(),
            severity: Severity::Warning,
            column: None,
            message: format!(
                "{} duplicate primary key occurrence(s) detected",
                acc.duplicate_pk_count
            ),
            location: None,
        });
    }

    if acc.removed > 0 {
        findings.push(Finding {
            rule_id: "diff.snap_hash_only_removed".to_owned(),
            severity: Severity::Info,
            column: None,
            message: format!(
                "{} removed row(s) reported as snapshot hashes only (hash-only; baseline file unavailable)",
                acc.removed
            ),
            location: None,
        });
    }

    let left_rows = snap_reader.header().row_count;
    if let Some(f) = crate::tier0_meta::check_page_rss_hazard(
        &right_meta,
        opts.budget.scan_limit(),
        Some("right"),
    ) {
        findings.push(f);
    }
    let matched_rows = left_rows
        .saturating_sub(acc.removed)
        .min(right_meta.total_rows.saturating_sub(acc.added));
    let empty_col_attr = BTreeMap::new();
    let empty_sums = BTreeMap::new();
    let (expect_results, expect_findings, expect_failed) = if let Some(exp) = &opts.expect {
        if !exp.forbid_changes_on.is_empty()
            || !exp.max_val_to_null_pct.is_empty()
            || !exp.max_null_to_val_pct.is_empty()
            || !exp.max_sum_delta_pct.is_empty()
            || !exp.max_abs_sum_delta.is_empty()
        {
            return Err(LakeDiffError::Unsupported(
                "column-level --expect rules are not supported with --against <.snap>".to_owned(),
            ));
        }
        let empty_eval = HashSet::new();
        evaluate_expectations(
            exp,
            ExpectationCounts {
                left_rows,
                right_rows: right_meta.total_rows,
                matched_rows,
                acc: &acc,
            },
            &empty_col_attr,
            &[],
            &empty_sums,
            &empty_eval,
        )
    } else {
        (Vec::new(), Vec::new(), false)
    };
    findings.extend(expect_findings);

    let total_diffs = acc
        .added
        .saturating_add(acc.removed)
        .saturating_add(acc.modified);
    let denom_rows = left_rows.max(right_meta.total_rows);
    let exceeds_threshold = match opts.max_diff {
        Some(th) => th.exceeds(total_diffs, denom_rows),
        None => total_diffs > 0,
    };

    let outcome = if exceeds_threshold {
        findings.push(Finding {
            rule_id: "diff.row_changes".to_owned(),
            severity: Severity::Error,
            column: None,
            message: format!(
                "detected {} row change(s) (added={}, removed={}, modified={})",
                total_diffs, acc.added, acc.removed, acc.modified
            ),
            location: None,
        });
        ExitOutcome::Finding
    } else if expect_failed {
        ExitOutcome::Finding
    } else {
        ExitOutcome::Clean
    };

    let attribution_mode = if acc.modified == 0 {
        AttributionMode::Exact
    } else {
        AttributionMode::Sampled
    };

    let schema_diff = diff_schemas(
        &raw_right_schema,
        &raw_right_schema,
        &SchemaAlignOptions {
            mode: opts.schema_mode,
            ignore_columns: opts.ignore_columns.clone(),
            renames: BTreeMap::new(),
            coerce_naive_utc: opts.coerce_naive_utc,
        },
    );

    let (left_dup_stats, right_dup_stats) = if opts.on_dup == OnDupPolicy::Error {
        (None, None)
    } else {
        (
            Some(dup_stats(
                &effective_keys,
                left_rows,
                acc.left_duplicate_pk_count,
                &acc.left_dup_side,
            )),
            Some(dup_stats(
                &effective_keys,
                right_meta.total_rows,
                acc.right_duplicate_pk_count,
                &acc.right_dup_side,
            )),
        )
    };

    Ok(DiffReport {
        left_uri: snap_path.display().to_string(),
        right_uri: right_meta.uri,
        against_snap: Some(snap_path.display().to_string()),
        key_columns: effective_keys,
        schema_mode: opts.schema_mode,
        left_files: 0,
        right_files: right_meta.total_files,
        left_rows,
        right_rows: right_meta.total_rows,
        added: acc.added,
        removed: acc.removed,
        modified: acc.modified,
        within_tolerance_rows: 0,
        exported_diff_path,
        exported_diff_rows,
        pruned_files: 0,
        pruned_row_groups: 0,
        pruned_rows: 0,
        scan_path,
        memory_limit_resolved_bytes: opts.budget.total_bytes(),
        memory_limit_source: String::new(),
        spill_triggered,
        l2_spill_triggered,
        duplicate_pk_count: acc.duplicate_pk_count,
        left_duplicate_pk_count: acc.left_duplicate_pk_count,
        right_duplicate_pk_count: acc.right_duplicate_pk_count,
        left_duplicate_pk_samples: left_dup_samples,
        right_duplicate_pk_samples: right_dup_samples,
        left_duplicate_stats: left_dup_stats,
        right_duplicate_stats: right_dup_stats,
        canonicalized_float_count,
        baseline_hash_only: true,
        schema_diff,
        attribution_mode,
        column_attribution: BTreeMap::new(),
        column_attribution_details: Vec::new(),
        segment_attribution: Vec::new(),
        samples,
        metadata_diff: Vec::new(),
        pruning_disabled_reason: None,
        expect_results,
        shapley_attributions: Vec::new(),
        transition_matrix: Vec::new(),
        keyless: false,
        iblt_fast_path: false,
        page_skip: None,
        vector_diff: Vec::new(),
        triage_pack_path: None,
        triage_pack_rows: 0,
        dirty_keys_path,
        dirty_key_count,
        findings,
        outcome,
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_in_memory_probe_skip(
    left: &dyn LakeSource,
    right: &dyn LakeSource,
    left_scan_opts: &ScanOptions,
    right_scan_opts: &ScanOptions,
    plan: &Arc<SchemaAlignmentPlan>,
    left_is_build: bool,
    est_build_rows: usize,
    est_probe_rows: usize,
    max_rows: usize,
    l2_threshold: usize,
    est_row_bytes: usize,
    any_path_b: bool,
    opts: &DiffOptions,
    canonicalized_float_count: &mut u64,
    acc: &mut DiffAccumulator,
    spill_triggered: &mut bool,
    l2_spill_triggered: &mut bool,
) -> Result<bool> {
    let bitset_words = est_build_rows.div_ceil(64);
    let total_reserve = in_memory_build_bytes(est_build_rows);
    let min_headroom = SPILL_MIN_RESERVE.saturating_add(if any_path_b {
        opts.budget.path_b_reserve_bytes()
    } else {
        0
    });

    let mut build_guard = StateBudgetGuard::new(Arc::clone(&opts.budget));
    let avail = opts
        .budget
        .state_limit()
        .saturating_sub(opts.budget.state_used());
    if !in_memory_fits(avail, est_build_rows, est_probe_rows, min_headroom)
        || !build_guard.try_reserve(total_reserve)
    {
        return Ok(false);
    }

    let mut build_vec: Vec<InFlightRecord> = Vec::new();
    if build_vec.try_reserve_exact(est_build_rows).is_err() {
        return Ok(false);
    }
    let mut visited: Vec<AtomicU64> = Vec::new();
    if visited.try_reserve_exact(bitset_words).is_err() {
        return Ok(false);
    }
    visited.resize_with(bitset_words, || AtomicU64::new(0));

    let (build_src, mut build_opts, probe_src, mut probe_opts) = if left_is_build {
        (left, left_scan_opts.clone(), right, right_scan_opts.clone())
    } else {
        (right, right_scan_opts.clone(), left, left_scan_opts.clone())
    };
    if total_reserve > (opts.budget.state_limit() * 3) / 4
        && opts.budget.total_bytes() <= 128 * 1024 * 1024
    {
        build_opts.max_concurrent_readers = Some(1);
        probe_opts.max_concurrent_readers = Some(1);
    } else if total_reserve > opts.budget.state_limit() / 2
        && opts.budget.total_bytes() <= 192 * 1024 * 1024
    {
        build_opts.max_concurrent_readers =
            Some(build_opts.max_concurrent_readers.map_or(2, |n| n.min(2)));
        probe_opts.max_concurrent_readers =
            Some(probe_opts.max_concurrent_readers.map_or(2, |n| n.min(2)));
    }

    let workers = parallel_hash_workers(&opts.budget, est_row_bytes);
    let build_hash_plan = Arc::new(CompiledHashPlan::from_alignment(plan, left_is_build));
    let mut build_rx = build_src.open_hashed_scan(build_opts, build_hash_plan)?;

    while let Some(chunk_res) = build_rx.recv().await {
        let chunk = chunk_res?;
        *canonicalized_float_count =
            canonicalized_float_count.saturating_add(chunk.canonicalized_float_count);
        let mut records = chunk.records;
        if records.is_empty() {
            continue;
        }
        if build_vec.len().saturating_add(records.len()) <= build_vec.capacity() {
            build_vec.extend(records);
        } else {
            let needed = build_vec.len().saturating_add(records.len());
            let mut grew = false;
            if needed <= max_rows {
                let target_cap = (build_vec.capacity().max(64) * 2).min(max_rows).max(needed);
                let new_rec_bytes =
                    target_cap.saturating_mul(std::mem::size_of::<InFlightRecord>());
                let old_rec_bytes = build_vec
                    .capacity()
                    .saturating_mul(std::mem::size_of::<InFlightRecord>());
                let new_bs_words = target_cap.div_ceil(64);
                let new_bs_bytes = new_bs_words.saturating_mul(std::mem::size_of::<AtomicU64>());
                let old_bs_bytes = visited
                    .len()
                    .saturating_mul(std::mem::size_of::<AtomicU64>());
                let delta = new_rec_bytes
                    .saturating_add(new_bs_bytes)
                    .saturating_sub(old_rec_bytes.saturating_add(old_bs_bytes));
                let avail = opts
                    .budget
                    .state_limit()
                    .saturating_sub(opts.budget.state_used());
                if avail >= delta.saturating_add(min_headroom)
                    && build_guard.try_reserve(delta)
                    && build_vec
                        .try_reserve_exact(target_cap - build_vec.len())
                        .is_ok()
                {
                    visited.resize_with(new_bs_words, || AtomicU64::new(0));
                    build_vec.append(&mut records);
                    grew = true;
                }
            }
            if !grew {
                *spill_triggered = true;
                drop(visited);
                let writer = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&opts.budget)))?;
                {
                    let mut batcher = writer.local_batcher();
                    for rec in build_vec.drain(..) {
                        batcher.push(rec)?;
                    }
                    for rec in records.drain(..) {
                        batcher.push(rec)?;
                    }
                    batcher.flush()?;
                }
                drop(build_vec);
                build_guard.release_all();
                finish_spill_after_build_overflow(
                    build_rx,
                    writer,
                    probe_src,
                    &probe_opts,
                    plan,
                    left_is_build,
                    l2_threshold,
                    opts,
                    canonicalized_float_count,
                    acc,
                    l2_spill_triggered,
                )
                .await?;
                return Ok(true);
            }
        }
    }
    drop(build_rx);

    visited.resize_with(build_vec.len().div_ceil(64), || AtomicU64::new(0));
    let bucket_offsets = partition_and_parallel_sort(&mut build_vec, workers);

    if opts.on_dup == OnDupPolicy::Error
        && let Some(dup_w) = build_vec.windows(2).find(|w| w[0].pk_hash == w[1].pk_hash)
    {
        return Err(LakeDiffError::InvalidContract(format!(
            "duplicate primary key detected for pk_hash 0x{:032x}",
            dup_w[0].pk_hash
        )));
    }

    let probe_hash_plan = Arc::new(CompiledHashPlan::from_alignment(plan, !left_is_build));
    let mut probe_pending: Vec<InFlightRecord> = Vec::new();
    let mut probe_guard = StateBudgetGuard::new(Arc::clone(&opts.budget));
    let mut probe_writer: Option<RecordSpillWriter<32>> = None;
    let contested = AtomicBool::new(false);
    // Probes `rec`; true when it found no build row to claim.
    let unmatched = |rec: InFlightRecord| match try_match_probe_record(
        &build_vec,
        &bucket_offsets,
        &visited,
        rec,
    ) {
        ProbeMatch::Matched => false,
        ProbeMatch::Unmatched => true,
        ProbeMatch::Contested => {
            contested.store(true, AtomicOrdering::Relaxed);
            true
        }
    };

    // First pass: claim identical build rows while probing. If the probe side holds more
    // copies of some row than the build side, arrival order would pick which copies pair, so
    // a second pass collects every probe row unclaimed and the merge below pairs all copies by
    // location, as the spilled merge does. The first pass is always read to the end: it alone
    // counts canonicalized floats and feeds the scan observer, so the second pass does neither.
    let mut claim = true;
    loop {
        let mut pass_opts = probe_opts.clone();
        if !claim {
            pass_opts.batch_observer = None;
        }
        let mut probe_rx = probe_src.open_hashed_scan(pass_opts, Arc::clone(&probe_hash_plan))?;
        while let Some(chunk_res) = probe_rx.recv().await {
            let chunk = chunk_res?;
            if claim {
                *canonicalized_float_count =
                    canonicalized_float_count.saturating_add(chunk.canonicalized_float_count);
            }
            let mut records = chunk.records;
            if records.is_empty() || contested.load(AtomicOrdering::Relaxed) {
                continue;
            }
            // Rows left unclaimed, in arrival order. Claiming is parallel even once the
            // unclaimed rows spill: when the build side fills the budget, every remaining
            // probe chunk goes that way.
            let unclaimed: Vec<Vec<InFlightRecord>> = if !claim {
                vec![records]
            } else if records.len() >= 1024 && workers > 1 {
                let chunk_len = records.len().div_ceil(workers).max(1);
                let num_chunks = records.len().div_ceil(chunk_len);
                let mut per_worker: Vec<Vec<InFlightRecord>> = vec![Vec::new(); num_chunks];
                let unmatched = &unmatched;
                std::thread::scope(|scope| {
                    for (slice, out) in records.chunks(chunk_len).zip(per_worker.iter_mut()) {
                        scope.spawn(move || {
                            out.extend(slice.iter().copied().filter(|&rec| unmatched(rec)));
                        });
                    }
                });
                per_worker
            } else {
                records.retain(|&rec| unmatched(rec));
                vec![records]
            };
            let unclaimed = unclaimed.into_iter().flatten();
            if let Some(writer) = probe_writer.as_ref() {
                let mut batcher = writer.local_batcher();
                for rec in unclaimed {
                    batcher.push(rec)?;
                }
                batcher.flush()?;
            } else {
                push_unmatched_probe_records(
                    unclaimed,
                    &mut probe_pending,
                    &mut probe_guard,
                    &mut probe_writer,
                    spill_triggered,
                    min_headroom,
                    &opts.budget,
                )?;
            }
        }
        drop(probe_rx);
        if !(claim && contested.swap(false, AtomicOrdering::Relaxed)) {
            break;
        }
        claim = false;
        for word in &visited {
            word.store(0, AtomicOrdering::Relaxed);
        }
        probe_pending = Vec::new();
        probe_guard.release_all();
        probe_writer = None;
    }

    if let Some(writer) = probe_writer {
        let probe_reader = writer.finish()?;
        let mut probe_buf: Vec<InFlightRecord> = Vec::new();
        let in_mem_l2_cap = (opts.budget.state_limit() / 2).max(InFlightRecord::BYTE_LEN * 2);
        let mut b_cursor = 0usize;

        for b in 0..NUM_BUCKETS {
            let b_end =
                b_cursor + build_vec[b_cursor..].partition_point(|r| (r.l1_bucket() as usize) <= b);
            let probe_bytes =
                usize::try_from(try_file_len(&probe_reader.bucket_path(b))?).unwrap_or(usize::MAX);
            if b_cursor == b_end && probe_bytes == 0 {
                b_cursor = b_end;
                continue;
            }

            if probe_bytes > l2_threshold {
                *l2_spill_triggered = true;
            }
            if probe_bytes > l2_threshold && probe_bytes > in_mem_l2_cap {
                let probe_l2_writer =
                    RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&opts.budget)))?;
                {
                    let mut batcher = probe_l2_writer.local_batcher();
                    probe_reader.for_each_bucket_record::<InFlightRecord, _>(b, |rec| {
                        batcher.push(L2Record(rec))
                    })?;
                    batcher.flush()?;
                }
                let probe_l2_reader = probe_l2_writer.finish()?;

                let mut l2_cursor = b_cursor;
                for b2 in 0..NUM_BUCKETS {
                    let l2_end = l2_cursor
                        + build_vec[l2_cursor..b_end]
                            .partition_point(|r| (r.l2_bucket() as usize) <= b2);
                    probe_buf.clear();
                    probe_l2_reader.read_bucket_into::<InFlightRecord>(b2, &mut probe_buf)?;
                    if l2_cursor < l2_end || !probe_buf.is_empty() {
                        sort_records_in_place(&mut probe_buf);
                        merge_build_with_probe_pending(
                            &build_vec[l2_cursor..l2_end],
                            &visited,
                            l2_cursor,
                            &probe_buf,
                            left_is_build,
                            acc,
                        )?;
                    }
                    l2_cursor = l2_end;
                }
            } else {
                probe_buf.clear();
                probe_reader.read_bucket_into(b, &mut probe_buf)?;
                sort_records_in_place(&mut probe_buf);
                merge_build_with_probe_pending(
                    &build_vec[b_cursor..b_end],
                    &visited,
                    b_cursor,
                    &probe_buf,
                    left_is_build,
                    acc,
                )?;
            }
            b_cursor = b_end;
        }
    } else {
        // l1 buckets are the top pk_hash bits, so this is the same total order, sorted in parallel.
        partition_and_parallel_sort(&mut probe_pending, workers);
        merge_build_with_probe_pending(
            &build_vec,
            &visited,
            0,
            &probe_pending,
            left_is_build,
            acc,
        )?;
        drop(probe_pending);
        probe_guard.release_all();
    }

    drop(visited);
    drop(build_vec);
    build_guard.release_all();
    Ok(true)
}

/// State bytes the in-memory diff reserves up front: `build_rows` records and their visited bitset.
fn in_memory_build_bytes(build_rows: usize) -> usize {
    let bitset_bytes = build_rows
        .div_ceil(64)
        .saturating_mul(std::mem::size_of::<AtomicU64>());
    build_rows
        .saturating_mul(std::mem::size_of::<InFlightRecord>())
        .saturating_add(bitset_bytes)
}

/// Whether the in-memory diff fits in `avail` state bytes. Besides the build side it must hold
/// the probe rows that can never pair (each build row pairs at most one probe row). When those
/// do not fit, the spilled diff is faster than probing and then spilling them: a real 5.1M vs
/// 11.4M-row pair at 256 MiB took 3.5 s that way and 0.7 s spilled.
fn in_memory_fits(avail: usize, build_rows: usize, probe_rows: usize, min_headroom: usize) -> bool {
    let unpairable = probe_rows
        .saturating_sub(build_rows)
        .saturating_mul(std::mem::size_of::<InFlightRecord>());
    avail
        >= in_memory_build_bytes(build_rows)
            .saturating_add(unpairable)
            .saturating_add(min_headroom)
}

#[allow(clippy::too_many_arguments)]
fn push_unmatched_probe_records<I: Iterator<Item = InFlightRecord>>(
    mut unmatched: I,
    probe_pending: &mut Vec<InFlightRecord>,
    probe_guard: &mut StateBudgetGuard,
    probe_writer: &mut Option<RecordSpillWriter<32>>,
    spill_triggered: &mut bool,
    min_headroom: usize,
    budget: &Arc<MemoryBudget>,
) -> Result<()> {
    while let Some(rec) = unmatched.next() {
        if probe_pending.len() < probe_pending.capacity() {
            probe_pending.push(rec);
            continue;
        }
        let target_cap = (probe_pending.capacity().max(256) * 2).max(probe_pending.len() + 1);
        let delta = (target_cap - probe_pending.capacity())
            .saturating_mul(std::mem::size_of::<InFlightRecord>());
        let avail = budget.state_limit().saturating_sub(budget.state_used());
        if avail >= delta.saturating_add(min_headroom)
            && probe_guard.try_reserve(delta)
            && probe_pending
                .try_reserve_exact(target_cap - probe_pending.len())
                .is_ok()
        {
            probe_pending.push(rec);
        } else {
            *spill_triggered = true;
            let writer = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(budget)))?;
            {
                let mut batcher = writer.local_batcher();
                for p in probe_pending.drain(..) {
                    batcher.push(p)?;
                }
                batcher.push(rec)?;
                for rem in unmatched {
                    batcher.push(rem)?;
                }
                batcher.flush()?;
            }
            *probe_pending = Vec::new();
            probe_guard.release_all();
            *probe_writer = Some(writer);
            break;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn finish_spill_after_build_overflow(
    mut remaining_build_rx: mpsc::Receiver<Result<HashedBatchChunk>>,
    build_writer: RecordSpillWriter<32>,
    probe_src: &dyn LakeSource,
    probe_opts: &ScanOptions,
    plan: &Arc<SchemaAlignmentPlan>,
    left_is_build: bool,
    l2_threshold: usize,
    opts: &DiffOptions,
    canonicalized_float_count: &mut u64,
    acc: &mut DiffAccumulator,
    l2_spill_triggered: &mut bool,
) -> Result<()> {
    {
        let mut batcher = build_writer.local_batcher();
        while let Some(chunk_res) = remaining_build_rx.recv().await {
            let chunk = chunk_res?;
            *canonicalized_float_count =
                canonicalized_float_count.saturating_add(chunk.canonicalized_float_count);
            for rec in chunk.records {
                batcher.push(rec)?;
            }
        }
        batcher.flush()?;
    }
    let build_reader = build_writer.finish()?;
    let (probe_reader, probe_canon) =
        spill_side_to_reader(probe_src, probe_opts, plan, !left_is_build, opts).await?;
    *canonicalized_float_count = canonicalized_float_count.saturating_add(probe_canon);

    let (left_reader, right_reader) = if left_is_build {
        (&build_reader, &probe_reader)
    } else {
        (&probe_reader, &build_reader)
    };
    merge_spill_readers(
        left_reader,
        right_reader,
        l2_threshold,
        opts,
        acc,
        l2_spill_triggered,
    )
}

#[allow(clippy::too_many_arguments)]
async fn run_full_spill_diff(
    left: &dyn LakeSource,
    right: &dyn LakeSource,
    left_scan_opts: &ScanOptions,
    right_scan_opts: &ScanOptions,
    left_fp: TableScanFootprint,
    right_fp: TableScanFootprint,
    any_path_b: bool,
    plan: &Arc<SchemaAlignmentPlan>,
    l2_threshold: usize,
    opts: &DiffOptions,
    canonicalized_float_count: &mut u64,
    acc: &mut DiffAccumulator,
    l2_spill_triggered: &mut bool,
) -> Result<()> {
    let scan_limit = opts.budget.scan_limit();
    let max_rg_proj = left_fp
        .max_rg_proj_data_bytes
        .max(right_fp.max_rg_proj_data_bytes);
    let can_concurrent = !any_path_b
        && opts.budget.total_bytes() > 128 * 1024 * 1024
        && opts.budget.state_limit() >= 24 * 1024 * 1024
        && max_rg_proj <= (scan_limit as u64) / 2;

    let (left_reader, right_reader) = if can_concurrent {
        let mut l_opts = left_scan_opts.clone();
        let mut r_opts = right_scan_opts.clone();
        l_opts.scan_budget_bytes = Some(scan_limit / 2);
        r_opts.scan_budget_bytes = Some(scan_limit / 2);
        l_opts.reader_concurrency_divisor = 2;
        r_opts.reader_concurrency_divisor = 2;
        if opts.test_force_path == ScanPathOverride::Auto {
            l_opts.force_path = ScanPathOverride::ForceNormal;
            r_opts.force_path = ScanPathOverride::ForceNormal;
        }
        let ((l_reader, l_canon), (r_reader, r_canon)) = tokio::try_join!(
            spill_side_to_reader(left, &l_opts, plan, true, opts),
            spill_side_to_reader(right, &r_opts, plan, false, opts),
        )?;
        *canonicalized_float_count =
            canonicalized_float_count.saturating_add(l_canon.saturating_add(r_canon));
        (l_reader, r_reader)
    } else {
        let (l_reader, l_canon) =
            spill_side_to_reader(left, left_scan_opts, plan, true, opts).await?;
        *canonicalized_float_count = canonicalized_float_count.saturating_add(l_canon);
        let (r_reader, r_canon) =
            spill_side_to_reader(right, right_scan_opts, plan, false, opts).await?;
        *canonicalized_float_count = canonicalized_float_count.saturating_add(r_canon);
        (l_reader, r_reader)
    };

    merge_spill_readers(
        &left_reader,
        &right_reader,
        l2_threshold,
        opts,
        acc,
        l2_spill_triggered,
    )
}

async fn spill_side_to_reader(
    source: &dyn LakeSource,
    scan_opts: &ScanOptions,
    plan: &Arc<SchemaAlignmentPlan>,
    is_left: bool,
    opts: &DiffOptions,
) -> Result<(RecordSpillReader<32>, u64)> {
    let hash_plan = Arc::new(CompiledHashPlan::from_alignment(plan, is_left));
    let writer = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&opts.budget)))?;
    let mut rx = source.open_hashed_scan(scan_opts.clone(), hash_plan)?;
    let mut total_canon: u64 = 0;

    let mut batcher = writer.local_batcher();
    while let Some(chunk_res) = rx.recv().await {
        let chunk = chunk_res?;
        total_canon = total_canon.saturating_add(chunk.canonicalized_float_count);
        for rec in chunk.records {
            batcher.push(rec)?;
        }
    }
    batcher.flush()?;
    drop(batcher);

    let reader = writer.finish()?;
    Ok((reader, total_canon))
}

fn merge_spill_readers(
    left_reader: &RecordSpillReader<32>,
    right_reader: &RecordSpillReader<32>,
    l2_threshold: usize,
    opts: &DiffOptions,
    acc: &mut DiffAccumulator,
    l2_spill_triggered: &mut bool,
) -> Result<()> {
    let in_mem_l2_cap = (opts.budget.state_limit() / 2).max(InFlightRecord::BYTE_LEN * 2);
    let split16_cap = (opts.budget.state_limit() / 8)
        .max(InFlightRecord::BYTE_LEN * 2)
        .min(in_mem_l2_cap);
    let workers = if opts.budget.state_limit() >= 24 * 1024 * 1024 {
        let raw = parallel_hash_workers(&opts.budget, 0);
        if opts.budget.total_bytes() <= 128 * 1024 * 1024 {
            raw.min(2)
        } else {
            raw
        }
    } else {
        1
    };

    if workers <= 1 {
        let mut left_buf: Vec<InFlightRecord> = Vec::new();
        let mut right_buf: Vec<InFlightRecord> = Vec::new();
        let mut sort_scratch: Vec<InFlightRecord> = Vec::new();
        for b in 0..NUM_BUCKETS {
            let left_bytes =
                usize::try_from(try_file_len(&left_reader.bucket_path(b))?).unwrap_or(usize::MAX);
            let right_bytes =
                usize::try_from(try_file_len(&right_reader.bucket_path(b))?).unwrap_or(usize::MAX);
            if left_bytes == 0 && right_bytes == 0 {
                continue;
            }
            let combined = left_bytes.saturating_add(right_bytes);
            if combined > l2_threshold {
                *l2_spill_triggered = true;
            }
            if combined > l2_threshold && combined > in_mem_l2_cap {
                merge_bucket_l2_disk(
                    left_reader,
                    right_reader,
                    b,
                    opts,
                    &mut left_buf,
                    &mut right_buf,
                    &mut sort_scratch,
                    acc,
                )?;
            } else if combined > split16_cap {
                merge_bucket_split16(
                    left_reader,
                    right_reader,
                    b,
                    &mut left_buf,
                    &mut right_buf,
                    &mut sort_scratch,
                    acc,
                )?;
            } else {
                left_buf.clear();
                right_buf.clear();
                left_reader.read_bucket_into(b, &mut left_buf)?;
                right_reader.read_bucket_into(b, &mut right_buf)?;
                sort_records_with_scratch(&mut left_buf, &mut sort_scratch);
                sort_records_with_scratch(&mut right_buf, &mut sort_scratch);
                merge_join_sorted_slices(&left_buf, &right_buf, acc)?;
            }
        }
        return Ok(());
    }

    let mut left_buf: Vec<InFlightRecord> = Vec::new();
    let mut right_buf: Vec<InFlightRecord> = Vec::new();
    let mut sort_scratch: Vec<InFlightRecord> = Vec::new();
    let mut parallel_buckets: Vec<usize> = Vec::with_capacity(NUM_BUCKETS);
    let mut l2_buckets: Vec<usize> = Vec::new();

    for b in 0..NUM_BUCKETS {
        let left_bytes =
            usize::try_from(try_file_len(&left_reader.bucket_path(b))?).unwrap_or(usize::MAX);
        let right_bytes =
            usize::try_from(try_file_len(&right_reader.bucket_path(b))?).unwrap_or(usize::MAX);
        if left_bytes == 0 && right_bytes == 0 {
            continue;
        }
        let combined = left_bytes.saturating_add(right_bytes);
        if combined > l2_threshold {
            *l2_spill_triggered = true;
        }
        if combined > l2_threshold && combined > in_mem_l2_cap {
            l2_buckets.push(b);
        } else {
            parallel_buckets.push(b);
        }
    }

    if !parallel_buckets.is_empty() {
        run_parallel_bucket_pool(
            left_reader,
            right_reader,
            &parallel_buckets,
            split16_cap,
            workers,
            opts,
            acc,
        )?;
    }
    for b in l2_buckets {
        merge_bucket_l2_disk(
            left_reader,
            right_reader,
            b,
            opts,
            &mut left_buf,
            &mut right_buf,
            &mut sort_scratch,
            acc,
        )?;
    }

    Ok(())
}

fn partition_bucket_into_16(
    reader: &RecordSpillReader<32>,
    bucket: usize,
    dir: &Path,
    prefix: &str,
) -> Result<()> {
    use std::io::Write;
    let mut writers: Vec<std::io::BufWriter<std::fs::File>> = Vec::with_capacity(16);
    for sub in 0..16usize {
        let f = std::fs::File::create(dir.join(format!("{prefix}_{sub}.bin")))?;
        writers.push(std::io::BufWriter::with_capacity(8192, f));
    }
    reader.for_each_bucket_record::<InFlightRecord, _>(bucket, |rec| {
        let sub = ((rec.pk_hash >> 116) & 0xF) as usize;
        writers[sub].write_all(&rec.to_le_bytes())?;
        Ok(())
    })?;
    for w in &mut writers {
        w.flush()?;
    }
    Ok(())
}

fn read_split16_slice(path: &Path, out: &mut Vec<InFlightRecord>) -> Result<()> {
    out.clear();
    let bytes = std::fs::read(path)?;
    out.reserve(bytes.len() / InFlightRecord::BYTE_LEN);
    for raw in bytes.as_chunks::<{ InFlightRecord::BYTE_LEN }>().0 {
        out.push(InFlightRecord::from_le_bytes(raw));
    }
    Ok(())
}

fn merge_bucket_split16(
    left_reader: &RecordSpillReader<32>,
    right_reader: &RecordSpillReader<32>,
    b: usize,
    left_buf: &mut Vec<InFlightRecord>,
    right_buf: &mut Vec<InFlightRecord>,
    sort_scratch: &mut Vec<InFlightRecord>,
    acc: &mut DiffAccumulator,
) -> Result<()> {
    let dir = lakediff_core::spill::SpillDir::create_temp()?;
    partition_bucket_into_16(left_reader, b, dir.path(), "l")?;
    partition_bucket_into_16(right_reader, b, dir.path(), "r")?;
    for sub in 0..16usize {
        read_split16_slice(&dir.path().join(format!("l_{sub}.bin")), left_buf)?;
        read_split16_slice(&dir.path().join(format!("r_{sub}.bin")), right_buf)?;
        if left_buf.is_empty() && right_buf.is_empty() {
            continue;
        }
        sort_records_with_scratch(left_buf, sort_scratch);
        sort_records_with_scratch(right_buf, sort_scratch);
        merge_join_sorted_slices(left_buf, right_buf, acc)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn merge_bucket_l2_disk(
    left_reader: &RecordSpillReader<32>,
    right_reader: &RecordSpillReader<32>,
    b: usize,
    opts: &DiffOptions,
    left_buf: &mut Vec<InFlightRecord>,
    right_buf: &mut Vec<InFlightRecord>,
    sort_scratch: &mut Vec<InFlightRecord>,
    acc: &mut DiffAccumulator,
) -> Result<()> {
    let left_l2_writer = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&opts.budget)))?;
    {
        let mut batcher = left_l2_writer.local_batcher();
        left_reader
            .for_each_bucket_record::<InFlightRecord, _>(b, |r| batcher.push(L2Record(r)))?;
        batcher.flush()?;
    }
    let left_l2_reader = left_l2_writer.finish()?;

    let right_l2_writer = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&opts.budget)))?;
    {
        let mut batcher = right_l2_writer.local_batcher();
        right_reader
            .for_each_bucket_record::<InFlightRecord, _>(b, |r| batcher.push(L2Record(r)))?;
        batcher.flush()?;
    }
    let right_l2_reader = right_l2_writer.finish()?;

    let in_mem_l2_cap = (opts.budget.state_limit() / 2).max(InFlightRecord::BYTE_LEN * 2);

    for b2 in 0..NUM_BUCKETS {
        let left_b2_bytes =
            usize::try_from(try_file_len(&left_l2_reader.bucket_path(b2))?).unwrap_or(usize::MAX);
        let right_b2_bytes =
            usize::try_from(try_file_len(&right_l2_reader.bucket_path(b2))?).unwrap_or(usize::MAX);
        if left_b2_bytes == 0 && right_b2_bytes == 0 {
            continue;
        }
        if left_b2_bytes.saturating_add(right_b2_bytes) > in_mem_l2_cap {
            merge_bucket_external_kway(
                &left_l2_reader,
                &right_l2_reader,
                b2,
                opts,
                left_buf,
                sort_scratch,
                acc,
            )?;
            continue;
        }
        left_buf.clear();
        right_buf.clear();
        left_l2_reader.read_bucket_into::<InFlightRecord>(b2, left_buf)?;
        right_l2_reader.read_bucket_into::<InFlightRecord>(b2, right_buf)?;
        if left_buf.is_empty() && right_buf.is_empty() {
            continue;
        }
        sort_records_with_scratch(left_buf, sort_scratch);
        sort_records_with_scratch(right_buf, sort_scratch);
        merge_join_sorted_slices(left_buf, right_buf, acc)?;
    }
    Ok(())
}

#[inline]
fn cmp_inflight_record(a: &InFlightRecord, b: &InFlightRecord) -> Ordering {
    (a.pk_hash, a.val_hash, a.loc.file_idx, a.loc.row_offset).cmp(&(
        b.pk_hash,
        b.val_hash,
        b.loc.file_idx,
        b.loc.row_offset,
    ))
}

fn build_sorted_runs_for_bucket(
    reader: &RecordSpillReader<32>,
    b2: usize,
    run_cap_records: usize,
    chunk: &mut Vec<InFlightRecord>,
    sort_scratch: &mut Vec<InFlightRecord>,
    budget: &Arc<MemoryBudget>,
) -> Result<KWayLoserTreeMerger<32>> {
    let mut writer = ExternalSortedRunWriter::<32>::new_temp(Some(Arc::clone(budget)))?;
    chunk.clear();
    reader.for_each_bucket_record::<InFlightRecord, _>(b2, |rec| {
        chunk.push(rec);
        if chunk.len() >= run_cap_records {
            sort_records_with_scratch(chunk, sort_scratch);
            writer.write_run(chunk)?;
            chunk.clear();
        }
        Ok(())
    })?;
    if !chunk.is_empty() {
        sort_records_with_scratch(chunk, sort_scratch);
        writer.write_run(chunk)?;
        chunk.clear();
    }
    sort_scratch.clear();
    writer.finish_with_cmp::<InFlightRecord, _>(cmp_inflight_record)
}

fn merge_bucket_external_kway(
    left_l2_reader: &RecordSpillReader<32>,
    right_l2_reader: &RecordSpillReader<32>,
    b2: usize,
    opts: &DiffOptions,
    chunk_buf: &mut Vec<InFlightRecord>,
    sort_scratch: &mut Vec<InFlightRecord>,
    acc: &mut DiffAccumulator,
) -> Result<()> {
    let run_cap_bytes = (opts.budget.state_limit() / 8).clamp(64 * 1024, 16 * 1024 * 1024);
    let run_cap_records = (run_cap_bytes / InFlightRecord::BYTE_LEN).max(1);

    let mut left_merger = build_sorted_runs_for_bucket(
        left_l2_reader,
        b2,
        run_cap_records,
        chunk_buf,
        sort_scratch,
        &opts.budget,
    )?;
    let mut right_merger = build_sorted_runs_for_bucket(
        right_l2_reader,
        b2,
        run_cap_records,
        chunk_buf,
        sort_scratch,
        &opts.budget,
    )?;

    let mut next_l = left_merger.pop_next_by(cmp_inflight_record)?;
    let mut next_r = right_merger.pop_next_by(cmp_inflight_record)?;

    while next_l.is_some() || next_r.is_some() {
        let pk = match (next_l, next_r) {
            (Some(l), Some(r)) => l.pk_hash.min(r.pk_hash),
            (Some(l), None) => l.pk_hash,
            (None, Some(r)) => r.pk_hash,
            (None, None) => break,
        };
        let has_l = next_l.is_some_and(|l| l.pk_hash == pk);
        let has_r = next_r.is_some_and(|r| r.pk_hash == pk);
        let first_l_loc = next_l.filter(|l| l.pk_hash == pk).map(|l| l.loc);
        let first_r_loc = next_r.filter(|r| r.pk_hash == pk).map(|r| r.loc);

        if has_l && has_r {
            let mut left_count = 0usize;
            let mut right_count = 0usize;
            let mut unmatched_l = SpillableLocQueue::new();
            let mut unmatched_r = SpillableLocQueue::new();

            loop {
                let l_in_grp = next_l.filter(|rec| rec.pk_hash == pk);
                let r_in_grp = next_r.filter(|rec| rec.pk_hash == pk);
                match (l_in_grp, r_in_grp) {
                    (Some(lr), Some(rr)) => match lr.val_hash.cmp(&rr.val_hash) {
                        Ordering::Equal => {
                            left_count += 1;
                            right_count += 1;
                            next_l = left_merger.pop_next_by(cmp_inflight_record)?;
                            next_r = right_merger.pop_next_by(cmp_inflight_record)?;
                        }
                        Ordering::Less => {
                            left_count += 1;
                            unmatched_l.push(lr.loc)?;
                            next_l = left_merger.pop_next_by(cmp_inflight_record)?;
                        }
                        Ordering::Greater => {
                            right_count += 1;
                            unmatched_r.push(rr.loc)?;
                            next_r = right_merger.pop_next_by(cmp_inflight_record)?;
                        }
                    },
                    (Some(lr), None) => {
                        left_count += 1;
                        unmatched_l.push(lr.loc)?;
                        next_l = left_merger.pop_next_by(cmp_inflight_record)?;
                    }
                    (None, Some(rr)) => {
                        right_count += 1;
                        unmatched_r.push(rr.loc)?;
                        next_r = right_merger.pop_next_by(cmp_inflight_record)?;
                    }
                    (None, None) => break,
                }
            }

            acc.record_dup(pk, left_count, right_count, first_l_loc, first_r_loc, None)?;
            drain_unmatched_loc_queues(acc, pk, unmatched_l, unmatched_r)?;
        } else if has_l {
            let mut left_count = 0usize;
            let mut l_queue = SpillableLocQueue::new();
            while let Some(lr) = next_l {
                if lr.pk_hash != pk {
                    break;
                }
                left_count += 1;
                l_queue.push(lr.loc)?;
                next_l = left_merger.pop_next_by(cmp_inflight_record)?;
            }
            acc.record_dup(pk, left_count, 0, first_l_loc, None, None)?;
            let mut l_iter = l_queue.into_reader()?;
            while let Some(loc) = l_iter.next_loc()? {
                acc.offer_removed_loc(pk, loc)?;
            }
        } else {
            let mut right_count = 0usize;
            let mut r_queue = SpillableLocQueue::new();
            while let Some(rr) = next_r {
                if rr.pk_hash != pk {
                    break;
                }
                right_count += 1;
                r_queue.push(rr.loc)?;
                next_r = right_merger.pop_next_by(cmp_inflight_record)?;
            }
            acc.record_dup(pk, 0, right_count, None, first_r_loc, None)?;
            let mut r_iter = r_queue.into_reader()?;
            while let Some(loc) = r_iter.next_loc()? {
                acc.offer_added(pk, loc)?;
            }
        }
    }

    Ok(())
}

fn run_parallel_bucket_pool(
    left_reader: &RecordSpillReader<32>,
    right_reader: &RecordSpillReader<32>,
    buckets: &[usize],
    split16_cap: usize,
    workers: usize,
    opts: &DiffOptions,
    acc: &mut DiffAccumulator,
) -> Result<()> {
    let worker_count = workers.min(buckets.len()).max(1);
    let tolerance_active =
        opts.float_abs_tol.is_some() || opts.float_rel_tol.is_some() || opts.min_cosine.is_some();
    let capture_all_mod = opts.against_snap.is_none()
        && (opts.attribution_exact
            || tolerance_active
            || opts.write_diff.is_some()
            || opts.write_dirty_keys.is_some()
            || opts.write_triage_pack.is_some()
            || !opts.vector_columns.is_empty());
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let abort = std::sync::atomic::AtomicBool::new(false);

    let results: Vec<Result<DiffAccumulator>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            handles.push(scope.spawn(|| -> Result<DiffAccumulator> {
                let mut left_buf = Vec::new();
                let mut right_buf = Vec::new();
                let mut sort_scratch = Vec::new();
                let mut local_opts = opts.clone();
                local_opts.attribution_exact = capture_all_mod;
                let mut local_acc = DiffAccumulator::new(&local_opts);
                // `take_attribution_stream` already carries all modified pairs when `capture_all_mod`.
                local_acc.export_mod = None;

                loop {
                    if abort.load(AtomicOrdering::Relaxed) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                    let Some(&b) = buckets.get(idx) else {
                        break;
                    };
                    let combined = match try_file_len(&left_reader.bucket_path(b)).and_then(|l| {
                        Ok(l.saturating_add(try_file_len(&right_reader.bucket_path(b))?))
                    }) {
                        Ok(v) => usize::try_from(v).unwrap_or(usize::MAX),
                        Err(err) => {
                            abort.store(true, AtomicOrdering::Relaxed);
                            return Err(err);
                        }
                    };
                    left_buf.clear();
                    right_buf.clear();
                    let res = if combined > split16_cap {
                        merge_bucket_split16(
                            left_reader,
                            right_reader,
                            b,
                            &mut left_buf,
                            &mut right_buf,
                            &mut sort_scratch,
                            &mut local_acc,
                        )
                    } else {
                        left_reader
                            .read_bucket_into(b, &mut left_buf)
                            .and_then(|()| right_reader.read_bucket_into(b, &mut right_buf))
                            .and_then(|()| {
                                sort_records_with_scratch(&mut left_buf, &mut sort_scratch);
                                sort_records_with_scratch(&mut right_buf, &mut sort_scratch);
                                merge_join_sorted_slices(&left_buf, &right_buf, &mut local_acc)
                            })
                    };
                    if let Err(err) = res {
                        abort.store(true, AtomicOrdering::Relaxed);
                        return Err(err);
                    }
                }
                Ok(local_acc)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().map_err(|_| {
                    LakeDiffError::External("parallel bucket merge worker panicked".to_owned())
                })?
            })
            .collect()
    });

    let mut local_accs = Vec::with_capacity(results.len());
    for res in results {
        local_accs.push(res?);
    }

    // Every sample is a bottom-k by key, so merging the workers' samples keeps exactly the
    // sample a single pass would, whichever worker saw which bucket.
    for mut local_acc in local_accs {
        acc.added = acc.added.saturating_add(local_acc.added);
        acc.removed = acc.removed.saturating_add(local_acc.removed);
        acc.duplicate_pk_count = acc
            .duplicate_pk_count
            .saturating_add(local_acc.duplicate_pk_count);
        acc.left_duplicate_pk_count = acc
            .left_duplicate_pk_count
            .saturating_add(local_acc.left_duplicate_pk_count);
        acc.right_duplicate_pk_count = acc
            .right_duplicate_pk_count
            .saturating_add(local_acc.right_duplicate_pk_count);
        acc.max_key_multiplicity = acc.max_key_multiplicity.max(local_acc.max_key_multiplicity);
        acc.merge_dup_sides_from(&mut local_acc);
        let local_added_stream = local_acc.take_export_added_stream()?;
        let local_removed_stream = local_acc.take_export_removed_stream()?;
        let local_attr_stream = local_acc
            .attribution_seq
            .take()
            .map(SpillableSeq::into_stream);
        acc.added_cands.merge(local_acc.added_cands);
        acc.removed_cands.merge(local_acc.removed_cands);
        acc.triage_added_cands.merge(local_acc.triage_added_cands);
        acc.triage_removed_cands
            .merge(local_acc.triage_removed_cands);
        if let (Some(dst), Some(mut src)) = (acc.export_added.as_mut(), local_added_stream) {
            let mut buf = Vec::new();
            while src.next_chunk(ATTR_SPILL_FRAME_PAIRS, &mut buf)? {
                for &loc in &buf {
                    dst.push(loc)?;
                }
            }
        }
        if let (Some(dst), Some(mut src)) = (acc.export_removed.as_mut(), local_removed_stream) {
            let mut buf = Vec::new();
            while src.next_chunk(ATTR_SPILL_FRAME_PAIRS, &mut buf)? {
                for &row in &buf {
                    dst.push(row)?;
                }
            }
        }
        if let Some(stream) = local_attr_stream {
            // `capture_all_mod`: replay every modified pair, which also offers it to the samples.
            let mut stream = stream?;
            let mut buf = Vec::new();
            while stream.next_chunk(ATTR_SPILL_FRAME_PAIRS, &mut buf)? {
                for &(pk_hash, l_loc, r_loc) in &buf {
                    acc.offer_modified(pk_hash, Some(l_loc), r_loc)?;
                }
            }
        } else {
            acc.modified = acc.modified.saturating_add(local_acc.modified);
            acc.mod_cands.merge(local_acc.mod_cands);
            acc.attribution_pairs.merge(local_acc.attribution_pairs);
        }
    }
    Ok(())
}

#[inline(always)]
fn pk_group_end(slice: &[InFlightRecord], start: usize, pk_hash: u128) -> usize {
    let next = start + 1;
    if next >= slice.len() || slice[next].pk_hash != pk_hash {
        next
    } else {
        next + slice[next..].partition_point(|r| r.pk_hash == pk_hash)
    }
}

fn merge_build_with_probe_pending(
    build_slice: &[InFlightRecord],
    visited: &[AtomicU64],
    visited_base_idx: usize,
    probe_pending: &[InFlightRecord],
    left_is_build: bool,
    acc: &mut DiffAccumulator,
) -> Result<()> {
    let mut bi = 0usize;
    let mut pi = 0usize;
    let mut b_rem: Vec<InFlightRecord> = Vec::new();

    while bi < build_slice.len() && pi < probe_pending.len() {
        let pk_b = build_slice[bi].pk_hash;
        let pk_p = probe_pending[pi].pk_hash;

        match pk_b.cmp(&pk_p) {
            Ordering::Less => {
                let b_end = pk_group_end(build_slice, bi, pk_b);
                b_rem.clear();
                for (offset, rec) in build_slice[bi..b_end].iter().enumerate() {
                    if !is_bit_set(visited, visited_base_idx + bi + offset) {
                        b_rem.push(*rec);
                    }
                }
                let m_total = b_end - bi;
                let n_total = m_total - b_rem.len();
                emit_oriented_group(
                    pk_b,
                    m_total,
                    n_total,
                    &b_rem,
                    &[],
                    left_is_build,
                    Some(build_slice[bi].loc),
                    acc,
                )?;
                bi = b_end;
            }
            Ordering::Greater => {
                let p_end = pk_group_end(probe_pending, pi, pk_p);
                let p_grp = &probe_pending[pi..p_end];
                emit_oriented_group(pk_p, 0, p_grp.len(), &[], p_grp, left_is_build, None, acc)?;
                pi = p_end;
            }
            Ordering::Equal => {
                let b_end = pk_group_end(build_slice, bi, pk_b);
                let p_end = pk_group_end(probe_pending, pi, pk_p);
                b_rem.clear();
                for (offset, rec) in build_slice[bi..b_end].iter().enumerate() {
                    if !is_bit_set(visited, visited_base_idx + bi + offset) {
                        b_rem.push(*rec);
                    }
                }
                let m_total = b_end - bi;
                let visited_count = m_total - b_rem.len();
                let p_grp = &probe_pending[pi..p_end];
                let n_total = visited_count + p_grp.len();
                emit_oriented_group(
                    pk_b,
                    m_total,
                    n_total,
                    &b_rem,
                    p_grp,
                    left_is_build,
                    Some(build_slice[bi].loc),
                    acc,
                )?;
                bi = b_end;
                pi = p_end;
            }
        }
    }

    while bi < build_slice.len() {
        let pk_b = build_slice[bi].pk_hash;
        let b_end = pk_group_end(build_slice, bi, pk_b);
        b_rem.clear();
        for (offset, rec) in build_slice[bi..b_end].iter().enumerate() {
            if !is_bit_set(visited, visited_base_idx + bi + offset) {
                b_rem.push(*rec);
            }
        }
        let m_total = b_end - bi;
        let n_total = m_total - b_rem.len();
        emit_oriented_group(
            pk_b,
            m_total,
            n_total,
            &b_rem,
            &[],
            left_is_build,
            Some(build_slice[bi].loc),
            acc,
        )?;
        bi = b_end;
    }

    while pi < probe_pending.len() {
        let pk_p = probe_pending[pi].pk_hash;
        let p_end = pk_group_end(probe_pending, pi, pk_p);
        let p_grp = &probe_pending[pi..p_end];
        emit_oriented_group(pk_p, 0, p_grp.len(), &[], p_grp, left_is_build, None, acc)?;
        pi = p_end;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_oriented_group(
    pk_hash: u128,
    build_total: usize,
    probe_total: usize,
    build_rem: &[InFlightRecord],
    probe_rem: &[InFlightRecord],
    left_is_build: bool,
    build_hint: Option<RowLoc>,
    acc: &mut DiffAccumulator,
) -> Result<()> {
    let hint = build_hint.map(|loc| (loc, left_is_build));
    if left_is_build {
        process_pk_group_hinted(
            acc,
            pk_hash,
            build_total,
            probe_total,
            build_rem,
            probe_rem,
            hint,
        )
    } else {
        process_pk_group_hinted(
            acc,
            pk_hash,
            probe_total,
            build_total,
            probe_rem,
            build_rem,
            hint,
        )
    }
}

fn merge_join_sorted_slices(
    left: &[InFlightRecord],
    right: &[InFlightRecord],
    acc: &mut DiffAccumulator,
) -> Result<()> {
    let mut li = 0usize;
    let mut ri = 0usize;

    while li < left.len() && ri < right.len() {
        let pk_l = left[li].pk_hash;
        let pk_r = right[ri].pk_hash;

        match pk_l.cmp(&pk_r) {
            Ordering::Less => {
                let l_end = pk_group_end(left, li, pk_l);
                if l_end == li + 1 {
                    acc.offer_removed_loc(pk_l, left[li].loc)?;
                } else {
                    let l_grp = &left[li..l_end];
                    process_pk_group(acc, pk_l, l_grp.len(), 0, l_grp, &[])?;
                }
                li = l_end;
            }
            Ordering::Greater => {
                let r_end = pk_group_end(right, ri, pk_r);
                if r_end == ri + 1 {
                    acc.offer_added(pk_r, right[ri].loc)?;
                } else {
                    let r_grp = &right[ri..r_end];
                    process_pk_group(acc, pk_r, 0, r_grp.len(), &[], r_grp)?;
                }
                ri = r_end;
            }
            Ordering::Equal => {
                let l_end = pk_group_end(left, li, pk_l);
                let r_end = pk_group_end(right, ri, pk_r);
                if l_end == li + 1 && r_end == ri + 1 {
                    if left[li].val_hash != right[ri].val_hash {
                        acc.offer_modified(pk_l, Some(left[li].loc), right[ri].loc)?;
                    }
                } else {
                    let l_grp = &left[li..l_end];
                    let r_grp = &right[ri..r_end];
                    process_pk_group(acc, pk_l, l_grp.len(), r_grp.len(), l_grp, r_grp)?;
                }
                li = l_end;
                ri = r_end;
            }
        }
    }

    while li < left.len() {
        let pk_l = left[li].pk_hash;
        let l_end = pk_group_end(left, li, pk_l);
        if l_end == li + 1 {
            acc.offer_removed_loc(pk_l, left[li].loc)?;
        } else {
            let l_grp = &left[li..l_end];
            process_pk_group(acc, pk_l, l_grp.len(), 0, l_grp, &[])?;
        }
        li = l_end;
    }

    while ri < right.len() {
        let pk_r = right[ri].pk_hash;
        let r_end = pk_group_end(right, ri, pk_r);
        if r_end == ri + 1 {
            acc.offer_added(pk_r, right[ri].loc)?;
        } else {
            let r_grp = &right[ri..r_end];
            process_pk_group(acc, pk_r, 0, r_grp.len(), &[], r_grp)?;
        }
        ri = r_end;
    }

    Ok(())
}

fn process_pk_group(
    acc: &mut DiffAccumulator,
    pk_hash: u128,
    left_total: usize,
    right_total: usize,
    left_grp: &[InFlightRecord],
    right_grp: &[InFlightRecord],
) -> Result<()> {
    process_pk_group_hinted(
        acc,
        pk_hash,
        left_total,
        right_total,
        left_grp,
        right_grp,
        None,
    )
}

/// `process_pk_group` plus a fallback key-row location (`hint`) for duplicate samples when the
/// caller already removed exact matches from the groups (in-memory probe-skip path).
fn process_pk_group_hinted(
    acc: &mut DiffAccumulator,
    pk_hash: u128,
    left_total: usize,
    right_total: usize,
    left_grp: &[InFlightRecord],
    right_grp: &[InFlightRecord],
    hint: Option<(RowLoc, bool)>,
) -> Result<()> {
    acc.record_dup(
        pk_hash,
        left_total,
        right_total,
        left_grp.first().map(|r| r.loc),
        right_grp.first().map(|r| r.loc),
        hint,
    )?;

    if left_grp.len() == 1 && right_grp.len() == 1 {
        if left_grp[0].val_hash != right_grp[0].val_hash {
            acc.offer_modified(pk_hash, Some(left_grp[0].loc), right_grp[0].loc)?;
        }
        return Ok(());
    }

    if left_grp.is_empty() {
        for r in right_grp {
            acc.offer_added(pk_hash, r.loc)?;
        }
        return Ok(());
    }

    if right_grp.is_empty() {
        for l in left_grp {
            acc.offer_removed_loc(pk_hash, l.loc)?;
        }
        return Ok(());
    }

    let mut i = 0usize;
    let mut j = 0usize;
    let mut unmatched_l = SpillableLocQueue::new();
    let mut unmatched_r = SpillableLocQueue::new();

    while i < left_grp.len() && j < right_grp.len() {
        match left_grp[i].val_hash.cmp(&right_grp[j].val_hash) {
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
            Ordering::Less => {
                unmatched_l.push(left_grp[i].loc)?;
                i += 1;
            }
            Ordering::Greater => {
                unmatched_r.push(right_grp[j].loc)?;
                j += 1;
            }
        }
    }
    for rec in &left_grp[i..] {
        unmatched_l.push(rec.loc)?;
    }
    for rec in &right_grp[j..] {
        unmatched_r.push(rec.loc)?;
    }
    drain_unmatched_loc_queues(acc, pk_hash, unmatched_l, unmatched_r)
}

fn drain_unmatched_loc_queues(
    acc: &mut DiffAccumulator,
    pk_hash: u128,
    unmatched_l: SpillableLocQueue,
    unmatched_r: SpillableLocQueue,
) -> Result<()> {
    let mut l_iter = unmatched_l.into_reader()?;
    let mut r_iter = unmatched_r.into_reader()?;
    loop {
        match (l_iter.next_loc()?, r_iter.next_loc()?) {
            (Some(l_loc), Some(r_loc)) => {
                acc.offer_modified(pk_hash, Some(l_loc), r_loc)?;
            }
            (Some(l_loc), None) => {
                acc.offer_removed_loc(pk_hash, l_loc)?;
                while let Some(rem_l) = l_iter.next_loc()? {
                    acc.offer_removed_loc(pk_hash, rem_l)?;
                }
                break;
            }
            (None, Some(r_loc)) => {
                acc.offer_added(pk_hash, r_loc)?;
                while let Some(rem_r) = r_iter.next_loc()? {
                    acc.offer_added(pk_hash, rem_r)?;
                }
                break;
            }
            (None, None) => break,
        }
    }
    Ok(())
}

fn merge_join_snap_slice(
    snap: &[SnapRecord],
    right: &[InFlightRecord],
    acc: &mut DiffAccumulator,
) -> Result<()> {
    let mut si = 0usize;
    let mut ri = 0usize;

    while si < snap.len() && ri < right.len() {
        let pk_s = snap[si].pk_hash;
        let pk_r = right[ri].pk_hash;

        match pk_s.cmp(&pk_r) {
            Ordering::Less => {
                let s_end = si + snap[si..].partition_point(|r| r.pk_hash == pk_s);
                process_snap_group(acc, pk_s, &snap[si..s_end], &[])?;
                si = s_end;
            }
            Ordering::Greater => {
                let r_end = ri + right[ri..].partition_point(|r| r.pk_hash == pk_r);
                process_snap_group(acc, pk_r, &[], &right[ri..r_end])?;
                ri = r_end;
            }
            Ordering::Equal => {
                let s_end = si + snap[si..].partition_point(|r| r.pk_hash == pk_s);
                let r_end = ri + right[ri..].partition_point(|r| r.pk_hash == pk_r);
                process_snap_group(acc, pk_s, &snap[si..s_end], &right[ri..r_end])?;
                si = s_end;
                ri = r_end;
            }
        }
    }

    while si < snap.len() {
        let pk_s = snap[si].pk_hash;
        let s_end = si + snap[si..].partition_point(|r| r.pk_hash == pk_s);
        process_snap_group(acc, pk_s, &snap[si..s_end], &[])?;
        si = s_end;
    }

    while ri < right.len() {
        let pk_r = right[ri].pk_hash;
        let r_end = ri + right[ri..].partition_point(|r| r.pk_hash == pk_r);
        process_snap_group(acc, pk_r, &[], &right[ri..r_end])?;
        ri = r_end;
    }

    Ok(())
}

fn merge_join_snap_stream(
    iter: &mut SnapBucketIter,
    snap_grp: &mut Vec<SnapRecord>,
    right: &[InFlightRecord],
    acc: &mut DiffAccumulator,
) -> Result<()> {
    let mut pending: Option<SnapRecord> = iter.next().transpose()?;
    let mut ri = 0usize;

    loop {
        if pending.is_none() && ri >= right.len() {
            break;
        }
        match (pending, right.get(ri)) {
            (Some(first_s), Some(first_r)) => match first_s.pk_hash.cmp(&first_r.pk_hash) {
                Ordering::Less => {
                    let pk = first_s.pk_hash;
                    pending = collect_snap_group(iter, first_s, snap_grp)?;
                    process_snap_group(acc, pk, snap_grp, &[])?;
                }
                Ordering::Greater => {
                    let pk = first_r.pk_hash;
                    let r_end = ri + right[ri..].partition_point(|r| r.pk_hash == pk);
                    process_snap_group(acc, pk, &[], &right[ri..r_end])?;
                    ri = r_end;
                }
                Ordering::Equal => {
                    let pk = first_s.pk_hash;
                    pending = collect_snap_group(iter, first_s, snap_grp)?;
                    let r_end = ri + right[ri..].partition_point(|r| r.pk_hash == pk);
                    process_snap_group(acc, pk, snap_grp, &right[ri..r_end])?;
                    ri = r_end;
                }
            },
            (Some(first_s), None) => {
                let pk = first_s.pk_hash;
                pending = collect_snap_group(iter, first_s, snap_grp)?;
                process_snap_group(acc, pk, snap_grp, &[])?;
            }
            (None, Some(first_r)) => {
                let pk = first_r.pk_hash;
                let r_end = ri + right[ri..].partition_point(|r| r.pk_hash == pk);
                process_snap_group(acc, pk, &[], &right[ri..r_end])?;
                ri = r_end;
            }
            (None, None) => break,
        }
    }

    Ok(())
}

fn collect_snap_group(
    iter: &mut SnapBucketIter,
    first: SnapRecord,
    out: &mut Vec<SnapRecord>,
) -> Result<Option<SnapRecord>> {
    out.clear();
    out.push(first);
    let pk = first.pk_hash;
    for next_res in iter {
        let rec = next_res?;
        if rec.pk_hash == pk {
            out.push(rec);
        } else {
            if out.len() > 1 {
                out.sort_unstable_by_key(|s| s.val_hash);
            }
            return Ok(Some(rec));
        }
    }
    if out.len() > 1 {
        out.sort_unstable_by_key(|s| s.val_hash);
    }
    Ok(None)
}

fn snap_copy_ordinal(copy: usize) -> Result<u32> {
    u32::try_from(copy).map_err(|_| {
        LakeDiffError::InvalidContract("snapshot key has more than u32::MAX copies".to_owned())
    })
}

fn process_snap_group(
    acc: &mut DiffAccumulator,
    pk_hash: u128,
    snap_grp: &[SnapRecord],
    right_grp: &[InFlightRecord],
) -> Result<()> {
    acc.record_dup(
        pk_hash,
        snap_grp.len(),
        right_grp.len(),
        None,
        right_grp.first().map(|r| r.loc),
        None,
    )?;

    if snap_grp.len() == 1 && right_grp.len() == 1 {
        if snap_grp[0].val_hash != right_grp[0].val_hash {
            acc.offer_modified(pk_hash, None, right_grp[0].loc)?;
        }
        return Ok(());
    }

    if snap_grp.is_empty() {
        for r in right_grp {
            acc.offer_added(pk_hash, r.loc)?;
        }
        return Ok(());
    }

    if right_grp.is_empty() {
        for copy in 0..snap_grp.len() {
            acc.offer_removed_hash(pk_hash, snap_copy_ordinal(copy)?)?;
        }
        return Ok(());
    }

    let mut i = 0usize;
    let mut j = 0usize;
    let mut unmatched_s = 0usize;
    let mut unmatched_r: Vec<InFlightRecord> = Vec::new();

    while i < snap_grp.len() && j < right_grp.len() {
        match snap_grp[i].val_hash.cmp(&right_grp[j].val_hash) {
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
            Ordering::Less => {
                unmatched_s += 1;
                i += 1;
            }
            Ordering::Greater => {
                unmatched_r.push(right_grp[j]);
                j += 1;
            }
        }
    }
    unmatched_s += snap_grp.len() - i;
    unmatched_r.extend_from_slice(&right_grp[j..]);

    let paired = unmatched_s.min(unmatched_r.len());
    for r in &unmatched_r[..paired] {
        acc.offer_modified(pk_hash, None, r.loc)?;
    }
    for copy in 0..(unmatched_s - paired) {
        acc.offer_removed_hash(pk_hash, snap_copy_ordinal(copy)?)?;
    }
    for r in &unmatched_r[paired..] {
        acc.offer_added(pk_hash, r.loc)?;
    }
    Ok(())
}

struct Phase2LiveResult {
    samples: Vec<DiffSample>,
    column_attribution: BTreeMap<String, u64>,
    attribution_mode: AttributionMode,
    column_attribution_details: Vec<ColumnAttributionDetail>,
    segment_attribution: Vec<SegmentAttribution>,
    transition_matrix: Vec<ColumnTransitionSummary>,
    within_tolerance_rows: u64,
    truly_modified_export: Option<SeqStream<(RowLoc, RowLoc), 16>>,
    vector_diff: Vec<VectorDiffSummary>,
    triage_collector: Option<TriageCollector>,
}

struct Phase2AttrEval {
    column_attribution: BTreeMap<String, u64>,
    attribution_mode: AttributionMode,
    column_attribution_details: Vec<ColumnAttributionDetail>,
    segment_attribution: Vec<SegmentAttribution>,
    transition_matrix: Vec<ColumnTransitionSummary>,
    within_tolerance_rows: u64,
    truly_modified_cands: BottomK<(u128, Option<RowLoc>, RowLoc)>,
    truly_modified_export: Option<SeqStream<(RowLoc, RowLoc), 16>>,
    vector_diff: Vec<VectorDiffSummary>,
    triage_collector: Option<TriageCollector>,
}

pub(crate) fn is_float_data_type(dt: &DataType) -> bool {
    match dt {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => true,
        DataType::Dictionary(_, val_dt) => is_float_data_type(val_dt),
        DataType::RunEndEncoded(_, field) => is_float_data_type(field.data_type()),
        _ => false,
    }
}

fn is_float_align_side(src: &ColumnAlignSource, schema: &Schema) -> (bool, bool) {
    match src {
        ColumnAlignSource::Present { field_name, .. } => match schema.field_with_name(field_name) {
            Ok(f) => {
                let is_f = is_float_data_type(f.data_type());
                (is_f, is_f)
            }
            Err(_) => (false, false),
        },
        ColumnAlignSource::Default(scalar) => match scalar {
            DefaultScalar::Float32(_) | DefaultScalar::Float64(_) => (true, true),
            DefaultScalar::Null => (true, false),
            _ => (false, false),
        },
    }
}

fn is_aligned_float_column(
    col: &AlignedColumn,
    left_schema: &Schema,
    right_schema: &Schema,
) -> bool {
    let (l_ok, l_concrete) = is_float_align_side(&col.left, left_schema);
    let (r_ok, r_concrete) = is_float_align_side(&col.right, right_schema);
    l_ok && r_ok && (l_concrete || r_concrete)
}

pub(crate) fn unwrap_arrow_float_value(arr: &dyn Array, row: usize) -> Option<f64> {
    if row >= arr.len() || arr.is_null(row) {
        return None;
    }
    match arr.data_type() {
        DataType::Float16 => arr
            .as_any()
            .downcast_ref::<Float16Array>()
            .map(|a| f64::from(a.value(row).to_f32())),
        DataType::Float32 => arr
            .as_any()
            .downcast_ref::<Float32Array>()
            .map(|a| f64::from(a.value(row))),
        DataType::Float64 => arr
            .as_any()
            .downcast_ref::<Float64Array>()
            .map(|a| a.value(row)),
        DataType::Dictionary(key_dt, _) => {
            fn dict_float<K: ArrowDictionaryKeyType>(arr: &dyn Array, row: usize) -> Option<f64> {
                let dict = arr.as_any().downcast_ref::<DictionaryArray<K>>()?;
                if dict.is_null(row) {
                    return None;
                }
                let idx = dict.keys().value(row).as_usize();
                unwrap_arrow_float_value(dict.values().as_ref(), idx)
            }
            match key_dt.as_ref() {
                DataType::Int8 => dict_float::<Int8Type>(arr, row),
                DataType::Int16 => dict_float::<Int16Type>(arr, row),
                DataType::Int32 => dict_float::<Int32Type>(arr, row),
                DataType::Int64 => dict_float::<Int64Type>(arr, row),
                DataType::UInt8 => dict_float::<UInt8Type>(arr, row),
                DataType::UInt16 => dict_float::<UInt16Type>(arr, row),
                DataType::UInt32 => dict_float::<UInt32Type>(arr, row),
                DataType::UInt64 => dict_float::<UInt64Type>(arr, row),
                _ => None,
            }
        }
        DataType::RunEndEncoded(run_dt, _) => {
            fn ree_float<R: RunEndIndexType>(arr: &dyn Array, row: usize) -> Option<f64> {
                let ree = arr.as_any().downcast_ref::<RunArray<R>>()?;
                let phys = ree.get_physical_index(row);
                let values = ree.values();
                if phys >= values.len() {
                    return None;
                }
                unwrap_arrow_float_value(values.as_ref(), phys)
            }
            match run_dt.data_type() {
                DataType::Int16 => ree_float::<Int16Type>(arr, row),
                DataType::Int32 => ree_float::<Int32Type>(arr, row),
                DataType::Int64 => ree_float::<Int64Type>(arr, row),
                _ => None,
            }
        }
        _ => None,
    }
}

fn extract_default_float_value(scalar: &DefaultScalar) -> Option<f64> {
    match scalar {
        DefaultScalar::Float32(v) => Some(f64::from(*v)),
        DefaultScalar::Float64(v) => Some(*v),
        _ => None,
    }
}

fn extract_float_cell_value(
    src: &ColumnAlignSource,
    batch: &RecordBatch,
    row: usize,
) -> Option<f64> {
    match src {
        ColumnAlignSource::Present { field_name, .. } => batch
            .column_by_name(field_name)
            .and_then(|arr| unwrap_arrow_float_value(arr.as_ref(), row)),
        ColumnAlignSource::Default(scalar) => extract_default_float_value(scalar),
    }
}

pub(crate) fn float_values_within_tolerance(
    l: Option<f64>,
    r: Option<f64>,
    abs_tol: f64,
    rel_tol: f64,
) -> bool {
    match (l, r) {
        (None, None) => true,
        (None, Some(_)) | (Some(_), None) => false,
        (Some(lv), Some(rv)) => {
            if lv.is_nan() && rv.is_nan() {
                return true;
            }
            if lv.is_nan() || rv.is_nan() {
                return false;
            }
            if lv.is_infinite() || rv.is_infinite() {
                return lv.is_infinite()
                    && rv.is_infinite()
                    && lv.is_sign_positive() == rv.is_sign_positive();
            }
            let diff = (lv - rv).abs();
            let max_abs = lv.abs().max(rv.abs());
            if diff.is_infinite() {
                ((lv * 0.5) - (rv * 0.5)).abs() <= (abs_tol * 0.5) + rel_tol * (max_abs * 0.5)
            } else {
                diff <= abs_tol + rel_tol * max_abs
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn hydrate_phase2_live(
    left: &dyn LakeSource,
    right: &dyn LakeSource,
    left_meta: &TableSnapshotMeta,
    right_meta: &TableSnapshotMeta,
    left_scan_opts: &ScanOptions,
    right_scan_opts: &ScanOptions,
    left_fp: TableScanFootprint,
    right_fp: TableScanFootprint,
    est_row_bytes: usize,
    left_schema: &Schema,
    right_schema: &Schema,
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    tol: Option<(f64, f64)>,
    acc: &mut DiffAccumulator,
    matched_rows: u64,
    seg_baseline: Option<&SegmentBaselineTracker>,
) -> Result<Phase2LiveResult> {
    let left_proj = collect_projected_columns(plan, true);
    let right_proj = collect_projected_columns(plan, false);
    let projected_cols = plan.key_columns.len() + plan.value_columns.len();
    let chunk_size = opts
        .budget
        .adaptive_hydration_chunk_size(est_row_bytes, projected_cols);
    let max_active_rgs = count_active_rgs(left_meta, left_scan_opts)
        .max(count_active_rgs(right_meta, right_scan_opts));
    let max_rg_bytes = left_fp
        .max_rg_proj_data_bytes
        .max(right_fp.max_rg_proj_data_bytes);

    let float_cols: Vec<bool> = if tol.is_some() {
        plan.value_columns
            .iter()
            .map(|col| is_aligned_float_column(col, left_schema, right_schema))
            .collect()
    } else {
        Vec::new()
    };
    let transition_cols: Vec<bool> = plan
        .value_columns
        .iter()
        .map(|col| is_aligned_transition_column(col, left_schema, right_schema))
        .collect();

    if !opts.vector_columns.is_empty() && !opts.select_columns.is_empty() {
        for spec in &opts.vector_columns {
            let found = plan.value_columns.iter().any(|col| {
                col.canonical_name == spec.column
                    || matches!(&col.left, ColumnAlignSource::Present { field_name, .. } if field_name == &spec.column)
                    || matches!(&col.right, ColumnAlignSource::Present { field_name, .. } if field_name == &spec.column)
            });
            if !found {
                return Err(LakeDiffError::InvalidContract(format!(
                    "vector column `{}` must be included in select_columns",
                    spec.column
                )));
            }
        }
    }
    let vec_cols = resolve_vector_column_encodings(plan, left_schema, right_schema, opts);
    let tolerance_active = tol.is_some() || opts.min_cosine.is_some();

    if tolerance_active {
        let attr_eval = evaluate_phase2_attribution_and_tolerance(
            left,
            right,
            left_scan_opts,
            right_scan_opts,
            left_fp,
            right_fp,
            est_row_bytes,
            projected_cols,
            chunk_size,
            max_active_rgs,
            max_rg_bytes,
            &left_proj,
            &right_proj,
            plan,
            opts,
            tol,
            &float_cols,
            &transition_cols,
            &vec_cols,
            acc,
            matched_rows,
            seg_baseline,
        )
        .await?;

        acc.modified = acc.modified.saturating_sub(attr_eval.within_tolerance_rows);
        acc.mod_cands = attr_eval.truly_modified_cands;

        let samples = hydrate_live_samples(
            left,
            right,
            left_scan_opts,
            right_scan_opts,
            left_fp,
            right_fp,
            est_row_bytes,
            projected_cols,
            max_active_rgs,
            max_rg_bytes,
            &left_proj,
            &right_proj,
            plan,
            opts,
            tol,
            &float_cols,
            acc,
        )
        .await?;

        return Ok(Phase2LiveResult {
            samples,
            column_attribution: attr_eval.column_attribution,
            attribution_mode: attr_eval.attribution_mode,
            column_attribution_details: attr_eval.column_attribution_details,
            segment_attribution: attr_eval.segment_attribution,
            transition_matrix: attr_eval.transition_matrix,
            within_tolerance_rows: attr_eval.within_tolerance_rows,
            truly_modified_export: attr_eval.truly_modified_export,
            vector_diff: attr_eval.vector_diff,
            triage_collector: attr_eval.triage_collector,
        });
    }

    let samples = hydrate_live_samples(
        left,
        right,
        left_scan_opts,
        right_scan_opts,
        left_fp,
        right_fp,
        est_row_bytes,
        projected_cols,
        max_active_rgs,
        max_rg_bytes,
        &left_proj,
        &right_proj,
        plan,
        opts,
        None,
        &float_cols,
        acc,
    )
    .await?;

    let attr_eval = evaluate_phase2_attribution_and_tolerance(
        left,
        right,
        left_scan_opts,
        right_scan_opts,
        left_fp,
        right_fp,
        est_row_bytes,
        projected_cols,
        chunk_size,
        max_active_rgs,
        max_rg_bytes,
        &left_proj,
        &right_proj,
        plan,
        opts,
        None,
        &float_cols,
        &transition_cols,
        &vec_cols,
        acc,
        matched_rows,
        seg_baseline,
    )
    .await?;

    let truly_modified_export = acc.take_export_mod_stream()?;

    Ok(Phase2LiveResult {
        samples,
        column_attribution: attr_eval.column_attribution,
        attribution_mode: attr_eval.attribution_mode,
        column_attribution_details: attr_eval.column_attribution_details,
        segment_attribution: attr_eval.segment_attribution,
        transition_matrix: attr_eval.transition_matrix,
        within_tolerance_rows: 0,
        truly_modified_export,
        vector_diff: attr_eval.vector_diff,
        triage_collector: attr_eval.triage_collector,
    })
}

#[allow(clippy::too_many_arguments)]
async fn hydrate_live_samples(
    left: &dyn LakeSource,
    right: &dyn LakeSource,
    left_scan_opts: &ScanOptions,
    right_scan_opts: &ScanOptions,
    left_fp: TableScanFootprint,
    right_fp: TableScanFootprint,
    est_row_bytes: usize,
    projected_cols: usize,
    max_active_rgs: usize,
    max_rg_bytes: u64,
    left_proj: &[String],
    right_proj: &[String],
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    tol: Option<(f64, f64)>,
    float_cols: &[bool],
    acc: &DiffAccumulator,
) -> Result<Vec<DiffSample>> {
    let (sel_added, sel_removed, sel_mod) = select_samples_round_robin(opts.sample_limit, acc);

    let mut sample_left_locs: Vec<RowLoc> = Vec::new();
    let mut sample_right_locs: Vec<RowLoc> = Vec::new();
    for &(_, loc) in &sel_added {
        sample_right_locs.push(loc);
    }
    for &cand in &sel_removed {
        if let RemovedCandidate::Loc(loc) = cand {
            sample_left_locs.push(loc);
        }
    }
    for &(_, l_opt, r_loc) in &sel_mod {
        if let Some(l_loc) = l_opt {
            sample_left_locs.push(l_loc);
        }
        sample_right_locs.push(r_loc);
    }

    let total_sample_rows = sample_left_locs.len().max(sample_right_locs.len());
    let use_one_col_samples = should_use_one_col_phase2(
        est_row_bytes,
        projected_cols,
        total_sample_rows,
        max_active_rgs,
        max_rg_bytes,
        Some((left_fp, left_scan_opts)),
        right_fp,
        right_scan_opts,
        &opts.budget,
    );

    if use_one_col_samples {
        return hydrate_samples_live_one_col(
            left,
            right,
            plan,
            opts,
            tol,
            float_cols,
            &sel_added,
            &sel_removed,
            &sel_mod,
            &sample_left_locs,
            &sample_right_locs,
        )
        .await;
    }

    let left_batches = hydrate_locs(left, &sample_left_locs, left_proj, &opts.budget).await?;
    let right_batches = hydrate_locs(right, &sample_right_locs, right_proj, &opts.budget).await?;
    let left_index = index_hydrated(&left_batches);
    let right_index = index_hydrated(&right_batches);

    let mut samples: Vec<DiffSample> =
        Vec::with_capacity(sel_added.len() + sel_removed.len() + sel_mod.len());

    for &(_, loc) in &sel_added {
        if let Some(&(b_idx, r_idx)) = right_index.get(&(loc.file_idx, loc.row_offset)) {
            let batch = &right_batches[b_idx].batch;
            let key = format_aligned_keys(batch, r_idx, &plan.key_columns, false);
            let values = format_aligned_values(batch, r_idx, &plan.value_columns, false);
            samples.push(DiffSample {
                kind: SampleKind::Added,
                key,
                pk_hash: None,
                values,
                changed_columns: BTreeMap::new(),
            });
        }
    }

    for &cand in &sel_removed {
        if let RemovedCandidate::Loc(loc) = cand
            && let Some(&(b_idx, r_idx)) = left_index.get(&(loc.file_idx, loc.row_offset))
        {
            let batch = &left_batches[b_idx].batch;
            let key = format_aligned_keys(batch, r_idx, &plan.key_columns, true);
            let values = format_aligned_values(batch, r_idx, &plan.value_columns, true);
            samples.push(DiffSample {
                kind: SampleKind::Removed,
                key,
                pk_hash: None,
                values,
                changed_columns: BTreeMap::new(),
            });
        }
    }

    for &(_, l_opt, r_loc) in &sel_mod {
        if let (Some(l_loc), Some(&(lb_idx, lr_idx)), Some(&(rb_idx, rr_idx))) = (
            l_opt,
            l_opt.and_then(|l| left_index.get(&(l.file_idx, l.row_offset))),
            right_index.get(&(r_loc.file_idx, r_loc.row_offset)),
        ) {
            let _ = l_loc;
            let l_batch = &left_batches[lb_idx].batch;
            let r_batch = &right_batches[rb_idx].batch;
            let key = format_aligned_keys(r_batch, rr_idx, &plan.key_columns, false);
            let values = format_aligned_values(r_batch, rr_idx, &plan.value_columns, false);
            let changed_columns = compute_changed_columns(
                l_batch,
                lr_idx,
                r_batch,
                rr_idx,
                &plan.value_columns,
                tol,
                float_cols,
            )?;
            samples.push(DiffSample {
                kind: SampleKind::Modified,
                key,
                pk_hash: None,
                values,
                changed_columns,
            });
        }
    }

    drop(left_index);
    drop(right_index);
    drop(left_batches);
    drop(right_batches);
    Ok(samples)
}

#[allow(clippy::too_many_arguments)]
async fn evaluate_phase2_attribution_and_tolerance(
    left: &dyn LakeSource,
    right: &dyn LakeSource,
    left_scan_opts: &ScanOptions,
    right_scan_opts: &ScanOptions,
    left_fp: TableScanFootprint,
    right_fp: TableScanFootprint,
    est_row_bytes: usize,
    projected_cols: usize,
    chunk_size: usize,
    max_active_rgs: usize,
    max_rg_bytes: u64,
    left_proj: &[String],
    right_proj: &[String],
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    tol: Option<(f64, f64)>,
    float_cols: &[bool],
    transition_cols: &[bool],
    vec_cols: &[Option<VectorEncoding>],
    acc: &mut DiffAccumulator,
    matched_rows: u64,
    seg_baseline: Option<&SegmentBaselineTracker>,
) -> Result<Phase2AttrEval> {
    let tolerance_active = tol.is_some() || opts.min_cosine.is_some();
    let vec_tol = opts
        .min_cosine
        .map(|mc| (mc, opts.norm_tol.unwrap_or(0.05)));
    let total_attr_rows = if opts.attribution_exact || tolerance_active {
        acc.modified as usize
    } else {
        acc.modified.min(opts.attribution_samples as u64) as usize
    };
    let use_one_col_attr = should_use_one_col_phase2(
        est_row_bytes,
        projected_cols,
        total_attr_rows,
        max_active_rgs,
        max_rg_bytes,
        Some((left_fp, left_scan_opts)),
        right_fp,
        right_scan_opts,
        &opts.budget,
    );

    // Per-column attribution using a dedicated ColumnarHasher (never double-counting Phase-1 floats).
    let mut column_attribution: BTreeMap<String, u64> = BTreeMap::new();
    let mut col_details_acc: Vec<ColDetailAcc> =
        vec![ColDetailAcc::default(); plan.value_columns.len()];
    let mut transition_accs: Vec<TransitionAccumulator> =
        vec![TransitionAccumulator::default(); plan.value_columns.len()];
    let mut vec_accs: Vec<Option<VectorColAcc>> = plan
        .value_columns
        .iter()
        .enumerate()
        .map(|(idx, col)| {
            vec_cols
                .get(idx)
                .copied()
                .flatten()
                .map(|enc| VectorColAcc::new(col.canonical_name.clone(), enc))
        })
        .collect();
    let mut triage_collector: Option<TriageCollector> = opts
        .write_triage_pack
        .as_ref()
        .map(|_| TriageCollector::new(effective_triage_limit(opts.triage_limit)));
    let mut evaluated_pairs: u64 = 0;
    let mut within_tolerance_rows: u64 = 0;
    let mut truly_modified_cands = BottomK::new(opts.sample_limit);
    let mut truly_modified_export_acc: Option<SpillableSeq<(RowLoc, RowLoc), 16>> =
        (tolerance_active && (opts.write_diff.is_some() || opts.write_dirty_keys.is_some())).then(
            || {
                SpillableSeq::new(
                    &opts.budget,
                    encode_attr_pair,
                    decode_attr_pair,
                    cmp_loc_pair,
                )
            },
        );

    let surviving_seg_cols: Vec<&SegmentColState> = seg_baseline
        .map(|sb| sb.cols.iter().filter(|c| !c.disabled).collect())
        .unwrap_or_default();
    let mut seg_mod_counts: Vec<HashMap<String, u64>> =
        vec![HashMap::new(); surviving_seg_cols.len()];
    let mut seg_indices_by_right_field: HashMap<&str, Vec<usize>> = HashMap::new();
    for (seg_idx, seg_col) in surviving_seg_cols.iter().enumerate() {
        seg_indices_by_right_field
            .entry(seg_col.right_field_name.as_str())
            .or_default()
            .push(seg_idx);
    }

    let mut attr_hasher = ColumnarHasher::new();

    let attr_chunk_size = if use_one_col_attr {
        let raw = (opts.budget.scan_limit() / 8 / est_row_bytes.max(1)).clamp(512, 4096);
        if est_row_bytes >= 4096 {
            raw.min(512)
        } else {
            raw
        }
    } else {
        chunk_size
    };

    let mut attr_stream = acc.take_attribution_stream()?;
    let mut keyed_chunk_buf: Vec<KeyedPair> = Vec::new();
    let mut pair_chunk_buf: Vec<(RowLoc, RowLoc)> = Vec::new();

    while attr_stream.next_chunk(attr_chunk_size, &mut keyed_chunk_buf)? {
        pair_chunk_buf.clear();
        pair_chunk_buf.extend(keyed_chunk_buf.iter().map(|&(_, l, r)| (l, r)));
        let chunk: &[(RowLoc, RowLoc)] = &pair_chunk_buf;
        let l_locs: Vec<RowLoc> = chunk.iter().map(|&(l, _)| l).collect();
        let r_locs: Vec<RowLoc> = chunk.iter().map(|&(_, r)| r).collect();

        if use_one_col_attr {
            let l_requests = build_hydration_requests(&l_locs);
            let r_requests = build_hydration_requests(&r_locs);
            let mut pair_truly_modified = if tolerance_active {
                vec![false; chunk.len()]
            } else {
                Vec::new()
            };
            let mut pending_seg_vals: Vec<Vec<Option<String>>> =
                if tolerance_active && !surviving_seg_cols.is_empty() {
                    vec![vec![None; chunk.len()]; surviving_seg_cols.len()]
                } else {
                    Vec::new()
                };

            if !surviving_seg_cols.is_empty()
                && plan
                    .value_columns
                    .first()
                    .is_none_or(|v| matches!(v.left, ColumnAlignSource::Default(_)))
                && let Some(key_col) = plan.key_columns.first()
                && let ColumnAlignSource::Present { field_name, .. } = &key_col.left
            {
                let l_batches = left
                    .hydrate_columns_cached(
                        &l_requests,
                        std::slice::from_ref(field_name),
                        &opts.budget,
                    )
                    .await?;
                let l_idx_map = index_hydrated(&l_batches);
                for &(l_loc, _) in chunk {
                    hydrated_pos(&l_idx_map, l_loc)?;
                }
                drop(l_idx_map);
                drop(l_batches);
            }

            let chunk_triage_keys: Vec<(String, String)> = if triage_collector.is_some() {
                hydrate_chunk_triage_keys(left, &l_requests, chunk, plan, &opts.budget).await?
            } else {
                Vec::new()
            };

            for (col_idx, val_col) in plan.value_columns.iter().enumerate() {
                let is_float_col = tol.is_some() && float_cols[col_idx];
                let is_trans_col = transition_cols.get(col_idx).copied().unwrap_or(false);
                let vec_enc = vec_accs[col_idx].as_ref().map(|v| v.encoding);
                let need_triage_str = triage_collector.is_some();
                let mut l_hashes = Vec::with_capacity(chunk.len());
                let mut l_meta = Vec::with_capacity(chunk.len());
                let mut l_floats = if is_float_col {
                    Vec::with_capacity(chunk.len())
                } else {
                    Vec::new()
                };
                let mut l_strs = if is_trans_col || need_triage_str {
                    Vec::with_capacity(chunk.len())
                } else {
                    Vec::new()
                };
                let mut l_vecs: Vec<Option<Vec<f64>>> = if vec_enc.is_some() {
                    Vec::with_capacity(chunk.len())
                } else {
                    Vec::new()
                };

                match &val_col.left {
                    ColumnAlignSource::Present { field_name, .. } => {
                        let l_batches = left
                            .hydrate_columns_cached(
                                &l_requests,
                                std::slice::from_ref(field_name),
                                &opts.budget,
                            )
                            .await?;
                        let l_idx_map = index_hydrated(&l_batches);
                        let hashes_by_batch = hash_single_column_across_batches(
                            &l_batches,
                            val_col,
                            true,
                            &mut attr_hasher,
                        )?;
                        for &(l_loc, _) in chunk {
                            let (lb, lr) = hydrated_pos(&l_idx_map, l_loc)?;
                            l_hashes.push(hashes_by_batch[lb][lr]);
                            l_meta.push(extract_cell_null_and_f64(
                                &val_col.left,
                                &l_batches[lb].batch,
                                lr,
                            ));
                            if is_float_col {
                                l_floats.push(extract_float_cell_value(
                                    &val_col.left,
                                    &l_batches[lb].batch,
                                    lr,
                                ));
                            }
                            if is_trans_col || need_triage_str {
                                l_strs.push(format_align_source(
                                    &val_col.left,
                                    &l_batches[lb].batch,
                                    lr,
                                ));
                            }
                            if let Some(enc) = vec_enc {
                                let decoded = decode_align_source_vector(
                                    &val_col.left,
                                    &l_batches[lb].batch,
                                    lr,
                                    enc,
                                    vec_accs[col_idx].as_mut(),
                                    true,
                                );
                                l_vecs.push(decoded);
                            }
                        }
                        drop(l_idx_map);
                        drop(l_batches);
                    }
                    ColumnAlignSource::Default(scalar) => {
                        let h = hash_single_default_column(val_col, scalar, &mut attr_hasher)?;
                        let meta = extract_default_null_and_f64(scalar);
                        l_hashes.resize(chunk.len(), h);
                        l_meta.resize(chunk.len(), meta);
                        if is_float_col {
                            l_floats.resize(chunk.len(), extract_default_float_value(scalar));
                        }
                        if is_trans_col || need_triage_str {
                            l_strs.resize(chunk.len(), format_default_scalar(scalar));
                        }
                        if vec_enc.is_some() {
                            l_vecs.resize(chunk.len(), None);
                        }
                    }
                }

                let mut diff_count = 0u64;
                let detail = &mut col_details_acc[col_idx];
                let trans_acc = &mut transition_accs[col_idx];
                match &val_col.right {
                    ColumnAlignSource::Present { field_name, .. } => {
                        let r_batches = right
                            .hydrate_columns_cached(
                                &r_requests,
                                std::slice::from_ref(field_name),
                                &opts.budget,
                            )
                            .await?;
                        let r_idx_map = index_hydrated(&r_batches);
                        let hashes_by_batch = hash_single_column_across_batches(
                            &r_batches,
                            val_col,
                            false,
                            &mut attr_hasher,
                        )?;
                        let matching_seg_indices = seg_indices_by_right_field
                            .get(field_name.as_str())
                            .map(Vec::as_slice)
                            .unwrap_or(&[]);

                        for (pair_idx, &(_, r_loc)) in chunk.iter().enumerate() {
                            let (rb, rr) = hydrated_pos(&r_idx_map, r_loc)?;
                            if l_hashes[pair_idx] != hashes_by_batch[rb][rr] {
                                let (l_null, l_num) = l_meta[pair_idx];
                                let l_float = is_float_col.then(|| l_floats[pair_idx]).flatten();
                                let l_str = (is_trans_col || triage_collector.is_some())
                                    .then(|| l_strs[pair_idx].as_str());
                                let l_vec = vec_enc.and_then(|_| l_vecs[pair_idx].as_deref());
                                let truly_modified = eval_present_modified_cell(
                                    val_col,
                                    &r_batches[rb].batch,
                                    rr,
                                    PresentLeftCell {
                                        is_null: l_null,
                                        num: l_num,
                                        float: l_float,
                                        str_val: l_str,
                                        vec: l_vec,
                                    },
                                    PresentColConfig {
                                        vec_enc,
                                        vec_tol,
                                        tol,
                                        is_float_col,
                                        is_trans_col,
                                    },
                                    PresentCellTrackers {
                                        vec_acc: vec_accs[col_idx].as_mut(),
                                        triage_collector: triage_collector.as_mut(),
                                        triage_key: chunk_triage_keys.get(pair_idx),
                                        detail,
                                        trans_acc,
                                    },
                                );
                                if truly_modified {
                                    diff_count += 1;
                                    if tolerance_active {
                                        pair_truly_modified[pair_idx] = true;
                                    }
                                }
                            }
                            if !matching_seg_indices.is_empty()
                                && let Some(arr) = r_batches[rb].batch.column_by_name(field_name)
                                && let Some(val) = format_segment_scalar(arr.as_ref(), rr)
                            {
                                if tolerance_active {
                                    for &seg_idx in matching_seg_indices {
                                        pending_seg_vals[seg_idx][pair_idx] = Some(val.clone());
                                    }
                                } else {
                                    for &seg_idx in matching_seg_indices {
                                        *seg_mod_counts[seg_idx].entry(val.clone()).or_insert(0) +=
                                            1;
                                    }
                                }
                            }
                        }
                        drop(r_idx_map);
                        drop(r_batches);
                    }
                    ColumnAlignSource::Default(scalar) => {
                        let r_hash = hash_single_default_column(val_col, scalar, &mut attr_hasher)?;
                        let (r_null, r_num) = extract_default_null_and_f64(scalar);
                        let r_f = is_float_col
                            .then(|| extract_default_float_value(scalar))
                            .flatten();
                        let r_str = (is_trans_col || need_triage_str)
                            .then(|| format_default_scalar(scalar));
                        for pair_idx in 0..chunk.len() {
                            if l_hashes[pair_idx] != r_hash {
                                let within_tol = if let Some((abs_tol, rel_tol)) = tol
                                    && is_float_col
                                {
                                    float_values_within_tolerance(
                                        l_floats[pair_idx],
                                        r_f,
                                        abs_tol,
                                        rel_tol,
                                    )
                                } else {
                                    false
                                };
                                if !within_tol {
                                    diff_count += 1;
                                    let (l_null, l_num) = l_meta[pair_idx];
                                    accumulate_col_detail_diff(
                                        detail, l_null, l_num, r_null, r_num,
                                    );
                                    if is_trans_col && let Some(ref r_s) = r_str {
                                        trans_acc.record(&l_strs[pair_idx], r_s);
                                    }
                                    if let Some(tc) = triage_collector.as_mut()
                                        && let Some((kj, pkh)) = chunk_triage_keys.get(pair_idx)
                                    {
                                        if !l_null && r_null {
                                            tc.push(TriageRecord {
                                                reason: TriageReason::ValToNull,
                                                score: 1.0,
                                                column: Some(val_col.canonical_name.clone()),
                                                key_json: kj.clone(),
                                                pk_hash: pkh.clone(),
                                                before: Some(l_strs[pair_idx].clone()),
                                                after: None,
                                            });
                                        } else if let (Some(lv), Some(rv)) = (l_num, r_num) {
                                            tc.push(TriageRecord {
                                                reason: TriageReason::MaxNumericDelta,
                                                score: (rv - lv).abs(),
                                                column: Some(val_col.canonical_name.clone()),
                                                key_json: kj.clone(),
                                                pk_hash: pkh.clone(),
                                                before: Some(l_strs[pair_idx].clone()),
                                                after: Some(r_str.clone().unwrap_or_default()),
                                            });
                                        }
                                    }
                                    if tolerance_active {
                                        pair_truly_modified[pair_idx] = true;
                                    }
                                }
                            }
                        }
                    }
                }

                if diff_count > 0 {
                    detail.modified_count = detail.modified_count.saturating_add(diff_count);
                    *column_attribution
                        .entry(val_col.canonical_name.clone())
                        .or_insert(0) += diff_count;
                }
            }

            if tolerance_active {
                for (pair_idx, &(l_loc, r_loc)) in chunk.iter().enumerate() {
                    if pair_truly_modified[pair_idx] {
                        evaluated_pairs = evaluated_pairs.saturating_add(1);
                        for (seg_idx, seg_vals) in pending_seg_vals.iter().enumerate() {
                            if let Some(val) = &seg_vals[pair_idx] {
                                *seg_mod_counts[seg_idx].entry(val.clone()).or_insert(0) += 1;
                            }
                        }
                        let pk_hash = keyed_chunk_buf[pair_idx].0;
                        truly_modified_cands.offer(
                            row_priority(SAMPLE_PRIORITY, pk_hash, Some(l_loc), Some(r_loc)),
                            (pk_hash, Some(l_loc), r_loc),
                        );
                        if let Some(exp) = truly_modified_export_acc.as_mut() {
                            exp.push((l_loc, r_loc))?;
                        }
                    } else {
                        within_tolerance_rows = within_tolerance_rows.saturating_add(1);
                    }
                }
            } else {
                evaluated_pairs = evaluated_pairs.saturating_add(chunk.len() as u64);
            }
        } else {
            let l_batches = hydrate_locs(left, &l_locs, left_proj, &opts.budget).await?;
            let l_idx_map = index_hydrated(&l_batches);
            for &(l_loc, _) in chunk {
                hydrated_pos(&l_idx_map, l_loc)?;
            }
            let mut l_col_hashes: Vec<Vec<u128>> = Vec::with_capacity(plan.value_columns.len());
            let mut l_col_meta: Vec<Vec<(bool, Option<f64>)>> =
                Vec::with_capacity(plan.value_columns.len());
            let mut l_col_floats: Vec<Vec<Option<f64>>> = if tolerance_active {
                Vec::with_capacity(plan.value_columns.len())
            } else {
                Vec::new()
            };
            let mut l_col_strs: Vec<Vec<String>> = Vec::with_capacity(plan.value_columns.len());
            let mut l_col_vecs: Vec<Vec<Option<Vec<f64>>>> =
                Vec::with_capacity(plan.value_columns.len());
            let need_triage_str = triage_collector.is_some();
            let chunk_triage_keys: Vec<(String, String)> = if need_triage_str {
                extract_chunk_triage_keys_from_batches(chunk, &l_batches, &l_idx_map, plan)
            } else {
                Vec::new()
            };

            for (col_idx, val_col) in plan.value_columns.iter().enumerate() {
                let is_float_col = tol.is_some() && float_cols[col_idx];
                let is_trans_col = transition_cols.get(col_idx).copied().unwrap_or(false);
                let vec_enc = vec_accs[col_idx].as_ref().map(|v| v.encoding);
                let hashes_by_batch =
                    hash_single_column_across_batches(&l_batches, val_col, true, &mut attr_hasher)?;
                let mut per_row = Vec::with_capacity(chunk.len());
                let mut per_meta = Vec::with_capacity(chunk.len());
                let mut per_float = if is_float_col {
                    Vec::with_capacity(chunk.len())
                } else {
                    Vec::new()
                };
                let mut per_str = if is_trans_col || need_triage_str {
                    Vec::with_capacity(chunk.len())
                } else {
                    Vec::new()
                };
                let mut per_vec = if vec_enc.is_some() {
                    Vec::with_capacity(chunk.len())
                } else {
                    Vec::new()
                };
                for &(l_loc, _) in chunk {
                    let (lb, lr) = hydrated_pos(&l_idx_map, l_loc)?;
                    per_row.push(hashes_by_batch[lb][lr]);
                    per_meta.push(extract_cell_null_and_f64(
                        &val_col.left,
                        &l_batches[lb].batch,
                        lr,
                    ));
                    if is_float_col {
                        per_float.push(extract_float_cell_value(
                            &val_col.left,
                            &l_batches[lb].batch,
                            lr,
                        ));
                    }
                    if is_trans_col || need_triage_str {
                        per_str.push(format_align_source(&val_col.left, &l_batches[lb].batch, lr));
                    }
                    if let Some(enc) = vec_enc {
                        let decoded = decode_align_source_vector(
                            &val_col.left,
                            &l_batches[lb].batch,
                            lr,
                            enc,
                            vec_accs[col_idx].as_mut(),
                            true,
                        );
                        per_vec.push(decoded);
                    }
                }
                l_col_hashes.push(per_row);
                l_col_meta.push(per_meta);
                if tolerance_active {
                    l_col_floats.push(per_float);
                }
                l_col_strs.push(per_str);
                l_col_vecs.push(per_vec);
            }
            drop(l_idx_map);
            drop(l_batches);

            let r_batches = hydrate_locs(right, &r_locs, right_proj, &opts.budget).await?;
            let r_idx_map = index_hydrated(&r_batches);

            let mut chunk_valid_pairs: Vec<(usize, usize, usize)> = Vec::with_capacity(chunk.len());
            for (pair_idx, &(_, r_loc)) in chunk.iter().enumerate() {
                let (rb, rr) = hydrated_pos(&r_idx_map, r_loc)?;
                chunk_valid_pairs.push((pair_idx, rb, rr));
            }
            let mut pair_truly_modified = if tolerance_active {
                vec![false; chunk.len()]
            } else {
                Vec::new()
            };

            for (col_idx, val_col) in plan.value_columns.iter().enumerate() {
                let is_float_col = tol.is_some() && float_cols[col_idx];
                let is_trans_col = transition_cols.get(col_idx).copied().unwrap_or(false);
                let vec_enc = vec_accs[col_idx].as_ref().map(|v| v.encoding);
                let hashes_by_batch = hash_single_column_across_batches(
                    &r_batches,
                    val_col,
                    false,
                    &mut attr_hasher,
                )?;
                let mut diff_count = 0u64;
                let detail = &mut col_details_acc[col_idx];
                let trans_acc = &mut transition_accs[col_idx];
                for &(pair_idx, rb, rr) in &chunk_valid_pairs {
                    if l_col_hashes[col_idx][pair_idx] != hashes_by_batch[rb][rr] {
                        let (l_null, l_num) = l_col_meta[col_idx][pair_idx];
                        let l_float = is_float_col
                            .then(|| l_col_floats[col_idx][pair_idx])
                            .flatten();
                        let l_str = (is_trans_col || triage_collector.is_some())
                            .then(|| l_col_strs[col_idx][pair_idx].as_str());
                        let l_vec = vec_enc.and_then(|_| l_col_vecs[col_idx][pair_idx].as_deref());
                        let truly_modified = eval_present_modified_cell(
                            val_col,
                            &r_batches[rb].batch,
                            rr,
                            PresentLeftCell {
                                is_null: l_null,
                                num: l_num,
                                float: l_float,
                                str_val: l_str,
                                vec: l_vec,
                            },
                            PresentColConfig {
                                vec_enc,
                                vec_tol,
                                tol,
                                is_float_col,
                                is_trans_col,
                            },
                            PresentCellTrackers {
                                vec_acc: vec_accs[col_idx].as_mut(),
                                triage_collector: triage_collector.as_mut(),
                                triage_key: chunk_triage_keys.get(pair_idx),
                                detail,
                                trans_acc,
                            },
                        );
                        if truly_modified {
                            diff_count += 1;
                            if tolerance_active {
                                pair_truly_modified[pair_idx] = true;
                            }
                        }
                    }
                }
                if diff_count > 0 {
                    detail.modified_count = detail.modified_count.saturating_add(diff_count);
                    *column_attribution
                        .entry(val_col.canonical_name.clone())
                        .or_insert(0) += diff_count;
                }
            }

            if tolerance_active {
                for &(pair_idx, _, _) in &chunk_valid_pairs {
                    let (l_loc, r_loc) = chunk[pair_idx];
                    if pair_truly_modified[pair_idx] {
                        evaluated_pairs = evaluated_pairs.saturating_add(1);
                        let pk_hash = keyed_chunk_buf[pair_idx].0;
                        truly_modified_cands.offer(
                            row_priority(SAMPLE_PRIORITY, pk_hash, Some(l_loc), Some(r_loc)),
                            (pk_hash, Some(l_loc), r_loc),
                        );
                        if let Some(exp) = truly_modified_export_acc.as_mut() {
                            exp.push((l_loc, r_loc))?;
                        }
                    } else {
                        within_tolerance_rows = within_tolerance_rows.saturating_add(1);
                    }
                }
            } else {
                evaluated_pairs = evaluated_pairs.saturating_add(chunk_valid_pairs.len() as u64);
            }

            if !surviving_seg_cols.is_empty() && !chunk_valid_pairs.is_empty() {
                for (seg_idx, seg_col) in surviving_seg_cols.iter().enumerate() {
                    let counts = &mut seg_mod_counts[seg_idx];
                    for &(pair_idx, rb, rr) in &chunk_valid_pairs {
                        if tolerance_active && !pair_truly_modified[pair_idx] {
                            continue;
                        }
                        if let Some(arr) = r_batches[rb]
                            .batch
                            .column_by_name(&seg_col.right_field_name)
                            && let Some(val) = format_segment_scalar(arr.as_ref(), rr)
                        {
                            *counts.entry(val).or_insert(0) += 1;
                        }
                    }
                }
            }

            drop(r_idx_map);
            drop(r_batches);
        }
    }

    drop(attr_stream);
    drop(keyed_chunk_buf);
    drop(pair_chunk_buf);

    let attribution_mode = if opts.attribution_exact
        || tolerance_active
        || acc.modified <= opts.attribution_samples as u64
    {
        AttributionMode::Exact
    } else {
        AttributionMode::Sampled
    };

    let post_tol_modified = acc.modified.saturating_sub(within_tolerance_rows);
    let mut column_attribution_details = Vec::new();
    for (col_idx, val_col) in plan.value_columns.iter().enumerate() {
        let detail = &col_details_acc[col_idx];
        if detail.modified_count == 0 {
            continue;
        }
        let denominator = match attribution_mode {
            AttributionMode::Sampled => evaluated_pairs,
            AttributionMode::Exact => matched_rows.max(detail.modified_count),
        };
        let est_col_mod = match attribution_mode {
            AttributionMode::Sampled => {
                if evaluated_pairs == 0 {
                    0.0
                } else {
                    (detail.modified_count as f64 / evaluated_pairs as f64)
                        * post_tol_modified as f64
                }
            }
            AttributionMode::Exact => detail.modified_count as f64,
        };
        let mut match_pct = if denominator == 0 || matched_rows == 0 {
            100.0
        } else {
            (100.0 * (1.0 - (est_col_mod / matched_rows as f64))).clamp(0.0, 100.0)
        };
        if detail.modified_count > 0 && match_pct >= 100.0 {
            match_pct = 99.9999;
        }
        let mean_delta = if detail.numeric_pairs > 0 {
            Some(detail.sum_delta.total() / detail.numeric_pairs as f64)
        } else {
            None
        };
        column_attribution_details.push(ColumnAttributionDetail {
            column: val_col.canonical_name.clone(),
            modified_count: detail.modified_count,
            denominator,
            match_pct,
            null_to_val: detail.null_to_val,
            val_to_null: detail.val_to_null,
            mean_delta,
            max_abs_delta: detail.max_abs_delta,
        });
    }
    column_attribution_details.sort_by(|a, b| {
        b.modified_count
            .cmp(&a.modified_count)
            .then_with(|| a.column.cmp(&b.column))
    });

    let segment_attribution = compute_segment_attribution(
        seg_baseline,
        &surviving_seg_cols,
        &seg_mod_counts,
        evaluated_pairs,
    );

    let transition_matrix =
        finalize_transition_matrix(&plan.value_columns, &col_details_acc, transition_accs);

    let truly_modified_export = match truly_modified_export_acc {
        Some(seq) => Some(seq.into_stream()?),
        None => None,
    };

    let vector_diff: Vec<VectorDiffSummary> = vec_accs
        .into_iter()
        .flatten()
        .filter(|v| {
            v.matched_pairs > 0
                || v.dim_mismatch_rows > 0
                || v.zero_vector_pairs > 0
                || v.nan_vector_pairs > 0
        })
        .map(VectorColAcc::finish)
        .collect();

    Ok(Phase2AttrEval {
        column_attribution,
        attribution_mode,
        column_attribution_details,
        segment_attribution,
        transition_matrix,
        within_tolerance_rows,
        truly_modified_cands,
        truly_modified_export,
        vector_diff,
        triage_collector,
    })
}

async fn hydrate_phase2_against_snap(
    right: &dyn LakeSource,
    right_meta: &TableSnapshotMeta,
    right_scan_opts: &ScanOptions,
    right_fp: TableScanFootprint,
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    acc: &DiffAccumulator,
) -> Result<Vec<DiffSample>> {
    let (sel_added, sel_removed, sel_mod) = select_samples_round_robin(opts.sample_limit, acc);
    let right_proj = collect_projected_columns(plan, false);

    let mut right_locs: Vec<RowLoc> = Vec::new();
    for &(_, loc) in &sel_added {
        right_locs.push(loc);
    }
    for &(_, _, r_loc) in &sel_mod {
        right_locs.push(r_loc);
    }

    let projected_cols = plan.key_columns.len() + plan.value_columns.len();
    let est_row_bytes = if right_fp.est_row_bytes > 0 {
        right_fp.est_row_bytes
    } else {
        right_meta.est_row_bytes
    };
    let max_active_rgs = count_active_rgs(right_meta, right_scan_opts);
    let use_one_col = should_use_one_col_phase2(
        est_row_bytes,
        projected_cols,
        right_locs.len(),
        max_active_rgs,
        right_fp.max_rg_proj_data_bytes,
        None,
        right_fp,
        right_scan_opts,
        &opts.budget,
    );

    if use_one_col {
        return hydrate_samples_snap_one_col(
            right,
            plan,
            opts,
            &sel_added,
            &sel_removed,
            &sel_mod,
            &right_locs,
        )
        .await;
    }

    let right_batches = hydrate_locs(right, &right_locs, &right_proj, &opts.budget).await?;
    let right_index = index_hydrated(&right_batches);

    let mut samples: Vec<DiffSample> =
        Vec::with_capacity(sel_added.len() + sel_removed.len() + sel_mod.len());

    for &(_, loc) in &sel_added {
        if let Some(&(b_idx, r_idx)) = right_index.get(&(loc.file_idx, loc.row_offset)) {
            let batch = &right_batches[b_idx].batch;
            let key = format_aligned_keys(batch, r_idx, &plan.key_columns, false);
            let values = format_aligned_values(batch, r_idx, &plan.value_columns, false);
            samples.push(DiffSample {
                kind: SampleKind::Added,
                key,
                pk_hash: None,
                values,
                changed_columns: BTreeMap::new(),
            });
        }
    }

    for &cand in &sel_removed {
        if let RemovedCandidate::HashOnly(pk_hash) = cand {
            samples.push(DiffSample {
                kind: SampleKind::Removed,
                key: format!(
                    "hash:0x{pk_hash:032x} (snapshot hashes only; baseline file unavailable)"
                ),
                pk_hash: Some(format!("0x{pk_hash:032x}")),
                values: BTreeMap::new(),
                changed_columns: BTreeMap::new(),
            });
        }
    }

    for &(_, _, r_loc) in &sel_mod {
        if let Some(&(b_idx, r_idx)) = right_index.get(&(r_loc.file_idx, r_loc.row_offset)) {
            let batch = &right_batches[b_idx].batch;
            let key = format_aligned_keys(batch, r_idx, &plan.key_columns, false);
            let values = format_aligned_values(batch, r_idx, &plan.value_columns, false);
            samples.push(DiffSample {
                kind: SampleKind::Modified,
                key,
                pk_hash: None,
                values,
                changed_columns: BTreeMap::new(),
            });
        }
    }

    Ok(samples)
}

#[allow(clippy::type_complexity)]
fn select_samples_round_robin(
    limit: usize,
    acc: &DiffAccumulator,
) -> (
    Vec<(u128, RowLoc)>,
    Vec<RemovedCandidate>,
    Vec<(u128, Option<RowLoc>, RowLoc)>,
) {
    let added = acc.added_cands.sorted();
    let removed: Vec<RemovedCandidate> = acc
        .removed_cands
        .sorted()
        .into_iter()
        .map(|(pk_hash, loc)| {
            loc.map_or(RemovedCandidate::HashOnly(pk_hash), RemovedCandidate::Loc)
        })
        .collect();
    let modified = acc.mod_cands.sorted();
    let mut sel_added = Vec::new();
    let mut sel_removed = Vec::new();
    let mut sel_mod = Vec::new();
    let mut ai = 0usize;
    let mut ri = 0usize;
    let mut mi = 0usize;
    let mut picked = 0usize;

    while picked < limit {
        let mut progressed = false;
        // In `--against` snapshot mode, prioritize `Removed` first so even `--sample 1`
        // preserves explicit hash-only removed-row disclosure whenever `removed > 0`.
        if acc.against_snap && ri < removed.len() && picked < limit {
            sel_removed.push(removed[ri]);
            ri += 1;
            picked += 1;
            progressed = true;
        }
        if ai < added.len() && picked < limit {
            sel_added.push(added[ai]);
            ai += 1;
            picked += 1;
            progressed = true;
        }
        if !acc.against_snap && ri < removed.len() && picked < limit {
            sel_removed.push(removed[ri]);
            ri += 1;
            picked += 1;
            progressed = true;
        }
        if mi < modified.len() && picked < limit {
            sel_mod.push(modified[mi]);
            mi += 1;
            picked += 1;
            progressed = true;
        }
        if !progressed {
            break;
        }
    }

    (sel_added, sel_removed, sel_mod)
}

fn dup_stats(
    key_columns: &[String],
    total_rows: u64,
    duplicate_pk_rows: u64,
    side: &DupSideAcc,
) -> DuplicateKeyStats {
    let observed_pct = if total_rows == 0 {
        0.0
    } else {
        duplicate_pk_rows as f64 * 100.0 / total_rows as f64
    };
    DuplicateKeyStats {
        key_columns: key_columns.to_vec(),
        total_rows,
        duplicate_pk_rows,
        participating_rows: side.participating_rows,
        distinct_duplicate_keys: side.distinct_keys,
        observed_pct,
        max_duplicate_key_pct: None,
        reused_from_diff: false,
    }
}

/// Materialize exact key tuples for the bounded top-N duplicate candidates of one side.
///
/// Each candidate carries a row location from either source (same canonical key ⇒ same key
/// values). Candidates without any location (snapshot baselines) are reported hash-only
/// (`key = {}`, `pk_hash = Some(..)`).
async fn hydrate_dup_samples(
    left: Option<&dyn LakeSource>,
    right: Option<&dyn LakeSource>,
    plan: &SchemaAlignmentPlan,
    cands: &[DupCandidate],
    budget: &MemoryBudget,
) -> Result<Vec<DuplicateKeySample>> {
    if cands.is_empty() {
        return Ok(Vec::new());
    }
    let key_fields = |use_left: bool| -> Vec<String> {
        let mut out: Vec<String> = Vec::with_capacity(plan.key_columns.len());
        for k in &plan.key_columns {
            let src = if use_left { &k.left } else { &k.right };
            if let ColumnAlignSource::Present { field_name, .. } = src
                && !out.contains(field_name)
            {
                out.push(field_name.clone());
            }
        }
        out
    };
    let mut side_batches: [Vec<HydratedBatch>; 2] = [Vec::new(), Vec::new()];
    for (slot, (use_left, source)) in [(true, left), (false, right)].into_iter().enumerate() {
        let locs: Vec<RowLoc> = cands
            .iter()
            .filter_map(|c| c.loc.filter(|(_, from_left)| *from_left == use_left))
            .map(|(loc, _)| loc)
            .collect();
        if let Some(src) = source
            && !locs.is_empty()
        {
            side_batches[slot] = src
                .hydrate_rows_with_budget(
                    &build_hydration_requests(&locs),
                    &key_fields(use_left),
                    budget,
                )
                .await?;
        }
    }
    let side_idx = [
        index_hydrated(&side_batches[0]),
        index_hydrated(&side_batches[1]),
    ];
    let mut out = Vec::with_capacity(cands.len());
    for cand in cands {
        let hit = cand.loc.and_then(|(loc, from_left)| {
            let slot = usize::from(!from_left);
            side_idx[slot]
                .get(&(loc.file_idx, loc.row_offset))
                .map(|&(b, r)| (slot, from_left, b, r))
        });
        let Some((slot, from_left, b_idx, r_idx)) = hit else {
            out.push(DuplicateKeySample {
                key: OrderedJsonMap::default(),
                count: cand.count,
                pk_hash: Some(format!("0x{:032x}", cand.pk_hash)),
            });
            continue;
        };
        let batch = &side_batches[slot][b_idx].batch;
        let mut key = Vec::with_capacity(plan.key_columns.len());
        for k in &plan.key_columns {
            let src = if from_left { &k.left } else { &k.right };
            let value = match src {
                ColumnAlignSource::Present { field_name, .. } => batch
                    .column_by_name(field_name)
                    .map_or(serde_json::Value::Null, |col| {
                        crate::arrow_fmt::arrow_cell_to_json(col.as_ref(), r_idx)
                    }),
                ColumnAlignSource::Default(scalar) => {
                    serde_json::Value::String(format_default_scalar(scalar))
                }
            };
            key.push((k.canonical_name.clone(), value));
        }
        out.push(DuplicateKeySample {
            key: OrderedJsonMap(key),
            count: cand.count,
            pk_hash: None,
        });
    }
    Ok(out)
}

async fn hydrate_locs(
    source: &dyn LakeSource,
    locs: &[RowLoc],
    projected_columns: &[String],
    budget: &MemoryBudget,
) -> Result<Vec<HydratedBatch>> {
    if locs.is_empty() {
        return Ok(Vec::new());
    }
    let requests = build_hydration_requests(locs);
    source
        .hydrate_rows_with_budget(&requests, projected_columns, budget)
        .await
}

/// Position of `loc` in hydrated batches. Phase 2 re-reads rows the scan already saw, so a
/// missing row means the source changed or misbehaved: fail closed (exit 2) rather than drop
/// the pair from the tolerance verdict, attribution, samples, and exports.
fn hydrated_pos(
    idx_map: &HashMap<(u32, u32), (usize, usize)>,
    loc: RowLoc,
) -> Result<(usize, usize)> {
    idx_map
        .get(&(loc.file_idx, loc.row_offset))
        .copied()
        .ok_or_else(|| {
            LakeDiffError::External(format!(
                "hydrated batch missing row loc ({}, {})",
                loc.file_idx, loc.row_offset
            ))
        })
}

fn hash_single_column_across_batches(
    batches: &[HydratedBatch],
    col: &AlignedColumn,
    use_left: bool,
    hasher: &mut ColumnarHasher,
) -> Result<Vec<Vec<u128>>> {
    let mut out = Vec::with_capacity(batches.len());
    let src = if use_left { &col.left } else { &col.right };
    for hb in batches {
        let batch_schema = hb.batch.schema();
        let input = match src {
            ColumnAlignSource::Present { field_name, .. } => {
                match batch_schema.index_of(field_name) {
                    Ok(idx) => ColumnInput::BatchCol(idx),
                    Err(_) => ColumnInput::Default(&DefaultScalar::Null),
                }
            }
            ColumnAlignSource::Default(scalar) => ColumnInput::Default(scalar),
        };
        let spec = ColumnHashSpec {
            canonical_name: &col.canonical_name,
            input,
        };
        let hashes = hasher.hash_columns_with_defaults(&hb.batch, &[spec])?;
        out.push(hashes.to_vec());
    }
    Ok(out)
}

fn compute_changed_columns(
    l_batch: &RecordBatch,
    l_row: usize,
    r_batch: &RecordBatch,
    r_row: usize,
    value_columns: &[AlignedColumn],
    tol: Option<(f64, f64)>,
    float_cols: &[bool],
) -> Result<BTreeMap<String, (String, String)>> {
    let mut changed = BTreeMap::new();
    let mut hasher = ColumnarHasher::new();
    let l_schema = l_batch.schema();
    let r_schema = r_batch.schema();

    for (col_idx, col) in value_columns.iter().enumerate() {
        let l_input = match &col.left {
            ColumnAlignSource::Present { field_name, .. } => match l_schema.index_of(field_name) {
                Ok(idx) => ColumnInput::BatchCol(idx),
                Err(_) => ColumnInput::Default(&DefaultScalar::Null),
            },
            ColumnAlignSource::Default(s) => ColumnInput::Default(s),
        };
        let r_input = match &col.right {
            ColumnAlignSource::Present { field_name, .. } => match r_schema.index_of(field_name) {
                Ok(idx) => ColumnInput::BatchCol(idx),
                Err(_) => ColumnInput::Default(&DefaultScalar::Null),
            },
            ColumnAlignSource::Default(s) => ColumnInput::Default(s),
        };

        let l_hash = hasher.hash_columns_with_defaults(
            l_batch,
            &[ColumnHashSpec {
                canonical_name: &col.canonical_name,
                input: l_input,
            }],
        )?[l_row];
        let r_hash = hasher.hash_columns_with_defaults(
            r_batch,
            &[ColumnHashSpec {
                canonical_name: &col.canonical_name,
                input: r_input,
            }],
        )?[r_row];

        if l_hash != r_hash {
            if let Some((abs_tol, rel_tol)) = tol
                && float_cols.get(col_idx).copied().unwrap_or(false)
            {
                let lf = extract_float_cell_value(&col.left, l_batch, l_row);
                let rf = extract_float_cell_value(&col.right, r_batch, r_row);
                if float_values_within_tolerance(lf, rf, abs_tol, rel_tol) {
                    continue;
                }
            }
            let l_disp = format_align_source(&col.left, l_batch, l_row);
            let r_disp = format_align_source(&col.right, r_batch, r_row);
            changed.insert(col.canonical_name.clone(), (l_disp, r_disp));
        }
    }
    Ok(changed)
}

fn format_aligned_keys(
    batch: &RecordBatch,
    row: usize,
    key_columns: &[AlignedColumn],
    use_left: bool,
) -> String {
    let parts: Vec<String> = key_columns
        .iter()
        .map(|k| {
            let src = if use_left { &k.left } else { &k.right };
            format_align_source(src, batch, row)
        })
        .collect();
    parts.join(", ")
}

struct PresentLeftCell<'a> {
    is_null: bool,
    num: Option<f64>,
    float: Option<f64>,
    str_val: Option<&'a str>,
    vec: Option<&'a [f64]>,
}

#[derive(Clone, Copy)]
struct PresentColConfig {
    vec_enc: Option<VectorEncoding>,
    vec_tol: Option<(f64, f64)>,
    tol: Option<(f64, f64)>,
    is_float_col: bool,
    is_trans_col: bool,
}

struct PresentCellTrackers<'a> {
    vec_acc: Option<&'a mut VectorColAcc>,
    triage_collector: Option<&'a mut TriageCollector>,
    triage_key: Option<&'a (String, String)>,
    detail: &'a mut ColDetailAcc,
    trans_acc: &'a mut TransitionAccumulator,
}

fn eval_present_modified_cell(
    val_col: &AlignedColumn,
    r_batch: &RecordBatch,
    rr: usize,
    left: PresentLeftCell<'_>,
    cfg: PresentColConfig,
    trackers: PresentCellTrackers<'_>,
) -> bool {
    let mut vec_acc = trackers.vec_acc;
    let mut triage_collector = trackers.triage_collector;
    let triage_key = trackers.triage_key;
    let detail = trackers.detail;
    let trans_acc = trackers.trans_acc;

    let (r_null, r_num) = extract_cell_null_and_f64(&val_col.right, r_batch, rr);
    let l_str_val = left.str_val.unwrap_or_default();
    let within_tol = if let Some(enc) = cfg.vec_enc {
        let r_vec = decode_align_source_vector(
            &val_col.right,
            r_batch,
            rr,
            enc,
            vec_acc.as_deref_mut(),
            false,
        );
        let mut vec_within = false;
        if let Some(v_acc) = vec_acc {
            if let (Some(lv), Some(rv)) = (left.vec, r_vec.as_deref()) {
                if lv.len() == rv.len() && lv.iter().zip(rv.iter()).all(|(&a, &b)| a == b) {
                    return false;
                }
                let metrics = VectorPairMetrics::compute(lv, rv);
                vec_within = v_acc.record_pair(&metrics, cfg.vec_tol);
                if let Some(tc) = triage_collector.as_deref_mut()
                    && let Some((kj, pkh)) = triage_key
                    && !vec_within
                {
                    let r_str = format_align_source(&val_col.right, r_batch, rr);
                    tc.push(TriageRecord {
                        reason: TriageReason::MaxCosineDistance,
                        score: metrics.cosine_distance,
                        column: Some(val_col.canonical_name.clone()),
                        key_json: kj.clone(),
                        pk_hash: pkh.clone(),
                        before: Some(l_str_val.to_owned()),
                        after: Some(r_str),
                    });
                }
            } else {
                v_acc.drifted_pairs = v_acc.drifted_pairs.saturating_add(1);
            }
        }
        vec_within
    } else if let Some((abs_tol, rel_tol)) = cfg.tol
        && cfg.is_float_col
    {
        let r_f = extract_float_cell_value(&val_col.right, r_batch, rr);
        float_values_within_tolerance(left.float, r_f, abs_tol, rel_tol)
    } else {
        false
    };
    if within_tol {
        return false;
    }

    accumulate_col_detail_diff(detail, left.is_null, left.num, r_null, r_num);
    if cfg.is_trans_col {
        let r_str = format_align_source(&val_col.right, r_batch, rr);
        trans_acc.record(l_str_val, &r_str);
    }
    if let Some(tc) = triage_collector
        && let Some((kj, pkh)) = triage_key
    {
        if !left.is_null && r_null {
            tc.push(TriageRecord {
                reason: TriageReason::ValToNull,
                score: 1.0,
                column: Some(val_col.canonical_name.clone()),
                key_json: kj.clone(),
                pk_hash: pkh.clone(),
                before: Some(l_str_val.to_owned()),
                after: None,
            });
        } else if let (Some(lv), Some(rv)) = (left.num, r_num) {
            let delta = (rv - lv).abs();
            let r_str = format_align_source(&val_col.right, r_batch, rr);
            tc.push(TriageRecord {
                reason: TriageReason::MaxNumericDelta,
                score: delta,
                column: Some(val_col.canonical_name.clone()),
                key_json: kj.clone(),
                pk_hash: pkh.clone(),
                before: Some(l_str_val.to_owned()),
                after: Some(r_str),
            });
        }
    }
    true
}

fn format_aligned_values(
    batch: &RecordBatch,
    row: usize,
    value_columns: &[AlignedColumn],
    use_left: bool,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for col in value_columns {
        let src = if use_left { &col.left } else { &col.right };
        map.insert(
            col.canonical_name.clone(),
            format_align_source(src, batch, row),
        );
    }
    map
}

fn format_align_source(src: &ColumnAlignSource, batch: &RecordBatch, row: usize) -> String {
    match src {
        ColumnAlignSource::Present { field_name, .. } => match batch.column_by_name(field_name) {
            Some(arr) => format_arrow_value(arr.as_ref(), row),
            None => "NULL".to_owned(),
        },
        ColumnAlignSource::Default(scalar) => format_default_scalar(scalar),
    }
}

fn format_default_scalar(scalar: &DefaultScalar) -> String {
    match scalar {
        DefaultScalar::Null => "NULL".to_owned(),
        DefaultScalar::Bool(b) => b.to_string(),
        DefaultScalar::Int(v) => v.to_string(),
        DefaultScalar::UInt(v) => v.to_string(),
        DefaultScalar::Float32(v) => format!("{v}"),
        DefaultScalar::Float64(v) => format!("{v}"),
        DefaultScalar::Decimal { unscaled, scale } => {
            crate::arrow_fmt::format_decimal_str(&unscaled.to_string(), *scale)
        }
        DefaultScalar::String(s) => s.clone(),
        DefaultScalar::Binary(b) => crate::arrow_fmt::format_hex_bytes(b, Some(256)),
        DefaultScalar::DateDays(d) => format!("date_days({d})"),
        DefaultScalar::TimestampNs { nanos, .. } => format!("ts_ns({nanos})"),
        DefaultScalar::List(items) => {
            let parts: Vec<String> = items.iter().take(64).map(format_default_scalar).collect();
            if items.len() > 64 {
                format!("[{}, ...]", parts.join(", "))
            } else {
                format!("[{}]", parts.join(", "))
            }
        }
        DefaultScalar::Struct(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .take(64)
                .map(|(k, v)| format!("{k}: {}", format_default_scalar(v)))
                .collect();
            if fields.len() > 64 {
                format!("{{{}, ...}}", parts.join(", "))
            } else {
                format!("{{{}}}", parts.join(", "))
            }
        }
        DefaultScalar::Map(entries) => {
            let parts: Vec<String> = entries
                .iter()
                .take(64)
                .map(|(k, v)| format!("{}: {}", format_default_scalar(k), format_default_scalar(v)))
                .collect();
            if entries.len() > 64 {
                format!("{{{}, ...}}", parts.join(", "))
            } else {
                format!("{{{}}}", parts.join(", "))
            }
        }
    }
}

fn format_arrow_value(array: &dyn Array, row: usize) -> String {
    crate::arrow_fmt::format_sample_cell(array, row, 512)
}

fn build_snap_right_plan(
    right_schema: &Schema,
    effective_keys: &[String],
    opts: &DiffOptions,
) -> Result<SchemaAlignmentPlan> {
    let align_opts = SchemaAlignOptions {
        mode: opts.schema_mode,
        ignore_columns: opts.ignore_columns.clone(),
        renames: opts.renames.clone(),
        coerce_naive_utc: opts.coerce_naive_utc,
    };
    validate_renames(right_schema, &align_opts)?;

    let ignored: HashSet<&str> = opts.ignore_columns.iter().map(String::as_str).collect();
    let key_set: HashSet<&str> = effective_keys.iter().map(String::as_str).collect();

    let mut key_cols = Vec::with_capacity(effective_keys.len());
    let mut val_cols = Vec::new();
    let mut seen_keys = HashSet::with_capacity(effective_keys.len());

    // Map canonical name -> (right_field_index, right_field_name)
    let mut by_canonical: HashMap<&str, (usize, &str)> = HashMap::new();
    for (idx, field) in right_schema.fields().iter().enumerate() {
        let raw = field.name().as_str();
        let canonical = opts.renames.get(raw).map_or(raw, String::as_str);
        if ignored.contains(raw) || ignored.contains(canonical) {
            continue;
        }
        by_canonical.insert(canonical, (idx, raw));
        if key_set.contains(canonical) {
            seen_keys.insert(canonical);
        } else {
            val_cols.push(AlignedColumn {
                canonical_name: canonical.to_owned(),
                is_key: false,
                left: ColumnAlignSource::Default(DefaultScalar::Null),
                right: ColumnAlignSource::Present {
                    field_index: idx,
                    field_name: raw.to_owned(),
                },
                compat: None,
            });
        }
    }

    for k in effective_keys {
        if let Some(&(idx, raw)) = by_canonical.get(k.as_str()) {
            key_cols.push(AlignedColumn {
                canonical_name: k.clone(),
                is_key: true,
                left: ColumnAlignSource::Default(DefaultScalar::Null),
                right: ColumnAlignSource::Present {
                    field_index: idx,
                    field_name: raw.to_owned(),
                },
                compat: None,
            });
        } else {
            return Err(LakeDiffError::InvalidContract(format!(
                "key column `{k}` not found in target schema"
            )));
        }
    }

    val_cols.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));

    Ok(SchemaAlignmentPlan {
        diff: SchemaDiff::default(),
        key_columns: key_cols,
        value_columns: val_cols,
    })
}

fn collect_projected_columns(plan: &SchemaAlignmentPlan, use_left: bool) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut cols = Vec::new();
    for col in plan.key_columns.iter().chain(plan.value_columns.iter()) {
        let src = if use_left { &col.left } else { &col.right };
        if let ColumnAlignSource::Present { field_name, .. } = src
            && seen.insert(field_name.clone())
        {
            cols.push(field_name.clone());
        }
    }
    cols
}

fn validate_tier2_key_columns(
    left: &Schema,
    right: &Schema,
    key_columns: &[String],
    opts: &SchemaAlignOptions,
) -> Result<()> {
    validate_aligned_keys(left, right, key_columns, opts)
}

fn append_ducklake_row_id_field(schema: &Schema) -> Schema {
    if schema.index_of(DUCKLAKE_ROW_ID_COL).is_ok() {
        return schema.clone();
    }
    let mut fields: Vec<Arc<Field>> = schema.fields().iter().cloned().collect();
    fields.push(Arc::new(Field::new(
        DUCKLAKE_ROW_ID_COL,
        DataType::Int64,
        false,
    )));
    Schema::new_with_metadata(fields, schema.metadata().clone())
}

fn build_schema_compat_findings(schema_diff: &SchemaDiff, opts: &DiffOptions) -> Vec<Finding> {
    let mut findings = Vec::new();
    for change in &schema_diff.changed {
        match change.compat {
            SchemaCompat::LossyNumeric => {
                findings.push(Finding {
                    rule_id: "diff.lossy_numeric".to_owned(),
                    severity: if opts.strict || opts.schema_mode == SchemaMode::Strict {
                        Severity::Error
                    } else {
                        Severity::Warning
                    },
                    column: Some(change.name.clone()),
                    message: format!(
                        "lossy numeric type change on `{}`: {} -> {}",
                        change.name, change.left_type, change.right_type
                    ),
                    location: None,
                });
            }
            SchemaCompat::TimezoneMismatch => {
                findings.push(Finding {
                    rule_id: "diff.timezone_mismatch".to_owned(),
                    severity: if opts.strict || opts.schema_mode == SchemaMode::Strict {
                        Severity::Error
                    } else {
                        Severity::Warning
                    },
                    column: Some(change.name.clone()),
                    message: format!(
                        "timestamp timezone mismatch on `{}`: {} -> {}",
                        change.name, change.left_type, change.right_type
                    ),
                    location: None,
                });
            }
            SchemaCompat::Incompatible
            | SchemaCompat::Exact
            | SchemaCompat::RepresentationDiff
            | SchemaCompat::Widening => {}
        }
    }
    findings
}

fn parallel_hash_workers(budget: &MemoryBudget, est_row_bytes: usize) -> usize {
    if est_row_bytes >= 4096 || budget.state_limit() < 8 * 1024 * 1024 {
        1
    } else {
        budget.max_local_readers().clamp(1, 4)
    }
}

/// Strictly in-place 8-bit American Flag MSD partition by `l1_bucket()`, followed by
/// parallel in-place unstable sort of the 256 disjoint bucket slices.
fn partition_and_parallel_sort(
    records: &mut [InFlightRecord],
    workers: usize,
) -> [usize; NUM_BUCKETS + 1] {
    let mut counts = [0usize; NUM_BUCKETS];
    for r in records.iter() {
        counts[r.l1_bucket() as usize] += 1;
    }
    let mut offsets = [0usize; NUM_BUCKETS + 1];
    for b in 0..NUM_BUCKETS {
        offsets[b + 1] = offsets[b] + counts[b];
    }
    let mut cursors = [0usize; NUM_BUCKETS];
    cursors.copy_from_slice(&offsets[..NUM_BUCKETS]);
    for b in 0..NUM_BUCKETS {
        while cursors[b] < offsets[b + 1] {
            let idx = cursors[b];
            let target = records[idx].l1_bucket() as usize;
            if target == b {
                cursors[b] += 1;
            } else {
                let dst = cursors[target];
                records.swap(idx, dst);
                cursors[target] += 1;
            }
        }
    }

    if workers <= 1 || records.len() < 4096 {
        for b in 0..NUM_BUCKETS {
            sort_records_in_place(&mut records[offsets[b]..offsets[b + 1]]);
        }
        return offsets;
    }

    let mut slices: Vec<&mut [InFlightRecord]> = Vec::with_capacity(NUM_BUCKETS);
    let mut rest = records;
    for b in 0..NUM_BUCKETS {
        let len = offsets[b + 1] - offsets[b];
        let (head, tail) = rest.split_at_mut(len);
        slices.push(head);
        rest = tail;
    }

    let chunk_size = NUM_BUCKETS.div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        for chunk in slices.chunks_mut(chunk_size) {
            scope.spawn(move || {
                for slice in chunk {
                    sort_records_in_place(slice);
                }
            });
        }
    });

    offsets
}

/// Outcome of probing one record against the in-memory build side.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ProbeMatch {
    /// Claimed an identical build row.
    Matched,
    /// No build row has this key and value.
    Unmatched,
    /// Every identical build row was already claimed by another probe copy. Which copies
    /// claimed them depends on arrival order, so the pairing is not reproducible.
    Contested,
}

/// Claims the first unclaimed build row identical to `rec`. Build copies are sorted by
/// location, so build-side duplicates always pair from the lowest location, as in the spilled
/// merge; probe-side copies pair in arrival order, which `Contested` reports.
#[inline]
fn try_match_probe_record(
    build_vec: &[InFlightRecord],
    offsets: &[usize; NUM_BUCKETS + 1],
    visited: &[AtomicU64],
    rec: InFlightRecord,
) -> ProbeMatch {
    let b = rec.l1_bucket() as usize;
    let base = offsets[b];
    let slice = &build_vec[base..offsets[b + 1]];
    let start = slice.partition_point(|r| r.pk_hash < rec.pk_hash);
    let mut idx = start;
    let mut outcome = ProbeMatch::Unmatched;
    while idx < slice.len() && slice[idx].pk_hash == rec.pk_hash {
        let global_idx = base + idx;
        if slice[idx].val_hash == rec.val_hash {
            let word = global_idx / 64;
            let bit = 1u64 << (global_idx % 64);
            if (visited[word].load(AtomicOrdering::Relaxed) & bit) == 0
                && (visited[word].fetch_or(bit, AtomicOrdering::Relaxed) & bit) == 0
            {
                return ProbeMatch::Matched;
            }
            outcome = ProbeMatch::Contested;
        }
        idx += 1;
    }
    outcome
}

#[inline]
fn sort_records_in_place(records: &mut [InFlightRecord]) {
    records.sort_unstable_by_key(|r| (r.pk_hash, r.val_hash, r.loc.file_idx, r.loc.row_offset));
}

/// 11-bit MSB radix partition over the highest differing `pk_hash` bits, finishing
/// cache-local sub-buckets with `sort_unstable_by_key` to preserve exact full-key order.
fn sort_records_with_scratch(records: &mut [InFlightRecord], scratch: &mut Vec<InFlightRecord>) {
    const RADIX_BITS: usize = 11;
    const RADIX_BUCKETS: usize = 1 << RADIX_BITS;
    const RADIX_MASK: u128 = (RADIX_BUCKETS as u128) - 1;

    let n = records.len();
    if n < 256 {
        sort_records_in_place(records);
        return;
    }

    let first = records[0].pk_hash;
    let mut diff_bits = 0u128;
    for r in &records[1..] {
        diff_bits |= r.pk_hash ^ first;
    }
    if diff_bits == 0 {
        records.sort_unstable_by_key(|r| (r.val_hash, r.loc.file_idx, r.loc.row_offset));
        return;
    }

    let top_bit = 128 - diff_bits.leading_zeros() as usize;
    let shift = top_bit.saturating_sub(RADIX_BITS);

    let mut counts = [0usize; RADIX_BUCKETS];
    for r in records.iter() {
        let bucket = ((r.pk_hash >> shift) & RADIX_MASK) as usize;
        counts[bucket] += 1;
    }

    let mut starts = [0usize; RADIX_BUCKETS];
    let mut acc = 0usize;
    for b in 0..RADIX_BUCKETS {
        starts[b] = acc;
        acc += counts[b];
    }

    if scratch.len() < n {
        scratch.resize(n, records[0]);
    }
    let out = &mut scratch[..n];
    let mut cursors = starts;
    for r in records.iter() {
        let bucket = ((r.pk_hash >> shift) & RADIX_MASK) as usize;
        let dst = cursors[bucket];
        cursors[bucket] = dst + 1;
        out[dst] = *r;
    }

    for b in 0..RADIX_BUCKETS {
        let start = starts[b];
        let count = counts[b];
        if count > 1 {
            sort_records_in_place(&mut out[start..start + count]);
        }
    }
    records.copy_from_slice(out);
}

#[inline]
fn is_bit_set(bits: &[AtomicU64], idx: usize) -> bool {
    let word = idx / 64;
    let bit = idx % 64;
    (bits[word].load(AtomicOrdering::Relaxed) & (1u64 << bit)) != 0
}

fn try_file_len(path: &Path) -> Result<u64> {
    match std::fs::metadata(path) {
        Ok(meta) => Ok(meta.len()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(err) => Err(err.into()),
    }
}

fn release_snapshot_col_stats(meta: &mut TableSnapshotMeta) {
    for file in &mut meta.files {
        for rg in &mut file.row_groups {
            rg.columns = Vec::new();
        }
    }
}

fn count_active_rgs(meta: &TableSnapshotMeta, scan_opts: &ScanOptions) -> usize {
    meta.files
        .iter()
        .enumerate()
        .filter(|(idx, _)| {
            u32::try_from(*idx).is_ok_and(|fidx| !scan_opts.skip_file_indices.contains(&fidx))
        })
        .map(|(idx, f)| {
            let fidx = idx as u32;
            let skip_rgs = scan_opts.skip_row_groups.get(&fidx);
            if f.row_groups.is_empty() {
                f.num_row_groups
            } else {
                f.row_groups
                    .iter()
                    .enumerate()
                    .filter(|(rg_i, rg)| {
                        rg.num_rows > 0 && !skip_rgs.is_some_and(|s| s.contains(rg_i))
                    })
                    .count()
            }
        })
        .sum()
}

#[allow(clippy::too_many_arguments)]
fn should_use_one_col_phase2(
    est_row_bytes: usize,
    projected_cols: usize,
    phase_rows: usize,
    max_active_rgs: usize,
    max_rg_bytes: u64,
    left_fp_opts: Option<(TableScanFootprint, &ScanOptions)>,
    right_fp: TableScanFootprint,
    right_scan_opts: &ScanOptions,
    budget: &MemoryBudget,
) -> bool {
    let scan_limit = budget.scan_limit() as u64;
    let left_path_b = left_fp_opts.is_some_and(|(fp, opts)| should_use_one_col_path(fp, opts));
    est_row_bytes >= 4096
        || left_path_b
        || should_use_one_col_path(right_fp, right_scan_opts)
        || (projected_cols >= 16
            && (phase_rows as u64).saturating_mul(est_row_bytes as u64) > scan_limit / 4)
        || (phase_rows > 0
            && (max_active_rgs.min(phase_rows) as u64).saturating_mul(max_rg_bytes) > scan_limit)
}

fn hash_single_default_column(
    col: &AlignedColumn,
    scalar: &DefaultScalar,
    hasher: &mut ColumnarHasher,
) -> Result<u128> {
    let one_row = RecordBatch::try_new_with_options(
        Arc::new(Schema::empty()),
        Vec::new(),
        &RecordBatchOptions::new().with_row_count(Some(1)),
    )
    .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    let spec = ColumnHashSpec {
        canonical_name: &col.canonical_name,
        input: ColumnInput::Default(scalar),
    };
    Ok(hasher.hash_columns_with_defaults(&one_row, &[spec])?[0])
}

fn accumulate_col_detail_diff(
    detail: &mut ColDetailAcc,
    l_null: bool,
    l_num: Option<f64>,
    r_null: bool,
    r_num: Option<f64>,
) {
    if l_null && !r_null {
        detail.null_to_val += 1;
    } else if !l_null && r_null {
        detail.val_to_null += 1;
    } else if let (Some(lv), Some(rv)) = (l_num, r_num)
        && lv.is_finite()
        && rv.is_finite()
    {
        let delta = rv - lv;
        // Exact sum of `rv - lv`, without rounding `delta` or overflowing it to infinity.
        detail.sum_delta.add(rv);
        detail.sum_delta.add(-lv);
        detail.numeric_pairs += 1;
        let abs_d = delta.abs();
        detail.max_abs_delta = Some(detail.max_abs_delta.map_or(abs_d, |cur| cur.max(abs_d)));
    }
}

#[allow(clippy::too_many_arguments)]
async fn hydrate_samples_live_one_col(
    left: &dyn LakeSource,
    right: &dyn LakeSource,
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    tol: Option<(f64, f64)>,
    float_cols: &[bool],
    sel_added: &[(u128, RowLoc)],
    sel_removed: &[RemovedCandidate],
    sel_mod: &[(u128, Option<RowLoc>, RowLoc)],
    sample_left_locs: &[RowLoc],
    sample_right_locs: &[RowLoc],
) -> Result<Vec<DiffSample>> {
    if sel_added.is_empty() && sel_removed.is_empty() && sel_mod.is_empty() {
        return Ok(Vec::new());
    }
    let left_requests = build_hydration_requests(sample_left_locs);
    let right_requests = build_hydration_requests(sample_right_locs);

    let mut added_key_parts =
        vec![Vec::<String>::with_capacity(plan.key_columns.len()); sel_added.len()];
    let mut added_values = vec![BTreeMap::<String, String>::new(); sel_added.len()];
    let mut added_found = vec![false; sel_added.len()];

    let mut removed_key_parts =
        vec![Vec::<String>::with_capacity(plan.key_columns.len()); sel_removed.len()];
    let mut removed_values = vec![BTreeMap::<String, String>::new(); sel_removed.len()];
    let mut removed_found = vec![false; sel_removed.len()];

    let mut mod_key_parts =
        vec![Vec::<String>::with_capacity(plan.key_columns.len()); sel_mod.len()];
    let mut mod_values = vec![BTreeMap::<String, String>::new(); sel_mod.len()];
    let mut mod_changed = vec![BTreeMap::<String, (String, String)>::new(); sel_mod.len()];
    let mut mod_l_found = vec![false; sel_mod.len()];
    let mut mod_r_found = vec![false; sel_mod.len()];

    let mut sample_hasher = ColumnarHasher::new();

    for (key_idx, key_col) in plan.key_columns.iter().enumerate() {
        if !left_requests.is_empty()
            && (!sel_removed.is_empty() || (key_idx == 0 && !sel_mod.is_empty()))
        {
            match &key_col.left {
                ColumnAlignSource::Present { field_name, .. } => {
                    let l_batches = left
                        .hydrate_columns_cached(
                            &left_requests,
                            std::slice::from_ref(field_name),
                            &opts.budget,
                        )
                        .await?;
                    let l_idx = index_hydrated(&l_batches);
                    for (idx, &cand) in sel_removed.iter().enumerate() {
                        if let RemovedCandidate::Loc(loc) = cand
                            && let Some(&(b_idx, r_idx)) =
                                l_idx.get(&(loc.file_idx, loc.row_offset))
                        {
                            removed_found[idx] = true;
                            removed_key_parts[idx].push(format_align_source(
                                &key_col.left,
                                &l_batches[b_idx].batch,
                                r_idx,
                            ));
                        }
                    }
                    if key_idx == 0 {
                        for (idx, &(_, l_opt, _)) in sel_mod.iter().enumerate() {
                            if let Some(l_loc) = l_opt
                                && l_idx.contains_key(&(l_loc.file_idx, l_loc.row_offset))
                            {
                                mod_l_found[idx] = true;
                            }
                        }
                    }
                    drop(l_idx);
                    drop(l_batches);
                }
                ColumnAlignSource::Default(scalar) => {
                    let formatted = format_default_scalar(scalar);
                    for (idx, &cand) in sel_removed.iter().enumerate() {
                        if matches!(cand, RemovedCandidate::Loc(_)) {
                            removed_found[idx] = true;
                            removed_key_parts[idx].push(formatted.clone());
                        }
                    }
                    if key_idx == 0 {
                        for (idx, &(_, l_opt, _)) in sel_mod.iter().enumerate() {
                            if l_opt.is_some() {
                                mod_l_found[idx] = true;
                            }
                        }
                    }
                }
            }
        }

        if !right_requests.is_empty() && (!sel_added.is_empty() || !sel_mod.is_empty()) {
            match &key_col.right {
                ColumnAlignSource::Present { field_name, .. } => {
                    let r_batches = right
                        .hydrate_columns_cached(
                            &right_requests,
                            std::slice::from_ref(field_name),
                            &opts.budget,
                        )
                        .await?;
                    let r_idx = index_hydrated(&r_batches);
                    for (idx, &(_, loc)) in sel_added.iter().enumerate() {
                        if let Some(&(b_idx, row_i)) = r_idx.get(&(loc.file_idx, loc.row_offset)) {
                            added_found[idx] = true;
                            added_key_parts[idx].push(format_align_source(
                                &key_col.right,
                                &r_batches[b_idx].batch,
                                row_i,
                            ));
                        }
                    }
                    for (idx, &(_, _, r_loc)) in sel_mod.iter().enumerate() {
                        if let Some(&(b_idx, row_i)) =
                            r_idx.get(&(r_loc.file_idx, r_loc.row_offset))
                        {
                            mod_r_found[idx] = true;
                            mod_key_parts[idx].push(format_align_source(
                                &key_col.right,
                                &r_batches[b_idx].batch,
                                row_i,
                            ));
                        }
                    }
                    drop(r_idx);
                    drop(r_batches);
                }
                ColumnAlignSource::Default(scalar) => {
                    let formatted = format_default_scalar(scalar);
                    for idx in 0..sel_added.len() {
                        added_found[idx] = true;
                        added_key_parts[idx].push(formatted.clone());
                    }
                    for idx in 0..sel_mod.len() {
                        mod_r_found[idx] = true;
                        mod_key_parts[idx].push(formatted.clone());
                    }
                }
            }
        }
    }

    for (col_idx, val_col) in plan.value_columns.iter().enumerate() {
        let is_float_col = tol.is_some() && float_cols.get(col_idx).copied().unwrap_or(false);
        let mut mod_left_state: Vec<Option<(u128, Option<f64>, String)>> =
            vec![None; sel_mod.len()];

        if !left_requests.is_empty() && (!sel_removed.is_empty() || !sel_mod.is_empty()) {
            match &val_col.left {
                ColumnAlignSource::Present { field_name, .. } => {
                    let l_batches = left
                        .hydrate_columns_cached(
                            &left_requests,
                            std::slice::from_ref(field_name),
                            &opts.budget,
                        )
                        .await?;
                    let l_idx = index_hydrated(&l_batches);
                    let hashes_by_batch = if sel_mod.is_empty() {
                        Vec::new()
                    } else {
                        hash_single_column_across_batches(
                            &l_batches,
                            val_col,
                            true,
                            &mut sample_hasher,
                        )?
                    };
                    for (idx, &cand) in sel_removed.iter().enumerate() {
                        if let RemovedCandidate::Loc(loc) = cand
                            && let Some(&(b_idx, row_i)) =
                                l_idx.get(&(loc.file_idx, loc.row_offset))
                        {
                            removed_found[idx] = true;
                            removed_values[idx].insert(
                                val_col.canonical_name.clone(),
                                format_align_source(&val_col.left, &l_batches[b_idx].batch, row_i),
                            );
                        }
                    }
                    for (idx, &(_, l_opt, _)) in sel_mod.iter().enumerate() {
                        if let Some(l_loc) = l_opt
                            && let Some(&(b_idx, row_i)) =
                                l_idx.get(&(l_loc.file_idx, l_loc.row_offset))
                        {
                            mod_l_found[idx] = true;
                            let disp =
                                format_align_source(&val_col.left, &l_batches[b_idx].batch, row_i);
                            let lf = is_float_col
                                .then(|| {
                                    extract_float_cell_value(
                                        &val_col.left,
                                        &l_batches[b_idx].batch,
                                        row_i,
                                    )
                                })
                                .flatten();
                            mod_left_state[idx] = Some((hashes_by_batch[b_idx][row_i], lf, disp));
                        }
                    }
                    drop(l_idx);
                    drop(l_batches);
                }
                ColumnAlignSource::Default(scalar) => {
                    let disp = format_default_scalar(scalar);
                    for (idx, &cand) in sel_removed.iter().enumerate() {
                        if matches!(cand, RemovedCandidate::Loc(_)) {
                            removed_values[idx]
                                .insert(val_col.canonical_name.clone(), disp.clone());
                        }
                    }
                    if !sel_mod.is_empty() {
                        let h = hash_single_default_column(val_col, scalar, &mut sample_hasher)?;
                        let lf = is_float_col
                            .then(|| extract_default_float_value(scalar))
                            .flatten();
                        for (idx, &(_, l_opt, _)) in sel_mod.iter().enumerate() {
                            if l_opt.is_some() && mod_l_found[idx] {
                                mod_left_state[idx] = Some((h, lf, disp.clone()));
                            }
                        }
                    }
                }
            }
        }

        if !right_requests.is_empty() && (!sel_added.is_empty() || !sel_mod.is_empty()) {
            match &val_col.right {
                ColumnAlignSource::Present { field_name, .. } => {
                    let r_batches = right
                        .hydrate_columns_cached(
                            &right_requests,
                            std::slice::from_ref(field_name),
                            &opts.budget,
                        )
                        .await?;
                    let r_idx = index_hydrated(&r_batches);
                    let hashes_by_batch = if sel_mod.is_empty() {
                        Vec::new()
                    } else {
                        hash_single_column_across_batches(
                            &r_batches,
                            val_col,
                            false,
                            &mut sample_hasher,
                        )?
                    };
                    for (idx, &(_, loc)) in sel_added.iter().enumerate() {
                        if let Some(&(b_idx, row_i)) = r_idx.get(&(loc.file_idx, loc.row_offset)) {
                            added_found[idx] = true;
                            added_values[idx].insert(
                                val_col.canonical_name.clone(),
                                format_align_source(&val_col.right, &r_batches[b_idx].batch, row_i),
                            );
                        }
                    }
                    for (idx, &(_, _, r_loc)) in sel_mod.iter().enumerate() {
                        if let Some(&(b_idx, row_i)) =
                            r_idx.get(&(r_loc.file_idx, r_loc.row_offset))
                        {
                            mod_r_found[idx] = true;
                            let r_disp =
                                format_align_source(&val_col.right, &r_batches[b_idx].batch, row_i);
                            mod_values[idx].insert(val_col.canonical_name.clone(), r_disp.clone());
                            if let Some((l_hash, lf, l_disp)) = mod_left_state[idx].take()
                                && l_hash != hashes_by_batch[b_idx][row_i]
                            {
                                let within_tol = if let Some((abs_tol, rel_tol)) = tol
                                    && is_float_col
                                {
                                    let rf = extract_float_cell_value(
                                        &val_col.right,
                                        &r_batches[b_idx].batch,
                                        row_i,
                                    );
                                    float_values_within_tolerance(lf, rf, abs_tol, rel_tol)
                                } else {
                                    false
                                };
                                if !within_tol {
                                    mod_changed[idx]
                                        .insert(val_col.canonical_name.clone(), (l_disp, r_disp));
                                }
                            }
                        }
                    }
                    drop(r_idx);
                    drop(r_batches);
                }
                ColumnAlignSource::Default(scalar) => {
                    let disp = format_default_scalar(scalar);
                    for idx in 0..sel_added.len() {
                        if added_found[idx] {
                            added_values[idx].insert(val_col.canonical_name.clone(), disp.clone());
                        }
                    }
                    if !sel_mod.is_empty() {
                        let r_hash =
                            hash_single_default_column(val_col, scalar, &mut sample_hasher)?;
                        let rf = is_float_col
                            .then(|| extract_default_float_value(scalar))
                            .flatten();
                        for idx in 0..sel_mod.len() {
                            if mod_r_found[idx] {
                                mod_values[idx]
                                    .insert(val_col.canonical_name.clone(), disp.clone());
                                if let Some((l_hash, lf, l_disp)) = mod_left_state[idx].take()
                                    && l_hash != r_hash
                                {
                                    let within_tol = if let Some((abs_tol, rel_tol)) = tol
                                        && is_float_col
                                    {
                                        float_values_within_tolerance(lf, rf, abs_tol, rel_tol)
                                    } else {
                                        false
                                    };
                                    if !within_tol {
                                        mod_changed[idx].insert(
                                            val_col.canonical_name.clone(),
                                            (l_disp, disp.clone()),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut samples = Vec::with_capacity(sel_added.len() + sel_removed.len() + sel_mod.len());
    for (idx, _) in sel_added.iter().enumerate() {
        if added_found[idx] {
            samples.push(DiffSample {
                kind: SampleKind::Added,
                key: added_key_parts[idx].join(", "),
                pk_hash: None,
                values: std::mem::take(&mut added_values[idx]),
                changed_columns: BTreeMap::new(),
            });
        }
    }
    for (idx, &cand) in sel_removed.iter().enumerate() {
        if matches!(cand, RemovedCandidate::Loc(_)) && removed_found[idx] {
            samples.push(DiffSample {
                kind: SampleKind::Removed,
                key: removed_key_parts[idx].join(", "),
                pk_hash: None,
                values: std::mem::take(&mut removed_values[idx]),
                changed_columns: BTreeMap::new(),
            });
        }
    }
    for (idx, &(_, l_opt, _)) in sel_mod.iter().enumerate() {
        if l_opt.is_some() && mod_l_found[idx] && mod_r_found[idx] {
            samples.push(DiffSample {
                kind: SampleKind::Modified,
                key: mod_key_parts[idx].join(", "),
                pk_hash: None,
                values: std::mem::take(&mut mod_values[idx]),
                changed_columns: std::mem::take(&mut mod_changed[idx]),
            });
        }
    }
    Ok(samples)
}

async fn hydrate_samples_snap_one_col(
    right: &dyn LakeSource,
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    sel_added: &[(u128, RowLoc)],
    sel_removed: &[RemovedCandidate],
    sel_mod: &[(u128, Option<RowLoc>, RowLoc)],
    right_locs: &[RowLoc],
) -> Result<Vec<DiffSample>> {
    let right_requests = build_hydration_requests(right_locs);

    let mut added_key_parts =
        vec![Vec::<String>::with_capacity(plan.key_columns.len()); sel_added.len()];
    let mut added_values = vec![BTreeMap::<String, String>::new(); sel_added.len()];
    let mut added_found = vec![false; sel_added.len()];

    let mut mod_key_parts =
        vec![Vec::<String>::with_capacity(plan.key_columns.len()); sel_mod.len()];
    let mut mod_values = vec![BTreeMap::<String, String>::new(); sel_mod.len()];
    let mut mod_found = vec![false; sel_mod.len()];

    if !right_requests.is_empty() {
        for key_col in &plan.key_columns {
            match &key_col.right {
                ColumnAlignSource::Present { field_name, .. } => {
                    let r_batches = right
                        .hydrate_columns_cached(
                            &right_requests,
                            std::slice::from_ref(field_name),
                            &opts.budget,
                        )
                        .await?;
                    let r_idx = index_hydrated(&r_batches);
                    for (idx, &(_, loc)) in sel_added.iter().enumerate() {
                        if let Some(&(b_idx, row_i)) = r_idx.get(&(loc.file_idx, loc.row_offset)) {
                            added_found[idx] = true;
                            added_key_parts[idx].push(format_align_source(
                                &key_col.right,
                                &r_batches[b_idx].batch,
                                row_i,
                            ));
                        }
                    }
                    for (idx, &(_, _, r_loc)) in sel_mod.iter().enumerate() {
                        if let Some(&(b_idx, row_i)) =
                            r_idx.get(&(r_loc.file_idx, r_loc.row_offset))
                        {
                            mod_found[idx] = true;
                            mod_key_parts[idx].push(format_align_source(
                                &key_col.right,
                                &r_batches[b_idx].batch,
                                row_i,
                            ));
                        }
                    }
                    drop(r_idx);
                    drop(r_batches);
                }
                ColumnAlignSource::Default(scalar) => {
                    let disp = format_default_scalar(scalar);
                    for idx in 0..sel_added.len() {
                        added_found[idx] = true;
                        added_key_parts[idx].push(disp.clone());
                    }
                    for idx in 0..sel_mod.len() {
                        mod_found[idx] = true;
                        mod_key_parts[idx].push(disp.clone());
                    }
                }
            }
        }

        for val_col in &plan.value_columns {
            match &val_col.right {
                ColumnAlignSource::Present { field_name, .. } => {
                    let r_batches = right
                        .hydrate_columns_cached(
                            &right_requests,
                            std::slice::from_ref(field_name),
                            &opts.budget,
                        )
                        .await?;
                    let r_idx = index_hydrated(&r_batches);
                    for (idx, &(_, loc)) in sel_added.iter().enumerate() {
                        if let Some(&(b_idx, row_i)) = r_idx.get(&(loc.file_idx, loc.row_offset)) {
                            added_found[idx] = true;
                            added_values[idx].insert(
                                val_col.canonical_name.clone(),
                                format_align_source(&val_col.right, &r_batches[b_idx].batch, row_i),
                            );
                        }
                    }
                    for (idx, &(_, _, r_loc)) in sel_mod.iter().enumerate() {
                        if let Some(&(b_idx, row_i)) =
                            r_idx.get(&(r_loc.file_idx, r_loc.row_offset))
                        {
                            mod_found[idx] = true;
                            mod_values[idx].insert(
                                val_col.canonical_name.clone(),
                                format_align_source(&val_col.right, &r_batches[b_idx].batch, row_i),
                            );
                        }
                    }
                    drop(r_idx);
                    drop(r_batches);
                }
                ColumnAlignSource::Default(scalar) => {
                    let disp = format_default_scalar(scalar);
                    for idx in 0..sel_added.len() {
                        if added_found[idx] {
                            added_values[idx].insert(val_col.canonical_name.clone(), disp.clone());
                        }
                    }
                    for idx in 0..sel_mod.len() {
                        if mod_found[idx] {
                            mod_values[idx].insert(val_col.canonical_name.clone(), disp.clone());
                        }
                    }
                }
            }
        }
    }

    let mut samples = Vec::with_capacity(sel_added.len() + sel_removed.len() + sel_mod.len());
    for idx in 0..sel_added.len() {
        if added_found[idx] {
            samples.push(DiffSample {
                kind: SampleKind::Added,
                key: added_key_parts[idx].join(", "),
                pk_hash: None,
                values: std::mem::take(&mut added_values[idx]),
                changed_columns: BTreeMap::new(),
            });
        }
    }
    for &cand in sel_removed {
        if let RemovedCandidate::HashOnly(pk_hash) = cand {
            samples.push(DiffSample {
                kind: SampleKind::Removed,
                key: format!(
                    "hash:0x{pk_hash:032x} (snapshot hashes only; baseline file unavailable)"
                ),
                pk_hash: Some(format!("0x{pk_hash:032x}")),
                values: BTreeMap::new(),
                changed_columns: BTreeMap::new(),
            });
        }
    }
    for idx in 0..sel_mod.len() {
        if mod_found[idx] {
            samples.push(DiffSample {
                kind: SampleKind::Modified,
                key: mod_key_parts[idx].join(", "),
                pk_hash: None,
                values: std::mem::take(&mut mod_values[idx]),
                changed_columns: BTreeMap::new(),
            });
        }
    }
    Ok(samples)
}

#[derive(Debug, Default)]
struct ContentPrunePlan {
    left_skip_files: HashSet<u32>,
    right_skip_files: HashSet<u32>,
    left_skip_rgs: BTreeMap<u32, HashSet<usize>>,
    right_skip_rgs: BTreeMap<u32, HashSet<usize>>,
    pruned_files: usize,
    pruned_row_groups: usize,
    pruned_rows: u64,
}

#[derive(Clone, Copy, Debug)]
struct PruneUnitPair {
    l_file_idx: u32,
    l_rg_idx: usize,
    r_file_idx: u32,
    r_rg_idx: usize,
    num_rows: u64,
    whole_file_group: Option<usize>,
    active: bool,
}

#[derive(Clone, Debug)]
enum RgBoundState {
    Empty,
    Bounded(ExactKeyInterval),
    Unbounded,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PkUnitRecord {
    pk_hash: u128,
    unit_id: u32,
}

impl SpillRecord<24> for PkUnitRecord {
    #[inline]
    fn bucket(&self) -> usize {
        (self.pk_hash >> 120) as usize
    }

    #[inline]
    fn sort_key(&self) -> u128 {
        self.pk_hash
    }

    #[inline]
    fn to_le_bytes(&self) -> [u8; 24] {
        let pk = self.pk_hash.to_le_bytes();
        let uid = self.unit_id.to_le_bytes();
        [
            pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], pk[6], pk[7], pk[8], pk[9], pk[10], pk[11],
            pk[12], pk[13], pk[14], pk[15], uid[0], uid[1], uid[2], uid[3], 0, 0, 0, 0,
        ]
    }

    #[inline]
    fn from_le_bytes(b: &[u8; 24]) -> Self {
        let pk_hash = u128::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15],
        ]);
        let unit_id = u32::from_le_bytes([b[16], b[17], b[18], b[19]]);
        Self { pk_hash, unit_id }
    }
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct L2PkUnitRecord(PkUnitRecord);

impl SpillRecord<24> for L2PkUnitRecord {
    #[inline]
    fn bucket(&self) -> usize {
        ((self.0.pk_hash >> 112) & 0xFF) as usize
    }

    #[inline]
    fn sort_key(&self) -> u128 {
        self.0.pk_hash
    }

    #[inline]
    fn to_le_bytes(&self) -> [u8; 24] {
        self.0.to_le_bytes()
    }

    #[inline]
    fn from_le_bytes(b: &[u8; 24]) -> Self {
        Self(PkUnitRecord::from_le_bytes(b))
    }
}

fn normalized_hive_parts<'a>(
    parts: &'a [(String, Option<String>)],
    ignored: &HashSet<&str>,
) -> Vec<(&'a str, Option<&'a str>)> {
    let mut out: Vec<(&str, Option<&str>)> = parts
        .iter()
        .filter(|(k, _)| !ignored.contains(k.as_str()))
        .map(|(k, v)| (k.as_str(), v.as_deref()))
        .collect();
    out.sort_unstable();
    out
}

fn ducklake_dvs_compatible_for_pair(
    l_file_idx: u32,
    r_file_idx: u32,
    left_dl_by_file: &HashMap<u32, &DuckLakeDataFileDiffMeta>,
    right_dl_by_file: &HashMap<u32, &DuckLakeDataFileDiffMeta>,
    wants_row_id: bool,
) -> bool {
    match (
        left_dl_by_file.get(&l_file_idx),
        right_dl_by_file.get(&r_file_idx),
    ) {
        (Some(lf), Some(rf)) => {
            if lf.delete_fingerprint != rf.delete_fingerprint || lf.partial_max != rf.partial_max {
                return false;
            }
            if (lf.has_deletes || rf.has_deletes) && lf.delete_fingerprint != rf.delete_fingerprint
            {
                return false;
            }
            if wants_row_id
                && (lf.row_id_start != rf.row_id_start || lf.mapping_id != rf.mapping_id)
            {
                return false;
            }
            true
        }
        (Some(f), None) | (None, Some(f)) => !f.has_deletes && f.delete_fingerprint == 0,
        (None, None) => true,
    }
}

fn gate1_remote_etag_match(l: &FileContentIdentity, r: &FileContentIdentity) -> bool {
    if l.store_kind != r.store_kind {
        return false;
    }
    if !matches!(
        l.store_kind,
        Some(StoreKind::S3 | StoreKind::R2 | StoreKind::Gcs)
    ) {
        return false;
    }
    if l.file_size_bytes.is_none() || l.file_size_bytes != r.file_size_bytes {
        return false;
    }
    if !l.is_strong_md5_etag || !r.is_strong_md5_etag {
        return false;
    }
    let l_etag = l.e_tag.as_deref().and_then(normalize_strong_32hex_md5_etag);
    let r_etag = r.e_tag.as_deref().and_then(normalize_strong_32hex_md5_etag);
    if l_etag.is_none() || l_etag != r_etag {
        return false;
    }
    if l.path == r.path && l.version != r.version {
        return false;
    }
    true
}

fn gate2_local_inode_match(l: &FileContentIdentity, r: &FileContentIdentity) -> bool {
    l.local_dev_ino.is_some()
        && l.local_dev_ino == r.local_dev_ino
        && l.mtime_ns.is_some()
        && l.mtime_ns == r.mtime_ns
        && l.file_size_bytes.is_some()
        && l.file_size_bytes == r.file_size_bytes
}

type RgSizeSig = (u64, Vec<(usize, u64)>);

fn rg_aligned_col_compressed_sizes(
    rg: &RowGroupMeta,
    aligned_root_cols: &[String],
) -> Vec<(usize, u64)> {
    let mut out = Vec::with_capacity(aligned_root_cols.len());
    for (col_idx, root_col) in aligned_root_cols.iter().enumerate() {
        for col in &rg.columns {
            if col.name == *root_col
                || col
                    .name
                    .strip_prefix(root_col.as_str())
                    .is_some_and(|rest| rest.starts_with('.'))
            {
                out.push((col_idx, col.compressed_bytes));
            }
        }
    }
    out
}

fn rg_descriptors_match(l: &RowGroupChunkDescriptor, r: &RowGroupChunkDescriptor) -> bool {
    if l.num_rows != r.num_rows || l.leaves.len() != r.leaves.len() {
        return false;
    }
    l.leaves.iter().zip(r.leaves.iter()).all(|(ll, rl)| {
        ll.physical_type == rl.physical_type
            && ll.logical_type == rl.logical_type
            && ll.compression == rl.compression
            && ll.encodings_bits == rl.encodings_bits
            && ll.compressed_size == rl.compressed_size
    })
}

fn intervals_disjoint(a: &ExactKeyInterval, b: &ExactKeyInterval) -> bool {
    match (a, b) {
        (ExactKeyInterval::Int(a_min, a_max), ExactKeyInterval::Int(b_min, b_max)) => {
            a_min <= a_max && b_min <= b_max && (a_max < b_min || b_max < a_min)
        }
        (ExactKeyInterval::UInt(a_min, a_max), ExactKeyInterval::UInt(b_min, b_max)) => {
            a_min <= a_max && b_min <= b_max && (a_max < b_min || b_max < a_min)
        }
        (
            ExactKeyInterval::Decimal {
                min: a_min,
                max: a_max,
                scale: sa,
            },
            ExactKeyInterval::Decimal {
                min: b_min,
                max: b_max,
                scale: sb,
            },
        ) => sa == sb && a_min <= a_max && b_min <= b_max && (a_max < b_min || b_max < a_min),
        (
            ExactKeyInterval::Timestamp {
                min: a_min,
                max: a_max,
                unit: ua,
            },
            ExactKeyInterval::Timestamp {
                min: b_min,
                max: b_max,
                unit: ub,
            },
        ) => ua == ub && a_min <= a_max && b_min <= b_max && (a_max < b_min || b_max < a_min),
        (ExactKeyInterval::DateDays(a_min, a_max), ExactKeyInterval::DateDays(b_min, b_max)) => {
            a_min <= a_max && b_min <= b_max && (a_max < b_min || b_max < a_min)
        }
        (ExactKeyInterval::Bytes(a_min, a_max), ExactKeyInterval::Bytes(b_min, b_max)) => {
            a_min <= a_max && b_min <= b_max && (a_max < b_min || b_max < a_min)
        }
        _ => false,
    }
}

fn build_rg_bound_states(
    meta: &TableSnapshotMeta,
    bounds: &[Vec<RowGroupKeyBounds>],
) -> Vec<Vec<RgBoundState>> {
    meta.files
        .iter()
        .enumerate()
        .map(|(f_idx, f_meta)| {
            let f_bounds = bounds.get(f_idx);
            let num_rgs = if f_meta.row_groups.is_empty() {
                f_meta.num_row_groups
            } else {
                f_meta.row_groups.len()
            };
            (0..num_rgs)
                .map(|rg_idx| {
                    let rg_rows = f_meta.row_groups.get(rg_idx).map_or(0, |rg| rg.num_rows);
                    if rg_rows == 0 {
                        return RgBoundState::Empty;
                    }
                    let Some(b) = f_bounds.and_then(|fb| fb.get(rg_idx)) else {
                        return RgBoundState::Unbounded;
                    };
                    if b.status == StatsStatus::Exact
                        && b.null_count == Some(0)
                        && let Some(ref iv) = b.interval
                    {
                        RgBoundState::Bounded(iv.clone())
                    } else {
                        RgBoundState::Unbounded
                    }
                })
                .collect()
        })
        .collect()
}

fn mark_dup_pk_runs(sorted: &[PkUnitRecord], dup_flags: &mut [bool]) {
    let mut i = 0usize;
    while i < sorted.len() {
        let pk = sorted[i].pk_hash;
        let end = i + sorted[i..].partition_point(|r| r.pk_hash == pk);
        if end - i >= 2 {
            for rec in &sorted[i..end] {
                if let Some(flag) = dup_flags.get_mut(rec.unit_id as usize) {
                    *flag = true;
                }
            }
        }
        i = end;
    }
}

fn check_spilled_pk_dups(
    reader: &RecordSpillReader<24>,
    opts: &DiffOptions,
    dup_flags: &mut [bool],
) -> Result<()> {
    let l2_threshold = (opts.budget.state_limit() / 2)
        .min(opts.l2_threshold_bytes)
        .max(24);
    let in_mem_l2_cap = (opts.budget.state_limit() / 2).max(48);
    let mut buf: Vec<PkUnitRecord> = Vec::new();

    for b in 0..NUM_BUCKETS {
        let bytes = usize::try_from(try_file_len(&reader.bucket_path(b))?).unwrap_or(usize::MAX);
        if bytes == 0 {
            continue;
        }
        if bytes > l2_threshold && bytes > in_mem_l2_cap {
            let l2_writer = RecordSpillWriter::<24>::new_temp(Some(Arc::clone(&opts.budget)))?;
            {
                let mut batcher = l2_writer.local_batcher();
                reader.for_each_bucket_record::<PkUnitRecord, _>(b, |rec| {
                    batcher.push(L2PkUnitRecord(rec))
                })?;
                batcher.flush()?;
            }
            let l2_reader = l2_writer.finish()?;
            for b2 in 0..NUM_BUCKETS {
                buf.clear();
                l2_reader.read_bucket_into::<PkUnitRecord>(b2, &mut buf)?;
                if buf.is_empty() {
                    continue;
                }
                buf.sort_unstable_by_key(|r| (r.pk_hash, r.unit_id));
                mark_dup_pk_runs(&buf, dup_flags);
            }
        } else {
            buf.clear();
            reader.read_bucket_into::<PkUnitRecord>(b, &mut buf)?;
            buf.sort_unstable_by_key(|r| (r.pk_hash, r.unit_id));
            mark_dup_pk_runs(&buf, dup_flags);
        }
    }
    Ok(())
}

async fn verify_gate3_pk_uniqueness(
    left: &dyn LakeSource,
    left_meta: &TableSnapshotMeta,
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    candidates: &[PruneUnitPair],
    all_pairwise_disjoint: bool,
) -> Result<Vec<usize>> {
    let mut active_by_file: BTreeMap<u32, Vec<(u32, u32, usize)>> = BTreeMap::new();
    let mut active_rgs_by_file: HashMap<u32, HashSet<usize>> = HashMap::new();

    for c in candidates {
        if !c.active || c.num_rows == 0 {
            continue;
        }
        active_rgs_by_file
            .entry(c.l_file_idx)
            .or_default()
            .insert(c.l_rg_idx);
    }
    if active_rgs_by_file.is_empty() {
        return Ok(Vec::new());
    }

    // Map (file_idx, row_offset) -> candidate unit_id using physical RG row ranges.
    let mut unit_lookup_by_file: HashMap<(u32, usize), usize> = HashMap::new();
    for (c_idx, c) in candidates.iter().enumerate() {
        if c.active && c.num_rows > 0 {
            unit_lookup_by_file.insert((c.l_file_idx, c.l_rg_idx), c_idx);
        }
    }

    for (&f_idx, keep_rgs) in &active_rgs_by_file {
        let Some(f_meta) = left_meta.files.get(f_idx as usize) else {
            continue;
        };
        let mut row_start = 0u64;
        let ranges = active_by_file.entry(f_idx).or_default();
        for (rg_idx, rg) in f_meta.row_groups.iter().enumerate() {
            let row_end = row_start.saturating_add(rg.num_rows);
            if keep_rgs.contains(&rg_idx)
                && rg.num_rows > 0
                && let Some(&c_idx) = unit_lookup_by_file.get(&(f_idx, rg_idx))
            {
                let start_u32 = u32::try_from(row_start).map_err(|_| {
                    LakeDiffError::InvalidContract("row offset exceeds u32::MAX".to_owned())
                })?;
                let end_u32 = u32::try_from(row_end).map_err(|_| {
                    LakeDiffError::InvalidContract("row offset exceeds u32::MAX".to_owned())
                })?;
                ranges.push((start_u32, end_u32, c_idx));
            }
            row_start = row_end;
        }
    }

    let mut pk_scan_opts = ScanOptions::with_budget(Arc::clone(&opts.budget));
    let mut key_proj = Vec::new();
    let mut seen_keys = HashSet::new();
    for k in &plan.key_columns {
        if let ColumnAlignSource::Present { field_name, .. } = &k.left
            && seen_keys.insert(field_name.clone())
        {
            key_proj.push(field_name.clone());
        }
    }
    pk_scan_opts.projected_columns = Some(key_proj);
    pk_scan_opts.force_path = opts.test_force_path;
    pk_scan_opts.max_window_rows = opts.test_max_window_rows;

    for (f_idx_usize, f_meta) in left_meta.files.iter().enumerate() {
        let f_idx = u32::try_from(f_idx_usize)
            .map_err(|_| LakeDiffError::InvalidContract("file_idx exceeds u32::MAX".to_owned()))?;
        if let Some(keep_rgs) = active_rgs_by_file.get(&f_idx) {
            let num_rgs = if f_meta.row_groups.is_empty() {
                f_meta.num_row_groups
            } else {
                f_meta.row_groups.len()
            };
            let mut skip_rgs = HashSet::new();
            for rg_idx in 0..num_rgs {
                if !keep_rgs.contains(&rg_idx) {
                    skip_rgs.insert(rg_idx);
                }
            }
            if !skip_rgs.is_empty() {
                pk_scan_opts.skip_row_groups.insert(f_idx, skip_rgs);
            }
        } else {
            pk_scan_opts.skip_file_indices.insert(f_idx);
        }
    }

    if all_pairwise_disjoint {
        pk_scan_opts.max_concurrent_readers = Some(1);
    }

    let left_full_plan = CompiledHashPlan::from_alignment(plan, true);
    let pk_hash_plan = Arc::new(CompiledHashPlan {
        key_columns: left_full_plan.key_columns,
        value_columns: Vec::new(),
    });

    let mut rx = left.open_hashed_scan(pk_scan_opts, pk_hash_plan)?;
    let mut dup_flags = vec![false; candidates.len()];
    let min_headroom = SPILL_MIN_RESERVE.saturating_add(opts.budget.path_b_reserve_bytes());

    let mut unit_buffers: HashMap<usize, Vec<u128>> = HashMap::new();
    let mut unit_guards: HashMap<usize, StateBudgetGuard> = HashMap::new();
    let mut spill_writer: Option<RecordSpillWriter<24>> = if all_pairwise_disjoint {
        None
    } else {
        Some(RecordSpillWriter::<24>::new_temp(Some(Arc::clone(
            &opts.budget,
        )))?)
    };

    let resolve_unit_id = |file_idx: u32, row_offset: u32| -> Option<usize> {
        let ranges = active_by_file.get(&file_idx)?;
        let pos = ranges.partition_point(|&(start, _, _)| start <= row_offset);
        let idx = pos.checked_sub(1)?;
        let (start, end, unit_id) = ranges[idx];
        (row_offset >= start && row_offset < end).then_some(unit_id)
    };

    while let Some(chunk_res) = rx.recv().await {
        let chunk = chunk_res?;
        if chunk.records.is_empty() {
            continue;
        }
        if let Some(writer) = spill_writer.as_ref() {
            let mut batcher = writer.local_batcher();
            for rec in chunk.records {
                if let Some(unit_id) = resolve_unit_id(rec.loc.file_idx, rec.loc.row_offset) {
                    batcher.push(PkUnitRecord {
                        pk_hash: rec.pk_hash,
                        unit_id: unit_id as u32,
                    })?;
                }
            }
            batcher.flush()?;
            continue;
        }

        let mut rec_iter = chunk.records.into_iter();
        while let Some(rec) = rec_iter.next() {
            let Some(unit_id) = resolve_unit_id(rec.loc.file_idx, rec.loc.row_offset) else {
                continue;
            };
            if dup_flags[unit_id] {
                continue;
            }
            let expected_rows = usize::try_from(candidates[unit_id].num_rows).unwrap_or(usize::MAX);
            if let Some(buf) = unit_buffers.get_mut(&unit_id) {
                buf.push(rec.pk_hash);
                if buf.len() >= expected_rows {
                    let mut finished_buf = unit_buffers.remove(&unit_id).unwrap_or_default();
                    finished_buf.sort_unstable();
                    if finished_buf.windows(2).any(|w| w[0] == w[1]) {
                        dup_flags[unit_id] = true;
                    }
                    drop(finished_buf);
                    if let Some(mut g) = unit_guards.remove(&unit_id) {
                        g.release_all();
                    }
                }
                continue;
            }

            let req_bytes = expected_rows.saturating_mul(std::mem::size_of::<u128>());
            let avail = opts
                .budget
                .state_limit()
                .saturating_sub(opts.budget.state_used());
            let mut guard = StateBudgetGuard::new(Arc::clone(&opts.budget));
            let mut buf = Vec::new();
            if avail >= req_bytes.saturating_add(min_headroom)
                && guard.try_reserve(req_bytes)
                && buf.try_reserve_exact(expected_rows).is_ok()
            {
                buf.push(rec.pk_hash);
                if buf.len() >= expected_rows {
                    buf.sort_unstable();
                    if buf.windows(2).any(|w| w[0] == w[1]) {
                        dup_flags[unit_id] = true;
                    }
                    drop(buf);
                    guard.release_all();
                } else {
                    unit_guards.insert(unit_id, guard);
                    unit_buffers.insert(unit_id, buf);
                }
            } else {
                guard.release_all();
                let writer = RecordSpillWriter::<24>::new_temp(Some(Arc::clone(&opts.budget)))?;
                {
                    let mut batcher = writer.local_batcher();
                    for (old_uid, mut old_buf) in unit_buffers.drain() {
                        for pk in old_buf.drain(..) {
                            batcher.push(PkUnitRecord {
                                pk_hash: pk,
                                unit_id: old_uid as u32,
                            })?;
                        }
                        if let Some(mut g) = unit_guards.remove(&old_uid) {
                            g.release_all();
                        }
                    }
                    batcher.push(PkUnitRecord {
                        pk_hash: rec.pk_hash,
                        unit_id: unit_id as u32,
                    })?;
                    for rem in rec_iter {
                        if let Some(rem_uid) = resolve_unit_id(rem.loc.file_idx, rem.loc.row_offset)
                        {
                            batcher.push(PkUnitRecord {
                                pk_hash: rem.pk_hash,
                                unit_id: rem_uid as u32,
                            })?;
                        }
                    }
                    batcher.flush()?;
                }
                unit_guards.clear();
                spill_writer = Some(writer);
                break;
            }
        }
    }
    drop(rx);

    if let Some(writer) = spill_writer {
        let reader = writer.finish()?;
        check_spilled_pk_dups(&reader, opts, &mut dup_flags)?;
    } else {
        for (unit_id, mut buf) in unit_buffers {
            if !dup_flags[unit_id] {
                buf.sort_unstable();
                if buf.windows(2).any(|w| w[0] == w[1]) {
                    dup_flags[unit_id] = true;
                }
            }
            drop(buf);
            if let Some(mut g) = unit_guards.remove(&unit_id) {
                g.release_all();
            }
        }
    }

    Ok(dup_flags
        .into_iter()
        .enumerate()
        .filter_map(|(idx, dup)| dup.then_some(idx))
        .collect())
}

#[allow(clippy::too_many_arguments)]
async fn plan_content_verified_pruning(
    left: &dyn LakeSource,
    right: &dyn LakeSource,
    left_meta: &TableSnapshotMeta,
    right_meta: &TableSnapshotMeta,
    left_dl: Option<&DuckLakeDiffMetadata>,
    right_dl: Option<&DuckLakeDiffMetadata>,
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    already_left_skip: &HashSet<u32>,
    already_right_skip: &HashSet<u32>,
) -> Result<ContentPrunePlan> {
    if opts.against_snap.is_some()
        || opts.disable_content_pruning
        || left_meta.files.is_empty()
        || right_meta.files.is_empty()
    {
        return Ok(ContentPrunePlan::default());
    }

    // Gate 0: zero unignored added/removed, SchemaCompat::Exact, zero DuckLake inlined tables.
    if !plan.diff.added.is_empty() || !plan.diff.removed.is_empty() {
        return Ok(ContentPrunePlan::default());
    }
    if left_dl.is_some_and(|dl| !dl.inlined_tables.is_empty())
        || right_dl.is_some_and(|dl| !dl.inlined_tables.is_empty())
    {
        return Ok(ContentPrunePlan::default());
    }

    let mut all_same_phys_names = true;
    let mut left_aligned_root_cols = Vec::new();
    let mut right_aligned_root_cols = Vec::new();
    let mut seen_left_root = HashSet::new();
    let mut seen_right_root = HashSet::new();

    for col in plan.key_columns.iter().chain(plan.value_columns.iter()) {
        match (&col.left, &col.right) {
            (
                ColumnAlignSource::Present {
                    field_name: l_name, ..
                },
                ColumnAlignSource::Present {
                    field_name: r_name, ..
                },
            ) => {
                if col.compat != Some(SchemaCompat::Exact) {
                    return Ok(ContentPrunePlan::default());
                }
                if l_name != r_name {
                    all_same_phys_names = false;
                }
                if seen_left_root.insert(l_name.clone()) {
                    left_aligned_root_cols.push(l_name.clone());
                }
                if seen_right_root.insert(r_name.clone()) {
                    right_aligned_root_cols.push(r_name.clone());
                }
            }
            (ColumnAlignSource::Default(dl), ColumnAlignSource::Default(dr)) => {
                if dl != dr {
                    return Ok(ContentPrunePlan::default());
                }
            }
            _ => return Ok(ContentPrunePlan::default()),
        }
    }

    let Some(first_key) = plan.key_columns.first() else {
        return Ok(ContentPrunePlan::default());
    };
    let (
        ColumnAlignSource::Present {
            field_name: left_key_phys,
            ..
        },
        ColumnAlignSource::Present {
            field_name: right_key_phys,
            ..
        },
    ) = (&first_key.left, &first_key.right)
    else {
        return Ok(ContentPrunePlan::default());
    };

    let (left_idents_res, right_idents_res) = tokio::join!(
        left.file_identity_metadata(),
        right.file_identity_metadata()
    );
    let left_idents = left_idents_res?;
    let right_idents = right_idents_res?;
    if left_idents.is_empty() || right_idents.is_empty() {
        return Ok(ContentPrunePlan::default());
    }

    let left_ident_map: HashMap<u32, &FileContentIdentity> =
        left_idents.iter().map(|id| (id.file_idx, id)).collect();
    let right_ident_map: HashMap<u32, &FileContentIdentity> =
        right_idents.iter().map(|id| (id.file_idx, id)).collect();

    let ignored: HashSet<&str> = opts.ignore_columns.iter().map(String::as_str).collect();
    let wants_row_id = plan
        .key_columns
        .iter()
        .any(|k| k.canonical_name == DUCKLAKE_ROW_ID_COL);
    let is_ducklake_row_id = wants_row_id
        && left_dl.is_some_and(|m| m.supports_row_id_key)
        && right_dl.is_some_and(|m| m.supports_row_id_key);

    let left_dl_by_file: HashMap<u32, &DuckLakeDataFileDiffMeta> = left_dl
        .map(|dl| dl.files.iter().map(|f| (f.file_idx, f)).collect())
        .unwrap_or_default();
    let right_dl_by_file: HashMap<u32, &DuckLakeDataFileDiffMeta> = right_dl
        .map(|dl| dl.files.iter().map(|f| (f.file_idx, f)).collect())
        .unwrap_or_default();

    let file_pair_gate0_ok = |l_fidx: u32, r_fidx: u32| -> bool {
        let Some(lid) = left_ident_map.get(&l_fidx) else {
            return false;
        };
        let Some(rid) = right_ident_map.get(&r_fidx) else {
            return false;
        };
        if normalized_hive_parts(&lid.hive_partitions, &ignored)
            != normalized_hive_parts(&rid.hive_partitions, &ignored)
        {
            return false;
        }
        ducklake_dvs_compatible_for_pair(
            l_fidx,
            r_fidx,
            &left_dl_by_file,
            &right_dl_by_file,
            wants_row_id,
        )
    };

    let mut matched_left_files: HashSet<u32> = HashSet::new();
    let mut matched_right_files: HashSet<u32> = HashSet::new();
    let mut matched_right_rgs: HashSet<(u32, usize)> = HashSet::new();
    let mut whole_file_pairs: Vec<(u32, u32, u64, usize)> = Vec::new();
    let mut candidates: Vec<PruneUnitPair> = Vec::new();

    // Gate 1 (strong 32-hex ETag on S3/R2/GCS) + Gate 2 local (dev, ino, mtime_ns, size)
    if all_same_phys_names {
        for l_id in &left_idents {
            if already_left_skip.contains(&l_id.file_idx) {
                continue;
            }
            let Some(l_fmeta) = left_meta.files.get(l_id.file_idx as usize) else {
                continue;
            };
            let found_r = right_idents.iter().find(|r_id| {
                if already_right_skip.contains(&r_id.file_idx)
                    || matched_right_files.contains(&r_id.file_idx)
                {
                    return false;
                }
                let Some(r_fmeta) = right_meta.files.get(r_id.file_idx as usize) else {
                    return false;
                };
                if l_fmeta.num_rows != r_fmeta.num_rows
                    || l_fmeta.row_groups.len() != r_fmeta.row_groups.len()
                {
                    return false;
                }
                if !file_pair_gate0_ok(l_id.file_idx, r_id.file_idx) {
                    return false;
                }
                gate1_remote_etag_match(l_id, r_id) || gate2_local_inode_match(l_id, r_id)
            });

            if let Some(r_id) = found_r {
                let wf_group = whole_file_pairs.len();
                let mut non_empty_rgs = 0usize;
                for (rg_idx, rg) in l_fmeta.row_groups.iter().enumerate() {
                    matched_right_rgs.insert((r_id.file_idx, rg_idx));
                    if rg.num_rows > 0 {
                        non_empty_rgs += 1;
                        candidates.push(PruneUnitPair {
                            l_file_idx: l_id.file_idx,
                            l_rg_idx: rg_idx,
                            r_file_idx: r_id.file_idx,
                            r_rg_idx: rg_idx,
                            num_rows: rg.num_rows,
                            whole_file_group: Some(wf_group),
                            active: true,
                        });
                    }
                }
                matched_left_files.insert(l_id.file_idx);
                matched_right_files.insert(r_id.file_idx);
                whole_file_pairs.push((
                    l_id.file_idx,
                    r_id.file_idx,
                    l_fmeta.num_rows,
                    non_empty_rgs,
                ));
            }
        }
    }

    // Gate 2 fallback: RG-level raw compressed column-chunk XXH3_128 for remaining files.
    // Pre-filter on (num_rows, aligned_col_compressed_sizes) before hashing column chunks.
    let mut left_rgs_by_file: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut right_rgs_by_file: BTreeMap<u32, Vec<usize>> = BTreeMap::new();

    let mut right_by_sig: HashMap<RgSizeSig, Vec<(u32, usize)>> = HashMap::new();
    for r_id in &right_idents {
        if already_right_skip.contains(&r_id.file_idx)
            || matched_right_files.contains(&r_id.file_idx)
        {
            continue;
        }
        let Some(r_fmeta) = right_meta.files.get(r_id.file_idx as usize) else {
            continue;
        };
        for (r_rg_idx, r_rg) in r_fmeta.row_groups.iter().enumerate() {
            if r_rg.num_rows == 0 || matched_right_rgs.contains(&(r_id.file_idx, r_rg_idx)) {
                continue;
            }
            let sig = (
                r_rg.num_rows,
                rg_aligned_col_compressed_sizes(r_rg, &right_aligned_root_cols),
            );
            right_by_sig
                .entry(sig)
                .or_default()
                .push((r_id.file_idx, r_rg_idx));
        }
    }

    if !right_by_sig.is_empty() {
        let mut matched_left_by_sig: HashMap<RgSizeSig, Vec<u32>> = HashMap::new();
        for l_id in &left_idents {
            if already_left_skip.contains(&l_id.file_idx)
                || matched_left_files.contains(&l_id.file_idx)
            {
                continue;
            }
            let Some(l_fmeta) = left_meta.files.get(l_id.file_idx as usize) else {
                continue;
            };
            for (l_rg_idx, l_rg) in l_fmeta.row_groups.iter().enumerate() {
                if l_rg.num_rows == 0 {
                    continue;
                }
                let sig = (
                    l_rg.num_rows,
                    rg_aligned_col_compressed_sizes(l_rg, &left_aligned_root_cols),
                );
                let has_potential_partner = right_by_sig.get(&sig).is_some_and(|r_cands| {
                    r_cands
                        .iter()
                        .any(|&(r_fidx, _)| file_pair_gate0_ok(l_id.file_idx, r_fidx))
                });
                if has_potential_partner {
                    left_rgs_by_file
                        .entry(l_id.file_idx)
                        .or_default()
                        .push(l_rg_idx);
                    let l_files = matched_left_by_sig.entry(sig).or_default();
                    if l_files.last() != Some(&l_id.file_idx) {
                        l_files.push(l_id.file_idx);
                    }
                }
            }
        }

        if !matched_left_by_sig.is_empty() {
            for (sig, r_cands) in &right_by_sig {
                let Some(l_files) = matched_left_by_sig.get(sig) else {
                    continue;
                };
                for &(r_fidx, r_rg_idx) in r_cands {
                    if l_files
                        .iter()
                        .any(|&l_fidx| file_pair_gate0_ok(l_fidx, r_fidx))
                    {
                        right_rgs_by_file.entry(r_fidx).or_default().push(r_rg_idx);
                    }
                }
            }
            for rgs in right_rgs_by_file.values_mut() {
                rgs.sort_unstable();
            }
        }
    }

    if !left_rgs_by_file.is_empty() && !right_rgs_by_file.is_empty() {
        let mut right_by_hash: HashMap<(u64, u128), Vec<(u32, RowGroupChunkDescriptor)>> =
            HashMap::new();
        for (r_fidx, r_rgs) in &right_rgs_by_file {
            let outcomes = right
                .row_group_chunk_hashes(*r_fidx, r_rgs, &right_aligned_root_cols)
                .await?;
            for outcome in outcomes {
                if let ChunkHashOutcome::Hashed {
                    descriptor,
                    xxh3_128,
                    ..
                } = outcome
                {
                    right_by_hash
                        .entry((descriptor.num_rows, xxh3_128))
                        .or_default()
                        .push((*r_fidx, descriptor));
                }
            }
        }

        if !right_by_hash.is_empty() {
            for (l_fidx, l_rgs) in &left_rgs_by_file {
                let outcomes = left
                    .row_group_chunk_hashes(*l_fidx, l_rgs, &left_aligned_root_cols)
                    .await?;
                for outcome in outcomes {
                    let ChunkHashOutcome::Hashed {
                        rg_idx: l_rg_idx,
                        descriptor: l_desc,
                        xxh3_128,
                    } = outcome
                    else {
                        continue;
                    };
                    let Some(r_cands) = right_by_hash.get(&(l_desc.num_rows, xxh3_128)) else {
                        continue;
                    };
                    if let Some((r_fidx, r_desc)) = r_cands.iter().find(|(r_fidx, r_desc)| {
                        !matched_right_rgs.contains(&(*r_fidx, r_desc.rg_idx))
                            && rg_descriptors_match(&l_desc, r_desc)
                            && file_pair_gate0_ok(*l_fidx, *r_fidx)
                    }) {
                        matched_right_rgs.insert((*r_fidx, r_desc.rg_idx));
                        candidates.push(PruneUnitPair {
                            l_file_idx: *l_fidx,
                            l_rg_idx,
                            r_file_idx: *r_fidx,
                            r_rg_idx: r_desc.rg_idx,
                            num_rows: l_desc.num_rows,
                            whole_file_group: None,
                            active: true,
                        });
                    }
                }
            }
        }
    }

    let has_zero_row_wf = whole_file_pairs
        .iter()
        .any(|&(_, _, _, non_empty)| non_empty == 0);
    if candidates.is_empty() && !has_zero_row_wf {
        return Ok(ContentPrunePlan::default());
    }

    if !candidates.is_empty() {
        let (left_bounds_res, right_bounds_res) = tokio::join!(
            left.exact_key_bounds(left_key_phys),
            right.exact_key_bounds(right_key_phys),
        );
        let left_bounds = left_bounds_res?;
        let right_bounds = right_bounds_res?;
        let left_states = build_rg_bound_states(left_meta, &left_bounds);
        let right_states = build_rg_bound_states(right_meta, &right_bounds);

        let mut left_is_skipped: Vec<Vec<bool>> = left_states
            .iter()
            .enumerate()
            .map(|(f_idx, rgs)| {
                let skip_all = u32::try_from(f_idx).is_ok_and(|f| already_left_skip.contains(&f));
                rgs.iter().map(|_| skip_all).collect()
            })
            .collect();
        let mut right_is_skipped: Vec<Vec<bool>> = right_states
            .iter()
            .enumerate()
            .map(|(f_idx, rgs)| {
                let skip_all = u32::try_from(f_idx).is_ok_and(|f| already_right_skip.contains(&f));
                rgs.iter().map(|_| skip_all).collect()
            })
            .collect();

        for c in &candidates {
            if let Some(slot) = left_is_skipped
                .get_mut(c.l_file_idx as usize)
                .and_then(|r| r.get_mut(c.l_rg_idx))
            {
                *slot = true;
            }
            if let Some(slot) = right_is_skipped
                .get_mut(c.r_file_idx as usize)
                .and_then(|r| r.get_mut(c.r_rg_idx))
            {
                *slot = true;
            }
        }

        let unprune_pair = |c_idx: usize,
                            cands: &mut [PruneUnitPair],
                            l_skip: &mut [Vec<bool>],
                            r_skip: &mut [Vec<bool>]| {
            cands[c_idx].active = false;
            let c = cands[c_idx];
            if let Some(slot) = l_skip
                .get_mut(c.l_file_idx as usize)
                .and_then(|r| r.get_mut(c.l_rg_idx))
            {
                *slot = false;
            }
            if let Some(slot) = r_skip
                .get_mut(c.r_file_idx as usize)
                .and_then(|r| r.get_mut(c.r_rg_idx))
            {
                *slot = false;
            }
        };

        // Any candidate lacking valid non-float ExactKeyInterval on either side is un-pruned.
        for c_idx in 0..candidates.len() {
            let c = candidates[c_idx];
            let l_ok = matches!(
                left_states
                    .get(c.l_file_idx as usize)
                    .and_then(|r| r.get(c.l_rg_idx)),
                Some(RgBoundState::Bounded(_))
            );
            let r_ok = matches!(
                right_states
                    .get(c.r_file_idx as usize)
                    .and_then(|r| r.get(c.r_rg_idx)),
                Some(RgBoundState::Bounded(_))
            );
            if !l_ok || !r_ok {
                unprune_pair(
                    c_idx,
                    &mut candidates,
                    &mut left_is_skipped,
                    &mut right_is_skipped,
                );
            }
        }

        let run_step1_fixpoint = |cands: &mut [PruneUnitPair],
                                  l_skip: &mut [Vec<bool>],
                                  r_skip: &mut [Vec<bool>]| {
            loop {
                let mut unskipped_intervals: Vec<&ExactKeyInterval> = Vec::new();
                let mut has_unbounded_unskipped = false;

                for (states, skips) in [(&left_states, &*l_skip), (&right_states, &*r_skip)] {
                    for (f_idx, rgs) in states.iter().enumerate() {
                        for (rg_idx, st) in rgs.iter().enumerate() {
                            if skips[f_idx][rg_idx] {
                                continue;
                            }
                            match st {
                                RgBoundState::Empty => {}
                                RgBoundState::Bounded(iv) => unskipped_intervals.push(iv),
                                RgBoundState::Unbounded => {
                                    has_unbounded_unskipped = true;
                                    break;
                                }
                            }
                        }
                        if has_unbounded_unskipped {
                            break;
                        }
                    }
                    if has_unbounded_unskipped {
                        break;
                    }
                }

                if has_unbounded_unskipped {
                    for c_idx in 0..cands.len() {
                        if cands[c_idx].active {
                            unprune_pair(c_idx, cands, l_skip, r_skip);
                        }
                    }
                    break;
                }

                let mut changed = false;
                for c_idx in 0..cands.len() {
                    if !cands[c_idx].active {
                        continue;
                    }
                    let c = cands[c_idx];
                    let (Some(RgBoundState::Bounded(iv_l)), Some(RgBoundState::Bounded(iv_r))) = (
                        left_states
                            .get(c.l_file_idx as usize)
                            .and_then(|r| r.get(c.l_rg_idx)),
                        right_states
                            .get(c.r_file_idx as usize)
                            .and_then(|r| r.get(c.r_rg_idx)),
                    ) else {
                        unprune_pair(c_idx, cands, l_skip, r_skip);
                        changed = true;
                        continue;
                    };

                    let overlaps_unskipped = unskipped_intervals
                        .iter()
                        .any(|u| !intervals_disjoint(iv_l, u) || !intervals_disjoint(iv_r, u));
                    if overlaps_unskipped {
                        unprune_pair(c_idx, cands, l_skip, r_skip);
                        changed = true;
                    }
                }

                if !changed {
                    break;
                }
            }
        };

        // Step 1: Fixpoint disjointness against unskipped units on both sides.
        run_step1_fixpoint(&mut candidates, &mut left_is_skipped, &mut right_is_skipped);

        // Step 2: PK-only uniqueness verification across all non-_ducklake_row_id kept-skipped units.
        let active_indices: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.active.then_some(i))
            .collect();
        if !is_ducklake_row_id && !active_indices.is_empty() {
            let mut all_pairwise_disjoint = true;
            'outer: for (pos, &i) in active_indices.iter().enumerate() {
                let ci = candidates[i];
                let (Some(RgBoundState::Bounded(iv_li)), Some(RgBoundState::Bounded(iv_ri))) = (
                    left_states
                        .get(ci.l_file_idx as usize)
                        .and_then(|r| r.get(ci.l_rg_idx)),
                    right_states
                        .get(ci.r_file_idx as usize)
                        .and_then(|r| r.get(ci.r_rg_idx)),
                ) else {
                    all_pairwise_disjoint = false;
                    break;
                };
                for &j in &active_indices[(pos + 1)..] {
                    let cj = candidates[j];
                    let (Some(RgBoundState::Bounded(iv_lj)), Some(RgBoundState::Bounded(iv_rj))) = (
                        left_states
                            .get(cj.l_file_idx as usize)
                            .and_then(|r| r.get(cj.l_rg_idx)),
                        right_states
                            .get(cj.r_file_idx as usize)
                            .and_then(|r| r.get(cj.r_rg_idx)),
                    ) else {
                        all_pairwise_disjoint = false;
                        break 'outer;
                    };
                    if !intervals_disjoint(iv_li, iv_lj)
                        || !intervals_disjoint(iv_ri, iv_rj)
                        || !intervals_disjoint(iv_li, iv_rj)
                        || !intervals_disjoint(iv_ri, iv_lj)
                    {
                        all_pairwise_disjoint = false;
                        break 'outer;
                    }
                }
            }

            let dup_units = verify_gate3_pk_uniqueness(
                left,
                left_meta,
                plan,
                opts,
                &candidates,
                all_pairwise_disjoint,
            )
            .await?;

            if !dup_units.is_empty() {
                for c_idx in dup_units {
                    if candidates[c_idx].active {
                        unprune_pair(
                            c_idx,
                            &mut candidates,
                            &mut left_is_skipped,
                            &mut right_is_skipped,
                        );
                    }
                }
                // Step 3: Repeat Step 1 until fixpoint convergence.
                run_step1_fixpoint(&mut candidates, &mut left_is_skipped, &mut right_is_skipped);
            }
        }
    }

    let mut wf_kept_counts = vec![0usize; whole_file_pairs.len()];
    for c in &candidates {
        if c.active
            && let Some(wf_id) = c.whole_file_group
        {
            wf_kept_counts[wf_id] += 1;
        }
    }

    let mut out = ContentPrunePlan::default();
    let mut whole_file_accepted = vec![false; whole_file_pairs.len()];
    for (wf_id, &(l_fidx, r_fidx, wf_rows, expected_non_empty)) in
        whole_file_pairs.iter().enumerate()
    {
        if wf_kept_counts[wf_id] == expected_non_empty {
            whole_file_accepted[wf_id] = true;
            out.left_skip_files.insert(l_fidx);
            out.right_skip_files.insert(r_fidx);
            out.pruned_files += 1;
            out.pruned_rows = out.pruned_rows.saturating_add(wf_rows);
        }
    }

    for c in &candidates {
        if !c.active {
            continue;
        }
        if let Some(wf_id) = c.whole_file_group
            && whole_file_accepted[wf_id]
        {
            continue;
        }
        out.left_skip_rgs
            .entry(c.l_file_idx)
            .or_default()
            .insert(c.l_rg_idx);
        out.right_skip_rgs
            .entry(c.r_file_idx)
            .or_default()
            .insert(c.r_rg_idx);
        out.pruned_row_groups += 1;
        out.pruned_rows = out.pruned_rows.saturating_add(c.num_rows);
    }

    Ok(out)
}

fn build_keyless_alignment_plan(
    left: &Schema,
    right: &Schema,
    align_opts: &SchemaAlignOptions,
    left_defaults: &BTreeMap<String, DefaultScalar>,
    right_defaults: &BTreeMap<String, DefaultScalar>,
    _report_diff: &SchemaDiff,
) -> Result<SchemaAlignmentPlan> {
    align_schemas_keyless(left, right, align_opts, left_defaults, right_defaults)
}

async fn iblt_scan_side(
    source: &dyn LakeSource,
    scan_opts: &ScanOptions,
    hash_plan: &Arc<CompiledHashPlan>,
    iblt: &mut Iblt,
    insert: bool,
    canonicalized_float_count: &mut u64,
) -> Result<()> {
    let mut rx = source.open_hashed_scan(scan_opts.clone(), Arc::clone(hash_plan))?;
    let zero_loc = RowLoc {
        file_idx: 0,
        row_offset: 0,
    };
    while let Some(chunk_res) = rx.recv().await {
        let chunk = chunk_res?;
        *canonicalized_float_count =
            canonicalized_float_count.saturating_add(chunk.canonicalized_float_count);
        for rec in chunk.records {
            if insert {
                iblt.insert(rec.pk_hash, zero_loc);
            } else {
                iblt.remove(rec.pk_hash, zero_loc);
            }
        }
    }
    Ok(())
}

async fn resolve_iblt_locs(
    source: &dyn LakeSource,
    scan_opts: &ScanOptions,
    hash_plan: Arc<CompiledHashPlan>,
    keys: impl IntoIterator<Item = u128>,
    is_left: bool,
    need_locs: bool,
    acc: &mut DiffAccumulator,
) -> Result<()> {
    // Excess copies per row hash on this side.
    let mut wanted: HashMap<u128, usize> = HashMap::new();
    for key in keys {
        *wanted.entry(key).or_default() += 1;
    }
    if wanted.is_empty() {
        return Ok(());
    }
    if !need_locs {
        let count = wanted.values().sum::<usize>() as u64;
        if is_left {
            acc.removed = count;
        } else {
            acc.added = count;
        }
        return Ok(());
    }
    // The spilled merge pairs copies of a row from the lowest location up, leaving the
    // highest-located copies unpaired; keep those. Scanning every row makes the choice
    // independent of the order files arrive in.
    let mut kept: HashMap<u128, Vec<RowLoc>> = HashMap::with_capacity(wanted.len());
    let mut rx = source.open_hashed_scan(scan_opts.clone(), hash_plan)?;
    while let Some(chunk_res) = rx.recv().await {
        let chunk = chunk_res?;
        for rec in chunk.records {
            let Some(&need) = wanted.get(&rec.pk_hash) else {
                continue;
            };
            let locs = kept.entry(rec.pk_hash).or_default();
            locs.push(rec.loc);
            if locs.len() > need
                && let Some(lowest) = locs
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, l)| **l)
                    .map(|(i, _)| i)
            {
                locs.swap_remove(lowest);
            }
        }
    }
    let mut matched: Vec<(u128, RowLoc)> = kept
        .into_iter()
        .flat_map(|(pk, locs)| locs.into_iter().map(move |loc| (pk, loc)))
        .collect();
    matched.sort_unstable_by_key(|&(pk, loc)| (pk, loc.file_idx, loc.row_offset));
    for (pk_hash, loc) in matched {
        if is_left {
            acc.offer_removed_loc(pk_hash, loc)?;
        } else {
            acc.offer_added(pk_hash, loc)?;
        }
    }
    Ok(())
}

struct KeylessIbltSide<'a> {
    source: &'a dyn LakeSource,
    scan_opts: &'a ScanOptions,
}

async fn try_keyless_iblt_diff(
    left: KeylessIbltSide<'_>,
    right: KeylessIbltSide<'_>,
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    canonicalized_float_count: &mut u64,
    acc: &mut DiffAccumulator,
) -> Result<bool> {
    let left_hash_plan = Arc::new(CompiledHashPlan::from_alignment(plan, true));
    let right_hash_plan = Arc::new(CompiledHashPlan::from_alignment(plan, false));

    let mut iblt = Iblt::new();
    let mut iblt_float_count = 0u64;
    iblt_scan_side(
        left.source,
        left.scan_opts,
        &left_hash_plan,
        &mut iblt,
        true,
        &mut iblt_float_count,
    )
    .await?;
    iblt_scan_side(
        right.source,
        right.scan_opts,
        &right_hash_plan,
        &mut iblt,
        false,
        &mut iblt_float_count,
    )
    .await?;

    match iblt.decode() {
        IbltDecode::Decoded {
            left_only,
            right_only,
        } => {
            *canonicalized_float_count = canonicalized_float_count.saturating_add(iblt_float_count);
            let need_locs = opts.sample_limit > 0
                || opts.write_diff.is_some()
                || opts.write_dirty_keys.is_some()
                || opts.write_triage_pack.is_some();

            resolve_iblt_locs(
                left.source,
                left.scan_opts,
                left_hash_plan,
                left_only.iter().map(|i| i.key),
                true,
                need_locs,
                acc,
            )
            .await?;
            resolve_iblt_locs(
                right.source,
                right.scan_opts,
                right_hash_plan,
                right_only.iter().map(|i| i.key),
                false,
                need_locs,
                acc,
            )
            .await?;

            Ok(true)
        }
        IbltDecode::Overflow => Ok(false),
    }
}

struct PageSkipSide<'a> {
    source: &'a dyn LakeSource,
    meta: &'a TableSnapshotMeta,
    scan_opts: &'a mut ScanOptions,
}

async fn plan_and_verify_local_page_skips(
    left: PageSkipSide<'_>,
    right: PageSkipSide<'_>,
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
) -> Result<Option<PageSkipSummary>> {
    let schema_ok = plan.diff.added.is_empty()
        && plan.diff.removed.is_empty()
        && plan
            .key_columns
            .iter()
            .chain(plan.value_columns.iter())
            .all(|c| {
                c.compat == Some(SchemaCompat::Exact)
                    && matches!(c.left, ColumnAlignSource::Present { .. })
                    && matches!(c.right, ColumnAlignSource::Present { .. })
            });

    let (left_idents_res, right_idents_res) = tokio::join!(
        left.source.file_identity_metadata(),
        right.source.file_identity_metadata()
    );
    let left_idents = left_idents_res?;
    let right_idents = right_idents_res?;
    if left_idents.is_empty()
        || left_idents.len() != right_idents.len()
        || left_idents
            .iter()
            .chain(right_idents.iter())
            .any(|id| id.store_kind.is_some() || !std::path::Path::new(&id.path).is_file())
    {
        return Ok(None);
    }

    if !schema_ok {
        return Ok(Some(PageSkipSummary {
            spans_skipped: 0,
            rows_skipped: 0,
            fallback_reason: Some("schema_not_exact".to_owned()),
        }));
    }

    type CandidatePageSkip = (
        u32,
        u32,
        lakediff_source::parquet_local::PageSkipPlan,
        BTreeMap<usize, Vec<std::ops::Range<u64>>>,
    );
    let mut candidate_skips: Vec<CandidatePageSkip> = Vec::new();
    let mut last_fallback: Option<String> = None;

    for (l_id, r_id) in left_idents.iter().zip(right_idents.iter()) {
        if left.scan_opts.skip_file_indices.contains(&l_id.file_idx)
            || right.scan_opts.skip_file_indices.contains(&r_id.file_idx)
            || l_id.hive_partitions != r_id.hive_partitions
        {
            continue;
        }
        let l_path = Path::new(&l_id.path);
        let r_path = Path::new(&r_id.path);
        let (Ok(l_file), Ok(r_file)) = (std::fs::File::open(l_path), std::fs::File::open(r_path))
        else {
            last_fallback = Some("failed_to_open_local_files".to_owned());
            continue;
        };
        let reader_opts =
            ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
        let (Ok(l_ar_meta), Ok(r_ar_meta)) = (
            ArrowReaderMetadata::load(&l_file, reader_opts.clone()),
            ArrowReaderMetadata::load(&r_file, reader_opts),
        ) else {
            last_fallback = Some("failed_to_load_parquet_metadata".to_owned());
            continue;
        };
        let l_pq_meta = l_ar_meta.metadata();
        let r_pq_meta = r_ar_meta.metadata();

        let Some(leaf_pairs) = map_aligned_leaf_columns(
            plan,
            l_pq_meta.file_metadata().schema_descr(),
            r_pq_meta.file_metadata().schema_descr(),
        ) else {
            last_fallback = Some("non_flat_or_nested_column".to_owned());
            continue;
        };

        let page_plan = plan_local_page_skips(
            l_path,
            r_path,
            l_pq_meta,
            r_pq_meta,
            &leaf_pairs,
            true,
            false,
        );

        if page_plan.summary.rows_skipped == 0 {
            if page_plan.summary.fallback_reason.is_some() {
                last_fallback = page_plan.summary.fallback_reason;
            }
            continue;
        }

        let mut skip_map = page_plan.to_skip_row_ranges();
        let already_l_rgs = left.scan_opts.skip_row_groups.get(&l_id.file_idx);
        let already_r_rgs = right.scan_opts.skip_row_groups.get(&r_id.file_idx);
        skip_map.retain(|rg_idx, _| {
            !already_l_rgs.is_some_and(|s| s.contains(rg_idx))
                && !already_r_rgs.is_some_and(|s| s.contains(rg_idx))
        });
        if !skip_map.is_empty() {
            candidate_skips.push((l_id.file_idx, r_id.file_idx, page_plan, skip_map));
        }
    }

    let (left_dup_rgs, right_dup_rgs) = if candidate_skips.is_empty() {
        (HashSet::new(), HashSet::new())
    } else {
        let PkUniquenessCheck::Checked(l_dups) = verify_page_skip_pk_uniqueness(
            left.source,
            left.meta,
            left.scan_opts,
            plan,
            opts,
            true,
        )
        .await?
        else {
            return Ok(Some(PageSkipSummary {
                spans_skipped: 0,
                rows_skipped: 0,
                fallback_reason: Some("page_skip_pk_check_budget_exceeded".to_owned()),
            }));
        };
        let PkUniquenessCheck::Checked(r_dups) = verify_page_skip_pk_uniqueness(
            right.source,
            right.meta,
            right.scan_opts,
            plan,
            opts,
            false,
        )
        .await?
        else {
            return Ok(Some(PageSkipSummary {
                spans_skipped: 0,
                rows_skipped: 0,
                fallback_reason: Some("page_skip_pk_check_budget_exceeded".to_owned()),
            }));
        };
        (l_dups, r_dups)
    };

    let mut total_rows_skipped = 0_u64;
    let mut total_spans_skipped = 0_usize;

    for (l_fidx, r_fidx, page_plan, mut skip_map) in candidate_skips {
        skip_map.retain(|&rg_idx, _| {
            !left_dup_rgs.contains(&(l_fidx, rg_idx)) && !right_dup_rgs.contains(&(r_fidx, rg_idx))
        });
        if skip_map.is_empty() {
            continue;
        }

        let mut file_rows_skipped = 0_u64;
        let mut file_spans_skipped = 0_usize;
        for rg_skip in &page_plan.row_groups {
            if skip_map.contains_key(&rg_skip.rg_idx) {
                file_spans_skipped += rg_skip.skipped_row_ranges.len();
                for range in &rg_skip.skipped_row_ranges {
                    file_rows_skipped =
                        file_rows_skipped.saturating_add(range.end.saturating_sub(range.start));
                }
            }
        }

        if file_rows_skipped > 0 {
            left.scan_opts
                .skip_row_ranges
                .insert(l_fidx, skip_map.clone());
            right.scan_opts.skip_row_ranges.insert(r_fidx, skip_map);
            total_rows_skipped = total_rows_skipped.saturating_add(file_rows_skipped);
            total_spans_skipped = total_spans_skipped.saturating_add(file_spans_skipped);
        }
    }

    let fallback_reason = if total_rows_skipped == 0 {
        last_fallback
    } else {
        None
    };

    Ok(Some(PageSkipSummary {
        spans_skipped: total_spans_skipped,
        rows_skipped: total_rows_skipped,
        fallback_reason,
    }))
}

fn map_aligned_leaf_columns(
    plan: &SchemaAlignmentPlan,
    l_descr: &parquet::schema::types::SchemaDescriptor,
    r_descr: &parquet::schema::types::SchemaDescriptor,
) -> Option<Vec<(usize, usize)>> {
    let mut l_by_name = HashMap::new();
    for (idx, col) in l_descr.columns().iter().enumerate() {
        let parts = col.path().parts();
        if parts.len() == 1 {
            l_by_name.insert(parts[0].as_str(), idx);
        }
    }
    let mut r_by_name = HashMap::new();
    for (idx, col) in r_descr.columns().iter().enumerate() {
        let parts = col.path().parts();
        if parts.len() == 1 {
            r_by_name.insert(parts[0].as_str(), idx);
        }
    }

    let mut pairs = Vec::with_capacity(plan.key_columns.len() + plan.value_columns.len());

    for col in plan.key_columns.iter().chain(plan.value_columns.iter()) {
        let (
            ColumnAlignSource::Present {
                field_name: l_name, ..
            },
            ColumnAlignSource::Present {
                field_name: r_name, ..
            },
        ) = (&col.left, &col.right)
        else {
            return None;
        };
        let &l_idx = l_by_name.get(l_name.as_str())?;
        let &r_idx = r_by_name.get(r_name.as_str())?;
        pairs.push((l_idx, r_idx));
    }

    Some(pairs)
}

enum PkUniquenessCheck {
    Checked(HashSet<(u32, usize)>),
    BudgetExceeded,
}

async fn verify_page_skip_pk_uniqueness(
    source: &dyn LakeSource,
    meta: &TableSnapshotMeta,
    scan_opts: &ScanOptions,
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    is_left: bool,
) -> Result<PkUniquenessCheck> {
    let mut pk_scan_opts = ScanOptions::with_budget(Arc::clone(&opts.budget));
    let mut key_proj = Vec::new();
    let mut seen_keys = HashSet::new();
    for k in &plan.key_columns {
        let src = if is_left { &k.left } else { &k.right };
        if let ColumnAlignSource::Present { field_name, .. } = src
            && seen_keys.insert(field_name.clone())
        {
            key_proj.push(field_name.clone());
        }
    }
    pk_scan_opts.projected_columns = Some(key_proj);
    pk_scan_opts.force_path = scan_opts.force_path;
    pk_scan_opts.max_window_rows = opts.test_max_window_rows;
    pk_scan_opts.skip_file_indices = scan_opts.skip_file_indices.clone();
    pk_scan_opts.skip_row_groups = scan_opts.skip_row_groups.clone();

    let mut rg_ranges_by_file: HashMap<u32, Vec<(u32, u32, usize)>> = HashMap::new();
    for (f_idx_usize, f_meta) in meta.files.iter().enumerate() {
        let Ok(f_idx) = u32::try_from(f_idx_usize) else {
            continue;
        };
        let mut ranges = Vec::new();
        let mut row_start = 0_u64;
        for (rg_idx, rg) in f_meta.row_groups.iter().enumerate() {
            let row_end = row_start.saturating_add(rg.num_rows);
            if let (Ok(s), Ok(e)) = (u32::try_from(row_start), u32::try_from(row_end)) {
                ranges.push((s, e, rg_idx));
            }
            row_start = row_end;
        }
        rg_ranges_by_file.insert(f_idx, ranges);
    }

    let pk_only_plan = SchemaAlignmentPlan {
        key_columns: plan.key_columns.clone(),
        value_columns: Vec::new(),
        diff: plan.diff.clone(),
    };
    let hash_plan = Arc::new(CompiledHashPlan::from_alignment(&pk_only_plan, is_left));

    let mut rx = source.open_hashed_scan(pk_scan_opts, hash_plan)?;
    let mut seen: HashMap<u128, (u32, usize)> = HashMap::new();
    let mut seen_guard = StateBudgetGuard::new(Arc::clone(&opts.budget));
    let mut dup_rgs: HashSet<(u32, usize)> = HashSet::new();
    const SEEN_ENTRY_BYTES: usize = std::mem::size_of::<(u128, (u32, usize))>() + 16;
    while let Some(chunk_res) = rx.recv().await {
        let chunk = chunk_res?;
        for rec in chunk.records {
            let rg_idx = rg_ranges_by_file
                .get(&rec.loc.file_idx)
                .and_then(|ranges| {
                    ranges
                        .iter()
                        .find(|&&(s, e, _)| rec.loc.row_offset >= s && rec.loc.row_offset < e)
                        .map(|&(_, _, idx)| idx)
                })
                .unwrap_or(0);
            let cur = (rec.loc.file_idx, rg_idx);
            if let Some(&prev) = seen.get(&rec.pk_hash) {
                dup_rgs.insert(prev);
                dup_rgs.insert(cur);
            } else {
                if !seen_guard.try_reserve(SEEN_ENTRY_BYTES) {
                    return Ok(PkUniquenessCheck::BudgetExceeded);
                }
                seen.insert(rec.pk_hash, cur);
            }
        }
    }
    Ok(PkUniquenessCheck::Checked(dup_rgs))
}

fn resolve_vector_column_encodings(
    plan: &SchemaAlignmentPlan,
    left_schema: &Schema,
    right_schema: &Schema,
    opts: &DiffOptions,
) -> Vec<Option<VectorEncoding>> {
    let mut explicit_map: HashMap<&str, VectorEncoding> = HashMap::new();
    for spec in &opts.vector_columns {
        explicit_map.insert(spec.column.as_str(), spec.encoding);
    }

    plan.value_columns
        .iter()
        .map(|col| {
            if let Some(&enc) = explicit_map.get(col.canonical_name.as_str()) {
                return Some(enc);
            }
            if let ColumnAlignSource::Present { field_name, .. } = &col.left
                && let Some(&enc) = explicit_map.get(field_name.as_str())
            {
                return Some(enc);
            }
            if let ColumnAlignSource::Present { field_name, .. } = &col.right
                && let Some(&enc) = explicit_map.get(field_name.as_str())
            {
                return Some(enc);
            }
            let l_auto = match &col.left {
                ColumnAlignSource::Present { field_name, .. } => left_schema
                    .field_with_name(field_name)
                    .ok()
                    .is_some_and(|f| crate::tier0_meta::is_auto_vector_list_type(f.data_type())),
                ColumnAlignSource::Default(_) => false,
            };
            let r_auto = match &col.right {
                ColumnAlignSource::Present { field_name, .. } => right_schema
                    .field_with_name(field_name)
                    .ok()
                    .is_some_and(|f| crate::tier0_meta::is_auto_vector_list_type(f.data_type())),
                ColumnAlignSource::Default(_) => false,
            };
            if l_auto || r_auto {
                Some(VectorEncoding::Auto)
            } else {
                None
            }
        })
        .collect()
}

struct VectorColAcc {
    column: String,
    encoding: VectorEncoding,
    left_expected_dim: Option<usize>,
    right_expected_dim: Option<usize>,
    matched_pairs: u64,
    within_tolerance_pairs: u64,
    drifted_pairs: u64,
    zero_vector_pairs: u64,
    nan_vector_pairs: u64,
    dim_mismatch_rows: u64,
    sum_cosine_distance: f64,
    max_cosine_distance: f64,
    max_norm_rel_delta: f64,
}

impl VectorColAcc {
    fn new(column: String, encoding: VectorEncoding) -> Self {
        Self {
            column,
            encoding,
            left_expected_dim: None,
            right_expected_dim: None,
            matched_pairs: 0,
            within_tolerance_pairs: 0,
            drifted_pairs: 0,
            zero_vector_pairs: 0,
            nan_vector_pairs: 0,
            dim_mismatch_rows: 0,
            sum_cosine_distance: 0.0,
            max_cosine_distance: 0.0,
            max_norm_rel_delta: 0.0,
        }
    }

    fn record_pair(&mut self, metrics: &VectorPairMetrics, vec_tol: Option<(f64, f64)>) -> bool {
        self.matched_pairs = self.matched_pairs.saturating_add(1);
        if metrics.zero_vector {
            self.zero_vector_pairs = self.zero_vector_pairs.saturating_add(1);
        }
        if metrics.nan_vector {
            self.nan_vector_pairs = self.nan_vector_pairs.saturating_add(1);
        }
        if metrics.cosine_distance.is_finite() {
            self.sum_cosine_distance += metrics.cosine_distance;
            if metrics.cosine_distance > self.max_cosine_distance {
                self.max_cosine_distance = metrics.cosine_distance;
            }
        }
        if metrics.norm_rel_delta.is_finite() && metrics.norm_rel_delta > self.max_norm_rel_delta {
            self.max_norm_rel_delta = metrics.norm_rel_delta;
        }
        let within = vec_tol
            .is_some_and(|(min_cos, norm_tol)| metrics.is_within_tolerance(min_cos, norm_tol));
        if within {
            self.within_tolerance_pairs = self.within_tolerance_pairs.saturating_add(1);
        } else {
            self.drifted_pairs = self.drifted_pairs.saturating_add(1);
        }
        within
    }

    fn finish(self) -> VectorDiffSummary {
        let mean_cosine_distance = if self.matched_pairs > 0 {
            self.sum_cosine_distance / self.matched_pairs as f64
        } else {
            0.0
        };
        VectorDiffSummary {
            column: self.column,
            matched_pairs: self.matched_pairs,
            within_tolerance_pairs: self.within_tolerance_pairs,
            drifted_pairs: self.drifted_pairs,
            zero_vector_pairs: self.zero_vector_pairs,
            nan_vector_pairs: self.nan_vector_pairs,
            dim_mismatch_rows: self.dim_mismatch_rows,
            mean_cosine_distance,
            max_cosine_distance: self.max_cosine_distance,
            max_norm_rel_delta: self.max_norm_rel_delta,
            sw2: None,
        }
    }
}

fn decode_align_source_vector(
    src: &ColumnAlignSource,
    batch: &RecordBatch,
    row: usize,
    encoding: VectorEncoding,
    acc: Option<&mut VectorColAcc>,
    is_left: bool,
) -> Option<Vec<f64>> {
    let ColumnAlignSource::Present { field_name, .. } = src else {
        return None;
    };
    let arr = batch.column_by_name(field_name)?;
    let Some(acc) = acc else {
        let mut dummy = None;
        return decode_vector_row(arr.as_ref(), row, encoding, &mut dummy)
            .ok()
            .flatten();
    };
    let exp_dim = if is_left {
        &mut acc.left_expected_dim
    } else {
        &mut acc.right_expected_dim
    };
    match decode_vector_row(arr.as_ref(), row, encoding, exp_dim) {
        Ok(vec_opt) => vec_opt,
        Err(VectorRowError::DimMismatch) => {
            acc.dim_mismatch_rows = acc.dim_mismatch_rows.saturating_add(1);
            None
        }
        Err(_) => None,
    }
}

fn format_cols_json_from_batch(
    batch: &RecordBatch,
    row: usize,
    cols: &[AlignedColumn],
    use_left: bool,
) -> String {
    let map = format_aligned_values(batch, row, cols, use_left);
    serde_json::to_string(&map).unwrap_or_else(|_| "{}".to_owned())
}

async fn hydrate_chunk_triage_keys(
    left: &dyn LakeSource,
    l_requests: &[HydrationRequest],
    chunk: &[(RowLoc, RowLoc)],
    plan: &SchemaAlignmentPlan,
    budget: &Arc<MemoryBudget>,
) -> Result<Vec<(String, String)>> {
    let mut key_cols = Vec::new();
    let mut seen = HashSet::new();
    for k in &plan.key_columns {
        if let ColumnAlignSource::Present { field_name, .. } = &k.left
            && seen.insert(field_name.clone())
        {
            key_cols.push(field_name.clone());
        }
    }
    if key_cols.is_empty() {
        return Ok(chunk
            .iter()
            .map(|&(l, r)| {
                let h = mix128(
                    (u128::from(l.file_idx) << 64)
                        | u128::from(l.row_offset) ^ u128::from(r.row_offset),
                );
                ("{}".to_owned(), format!("0x{h:032x}"))
            })
            .collect());
    }
    let batches = left
        .hydrate_columns_cached(l_requests, &key_cols, budget)
        .await?;
    let idx_map = index_hydrated(&batches);
    Ok(extract_chunk_triage_keys_from_batches(
        chunk, &batches, &idx_map, plan,
    ))
}

fn extract_chunk_triage_keys_from_batches(
    chunk: &[(RowLoc, RowLoc)],
    batches: &[HydratedBatch],
    idx_map: &HashMap<(u32, u32), (usize, usize)>,
    plan: &SchemaAlignmentPlan,
) -> Vec<(String, String)> {
    let mut hasher = ColumnarHasher::new();
    let batch_pk_hashes: Vec<Option<Vec<u128>>> = batches
        .iter()
        .map(|hb| {
            let specs = plan.left_key_specs(hb.batch.schema().as_ref()).ok()?;
            if specs.is_empty() {
                return None;
            }
            hasher
                .hash_columns_with_defaults(&hb.batch, &specs)
                .ok()
                .map(<[u128]>::to_vec)
        })
        .collect();

    chunk
        .iter()
        .map(|&(l_loc, _)| {
            if let Some(&(lb, lr)) = idx_map.get(&(l_loc.file_idx, l_loc.row_offset)) {
                let h = batch_pk_hashes
                    .get(lb)
                    .and_then(Option::as_ref)
                    .and_then(|hashes| hashes.get(lr).copied())
                    .unwrap_or_else(|| {
                        mix128((u128::from(l_loc.file_idx) << 64) | u128::from(l_loc.row_offset))
                    });
                let pkh = format!("0x{h:032x}");
                let kj =
                    format_cols_json_from_batch(&batches[lb].batch, lr, &plan.key_columns, true);
                (kj, pkh)
            } else {
                let h = mix128((u128::from(l_loc.file_idx) << 64) | u128::from(l_loc.row_offset));
                ("{}".to_owned(), format!("0x{h:032x}"))
            }
        })
        .collect()
}

async fn collect_triage_side(
    source: &dyn LakeSource,
    plan: &SchemaAlignmentPlan,
    cands: &[(u128, RowLoc)],
    use_left: bool,
    budget: &Arc<MemoryBudget>,
    collector: &mut TriageCollector,
) -> Result<()> {
    if cands.is_empty() {
        return Ok(());
    }
    let proj = collect_projected_columns(plan, use_left);
    let locs: Vec<RowLoc> = cands.iter().map(|&(_, loc)| loc).collect();
    let batches = hydrate_locs(source, &locs, &proj, budget).await?;
    let idx_map = index_hydrated(&batches);
    for &(pk_hash, loc) in cands {
        if let Some(&(b, r)) = idx_map.get(&(loc.file_idx, loc.row_offset)) {
            let key_json =
                format_cols_json_from_batch(&batches[b].batch, r, &plan.key_columns, use_left);
            let row_json =
                format_cols_json_from_batch(&batches[b].batch, r, &plan.value_columns, use_left);
            let (reason, before, after) = if use_left {
                (TriageReason::Removed, Some(row_json), None)
            } else {
                (TriageReason::Added, None, Some(row_json))
            };
            collector.push(TriageRecord {
                reason,
                score: 1.0,
                column: None,
                key_json,
                pk_hash: format!("0x{pk_hash:032x}"),
                before,
                after,
            });
        }
    }
    Ok(())
}

async fn collect_triage_added_removed(
    left: &dyn LakeSource,
    right: &dyn LakeSource,
    plan: &SchemaAlignmentPlan,
    added_cands: &[(u128, RowLoc)],
    removed_cands: &[(u128, RowLoc)],
    budget: &Arc<MemoryBudget>,
    collector: &mut TriageCollector,
) -> Result<()> {
    collect_triage_side(left, plan, removed_cands, true, budget, collector).await?;
    collect_triage_side(right, plan, added_cands, false, budget, collector).await?;
    Ok(())
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::fs::File;

    use arrow_array::{Float64Array, Int64Array, StringArray};
    use lakediff_core::spill::visited_bitset_bytes;
    use lakediff_source::open_source;
    use parquet::arrow::ArrowWriter;

    use super::*;
    use crate::snapshot::{SnapshotOptions, write_snapshot};

    fn write_parquet(path: &Path, batch: &RecordBatch) {
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    #[test]
    fn max_in_mem_rows_respects_state_pool_across_budgets() {
        for mb in [1usize, 2, 4, 8, 16, 64, 128, 256, 512] {
            let budget = MemoryBudget::new(mb * 1024 * 1024);
            let max_rows = max_in_mem_rows(
                budget.state_limit(),
                std::mem::size_of::<InFlightRecord>(),
                IN_MEM_FIXED_OVERHEAD_BYTES,
            );
            let data_and_bitset = max_rows
                .saturating_mul(std::mem::size_of::<InFlightRecord>())
                .saturating_add(visited_bitset_bytes(max_rows));
            assert!(data_and_bitset <= budget.state_limit());
            if max_rows > 0 {
                let total = data_and_bitset.saturating_add(IN_MEM_FIXED_OVERHEAD_BYTES);
                assert!(
                    total <= budget.state_limit(),
                    "budget {mb}MiB: total {total} > state_limit {}",
                    budget.state_limit()
                );
            }
        }

        let b1 = MemoryBudget::new(1024 * 1024);
        assert_eq!(
            max_in_mem_rows(
                b1.state_limit(),
                std::mem::size_of::<InFlightRecord>(),
                IN_MEM_FIXED_OVERHEAD_BYTES
            ),
            0
        );
    }

    #[test]
    fn in_memory_diff_needs_room_for_probe_rows_that_cannot_pair() {
        let state = |mib: usize| MemoryBudget::new(mib * 1024 * 1024).state_limit();
        // Real elexon_b1610_hh 2026-Q2 pair: 5.07M build rows, 11.42M probe rows.
        let (build, probe) = (5_069_232, 11_416_848);
        // The build side alone fits at 256 MiB; the 6.35M rows that cannot pair do not.
        assert!(in_memory_fits(state(256), build, build, SPILL_MIN_RESERVE));
        assert!(!in_memory_fits(state(256), build, probe, SPILL_MIN_RESERVE));
        assert!(!in_memory_fits(state(512), build, probe, SPILL_MIN_RESERVE));
        assert!(in_memory_fits(state(1024), build, probe, SPILL_MIN_RESERVE));
        // Equal sides need no extra room: the 2.45M benchmark stays in memory at 128 MiB.
        assert!(in_memory_fits(
            state(128),
            2_450_000,
            2_450_000,
            SPILL_MIN_RESERVE
        ));
    }

    #[tokio::test]
    async fn tier2_diff_basic_probe_skip_spill_and_snap_parity() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("left.parquet");
        let right_path = dir.path().join("right.parquet");
        let snap_path = dir.path().join("left.snap");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, false),
            Field::new("tag", DataType::Utf8, true),
        ]));

        let left_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(Float64Array::from(vec![-0.0, f64::NAN, 10.0, 20.0])),
                Arc::new(StringArray::from(vec![
                    Some("a"),
                    Some("b"),
                    Some("c"),
                    None,
                ])),
            ],
        )
        .unwrap();
        write_parquet(&left_path, &left_batch);

        // id=1: +0.0 == -0.0 (unchanged); id=2: NaN == NaN (unchanged);
        // id=3: removed; id=4: modified (tag None -> "d"); id=5: added.
        let right_batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 4, 5])),
                Arc::new(Float64Array::from(vec![0.0, f64::NAN, 20.0, 30.0])),
                Arc::new(StringArray::from(vec![
                    Some("a"),
                    Some("b"),
                    Some("d"),
                    Some("e"),
                ])),
            ],
        )
        .unwrap();
        write_parquet(&right_path, &right_batch);

        let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

        let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.key_columns = vec!["id".to_owned()];
        let ram_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &opts)
            .await
            .unwrap();
        assert!(!ram_rep.spill_triggered);
        assert_eq!(
            (ram_rep.added, ram_rep.removed, ram_rep.modified),
            (1, 1, 1)
        );
        assert_eq!(ram_rep.column_attribution.get("tag").copied(), Some(1));
        assert_eq!(ram_rep.attribution_mode, AttributionMode::Exact);
        assert_eq!(ram_rep.outcome, ExitOutcome::Finding);
        assert!(ram_rep.canonicalized_float_count >= 2);
        assert!(
            ram_rep
                .findings
                .iter()
                .any(|f| f.rule_id == "diff.row_changes" && f.severity == Severity::Error)
        );

        let mut spill_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::new(1024 * 1024)));
        spill_opts.key_columns = vec!["id".to_owned()];
        spill_opts.force_spill = true;
        let spill_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &spill_opts)
            .await
            .unwrap();
        assert!(spill_rep.spill_triggered);
        assert_eq!(
            (spill_rep.added, spill_rep.removed, spill_rep.modified),
            (1, 1, 1)
        );
        assert_eq!(spill_rep.column_attribution, ram_rep.column_attribution);

        let mut snap_write_opts =
            SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::new(1024 * 1024)));
        snap_write_opts.key_columns = vec!["id".to_owned()];
        write_snapshot(left_src.as_ref(), &snap_write_opts)
            .await
            .unwrap();

        let mut snap_diff_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::new(1024 * 1024)));
        snap_diff_opts.key_columns = vec!["id".to_owned()];
        snap_diff_opts.against_snap = Some(snap_path);
        let snap_rep = tier2_diff(None, right_src.as_ref(), &snap_diff_opts)
            .await
            .unwrap();
        assert!(snap_rep.baseline_hash_only);
        assert_eq!(
            (snap_rep.added, snap_rep.removed, snap_rep.modified),
            (1, 1, 1)
        );
        let rem_sample = snap_rep
            .samples
            .iter()
            .find(|s| s.kind == SampleKind::Removed)
            .unwrap();
        assert!(rem_sample.key.starts_with("hash:0x"));
        assert!(rem_sample.key.contains("snapshot hashes only"));
    }

    #[tokio::test]
    async fn tier2_diff_max_diff_strict_tz_and_probe_pending_overflow() {
        use arrow_array::TimestampMicrosecondArray;
        use arrow_schema::TimeUnit;

        let dir = tempfile::tempdir().unwrap();

        // 1. --strict TimezoneMismatch vs --coerce-naive-utc + --max-diff + --sample 0
        let tz_l = dir.path().join("tz_l.parquet");
        let tz_r = dir.path().join("tz_r.parquet");
        let l_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new(
                    "ts",
                    DataType::Timestamp(TimeUnit::Microsecond, None),
                    false,
                ),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(TimestampMicrosecondArray::from(vec![1_000_000, 2_000_000])),
            ],
        )
        .unwrap();
        let r_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new(
                    "ts",
                    DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                    false,
                ),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(
                    TimestampMicrosecondArray::from(vec![1_000_000, 2_000_000])
                        .with_timezone("UTC"),
                ),
            ],
        )
        .unwrap();
        write_parquet(&tz_l, &l_batch);
        write_parquet(&tz_r, &r_batch);

        let src_l = open_source(tz_l.to_str().unwrap()).await.unwrap();
        let src_r = open_source(tz_r.to_str().unwrap()).await.unwrap();

        let mut strict_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        strict_opts.key_columns = vec!["id".to_owned()];
        strict_opts.strict = true;
        let strict_rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &strict_opts)
            .await
            .unwrap();
        assert_eq!(strict_rep.outcome, ExitOutcome::Error);
        assert!(
            strict_rep
                .findings
                .iter()
                .any(|f| f.rule_id == "diff.timezone_mismatch")
        );

        let mut coerced_opts = strict_opts;
        coerced_opts.coerce_naive_utc = true;
        let coerced_rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &coerced_opts)
            .await
            .unwrap();
        assert_eq!(coerced_rep.outcome, ExitOutcome::Clean);
        assert_eq!(
            (coerced_rep.added, coerced_rep.removed, coerced_rep.modified),
            (0, 0, 0)
        );

        // 2. probe_pending overflow fallback + --max-diff + --sample 0 + --attribution exact
        // Budget = 9 MiB -> state_limit = 5.625 MiB -> usable above 4 MiB = 1.625 MiB -> max_rows = 52_940.
        // Build side has 40_000 rows (1.28 MiB), leaving ~4.3 MiB; probe has 150_000 unmatched rows (4.8 MiB),
        // forcing probe_pending to spill to probe_spill_writer while build remains in RAM!
        let ov_l = dir.path().join("ov_l.parquet");
        let ov_r = dir.path().join("ov_r.parquet");
        let ov_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let b_l = RecordBatch::try_new(
            Arc::clone(&ov_schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..40_000i64)),
                Arc::new(Int64Array::from_iter_values(0..40_000i64)),
            ],
        )
        .unwrap();
        let b_r = RecordBatch::try_new(
            ov_schema,
            vec![
                Arc::new(Int64Array::from_iter_values(40_000..190_000i64)),
                Arc::new(Int64Array::from_iter_values(40_000..190_000i64)),
            ],
        )
        .unwrap();
        write_parquet(&ov_l, &b_l);
        write_parquet(&ov_r, &b_r);

        let ov_src_l = open_source(ov_l.to_str().unwrap()).await.unwrap();
        let ov_src_r = open_source(ov_r.to_str().unwrap()).await.unwrap();

        let budget_9m = Arc::new(MemoryBudget::new(9 * 1024 * 1024));
        let mut ov_opts = DiffOptions::with_budget(Arc::clone(&budget_9m));
        ov_opts.key_columns = vec!["id".to_owned()];
        ov_opts.sample_limit = 0;
        ov_opts.max_diff = Some(MaxDiffThreshold::Count(200_000));
        let ov_rep = tier2_diff(Some(ov_src_l.as_ref()), ov_src_r.as_ref(), &ov_opts)
            .await
            .unwrap();
        assert_eq!(budget_9m.state_used(), 0);
        assert!(ov_rep.spill_triggered);
        assert_eq!(
            (ov_rep.added, ov_rep.removed, ov_rep.modified),
            (150_000, 40_000, 0)
        );
        assert!(ov_rep.samples.is_empty());
        assert_eq!(ov_rep.outcome, ExitOutcome::Clean);
        assert!(
            !ov_rep
                .findings
                .iter()
                .any(|f| f.rule_id == "diff.row_changes")
        );
    }

    #[tokio::test]
    async fn tier2_diff_probe_pending_exact_8mib_spill_headroom() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("build_32510.parquet");
        let right_path = dir.path().join("probe_135000.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let build_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..32_510i64)),
                Arc::new(Int64Array::from_iter_values(0..32_510i64)),
            ],
        )
        .unwrap();
        let probe_batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from_iter_values(100_000..235_000i64)),
                Arc::new(Int64Array::from_iter_values(100_000..235_000i64)),
            ],
        )
        .unwrap();
        write_parquet(&left_path, &build_batch);
        write_parquet(&right_path, &probe_batch);

        let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

        let budget_8m = Arc::new(MemoryBudget::new(8 * 1024 * 1024));
        let mut opts = DiffOptions::with_budget(Arc::clone(&budget_8m));
        opts.key_columns = vec!["id".to_owned()];
        opts.sample_limit = 0;

        let rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &opts)
            .await
            .unwrap();
        assert!(rep.spill_triggered);
        assert_eq!((rep.added, rep.removed, rep.modified), (135_000, 32_510, 0));
        assert_eq!(budget_8m.state_used(), 0);
    }

    #[tokio::test]
    async fn gate_ducklake_row_id_on_non_ducklake_source() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("l.parquet");
        let right_path = dir.path().join("r.parquet");
        let snap_path = dir.path().join("l.snap");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
            ],
        )
        .unwrap();
        write_parquet(&left_path, &batch);
        write_parquet(&right_path, &batch);

        let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

        let mut snap_opts = SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::default()));
        snap_opts.key_columns = vec!["id".to_owned()];
        write_snapshot(left_src.as_ref(), &snap_opts).await.unwrap();

        // Explicit --key _ducklake_row_id on plain Parquet sources must fail contract validation
        // because synthetic _ducklake_row_id is gated on supports_row_id_key.
        let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.key_columns = vec![DUCKLAKE_ROW_ID_COL.to_owned()];
        let err = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &opts)
            .await
            .unwrap_err();
        assert!(
            matches!(&err, LakeDiffError::SchemaIncompatible(msg) if msg.contains("is missing from left or right schema")),
            "unexpected error: {err:?}"
        );

        let mut snap_diff_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        snap_diff_opts.key_columns = vec![DUCKLAKE_ROW_ID_COL.to_owned()];
        snap_diff_opts.against_snap = Some(snap_path);
        let snap_err = tier2_diff(None, right_src.as_ref(), &snap_diff_opts)
            .await
            .unwrap_err();
        assert!(matches!(snap_err, LakeDiffError::InvalidContract(_)));
    }

    #[tokio::test]
    async fn tier2_diff_exact_attribution_spills_accurately() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("left.parquet");
        let right_path = dir.path().join("right.parquet");

        let n = 70_000_i64;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("c1", DataType::Int64, false),
            Field::new("c2", DataType::Int64, false),
        ]));

        let ids: Vec<i64> = (0..n).collect();
        let c1_l: Vec<i64> = (0..n).collect();
        let c2_l: Vec<i64> = (0..n).map(|i| i * 2).collect();
        let left_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids.clone())),
                Arc::new(Int64Array::from(c1_l)),
                Arc::new(Int64Array::from(c2_l)),
            ],
        )
        .unwrap();

        // Modify 68,000 rows, far more than a 16 MiB budget lets the attribution sequence
        // buffer, so it spills sorted runs:
        // - c1 changed on [0..50_000) -> 50,000
        // - c2 changed on [38_000..68_000) -> 30,000
        // Union = [0..68_000) -> 68,000 modified rows total.
        let c1_r: Vec<i64> = (0..n).map(|i| if i < 50_000 { i + 1 } else { i }).collect();
        let c2_r: Vec<i64> = (0..n)
            .map(|i| {
                if (38_000..68_000).contains(&i) {
                    i * 2 + 1
                } else {
                    i * 2
                }
            })
            .collect();
        let right_batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(c1_r)),
                Arc::new(Int64Array::from(c2_r)),
            ],
        )
        .unwrap();

        write_parquet(&left_path, &left_batch);
        write_parquet(&right_path, &right_batch);

        let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

        let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::new(16 * 1024 * 1024)));
        opts.key_columns = vec!["id".to_owned()];
        opts.sample_limit = 0;
        opts.attribution_exact = true;
        let rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &opts)
            .await
            .unwrap();

        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 68_000));
        assert_eq!(rep.attribution_mode, AttributionMode::Exact);
        assert_eq!(rep.column_attribution.get("c1").copied(), Some(50_000));
        assert_eq!(rep.column_attribution.get("c2").copied(), Some(30_000));
    }

    #[tokio::test]
    async fn tier2_diff_strict_schema_mode_returns_tier0_finding_and_missing_key_errors() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("left.parquet");
        let right_extra_path = dir.path().join("right_extra.parquet");
        let snap_path = dir.path().join("left.snap");

        let left_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("v", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
            ],
        )
        .unwrap();
        let right_extra_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("v", DataType::Int64, false),
                Field::new("extra", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(Int64Array::from(vec![1, 2])),
            ],
        )
        .unwrap();
        write_parquet(&left_path, &left_batch);
        write_parquet(&right_extra_path, &right_extra_batch);

        let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right_src = open_source(right_extra_path.to_str().unwrap())
            .await
            .unwrap();

        let mut strict_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        strict_opts.key_columns = vec!["id".to_owned()];
        strict_opts.schema_mode = SchemaMode::Strict;
        let rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &strict_opts)
            .await
            .unwrap();
        assert_eq!(rep.outcome, ExitOutcome::Finding);
        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 0));
        assert_eq!(rep.schema_diff.added, vec!["extra".to_owned()]);
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "diff.schema_breaking" && f.severity == Severity::Error)
        );

        let mut missing_key_opts = strict_opts.clone();
        missing_key_opts.key_columns = vec!["missing_col".to_owned()];
        let missing_err = tier2_diff(
            Some(left_src.as_ref()),
            right_src.as_ref(),
            &missing_key_opts,
        )
        .await
        .unwrap_err();
        assert!(matches!(missing_err, LakeDiffError::SchemaIncompatible(_)));

        let mut snap_opts = SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::default()));
        snap_opts.key_columns = vec!["id".to_owned()];
        write_snapshot(left_src.as_ref(), &snap_opts).await.unwrap();

        let mut snap_strict_opts = strict_opts;
        snap_strict_opts.against_snap = Some(snap_path);
        let snap_rep = tier2_diff(None, right_src.as_ref(), &snap_strict_opts)
            .await
            .unwrap();
        assert_eq!(snap_rep.outcome, ExitOutcome::Finding);
        assert!(snap_rep.baseline_hash_only);
        assert_eq!(
            (snap_rep.added, snap_rep.removed, snap_rep.modified),
            (0, 0, 0)
        );
        assert!(
            snap_rep
                .findings
                .iter()
                .any(|f| f.rule_id == "diff.snap_schema_mismatch" && f.severity == Severity::Error)
        );
    }

    #[tokio::test]
    async fn regression_c2_c5_c6_c9_c10_tier2_guards_and_nested_samples() {
        use arrow_array::builder::{Int32Builder, ListBuilder, MapBuilder, StringBuilder};
        use arrow_array::types::{ArrowPrimitiveType, Float16Type};
        use arrow_array::{ArrayRef, Float16Array, Float32Array, StructArray};
        use arrow_schema::Fields;

        let dir = tempfile::tempdir().unwrap();

        // C2: Float16/Float32 vs Float64 with [-0.0, NaN, 1.5] as value and as --key
        type F16 = <Float16Type as ArrowPrimitiveType>::Native;
        let f16_l = dir.path().join("f16_l.parquet");
        let f64_r = dir.path().join("f64_r.parquet");
        let b_f16 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("k", DataType::Float32, false),
                Field::new("v", DataType::Float16, true),
            ])),
            vec![
                Arc::new(Float32Array::from(vec![1.5f32, -0.0f32])),
                Arc::new(Float16Array::from(vec![
                    Some(F16::from_f32(-0.0)),
                    Some(F16::NAN),
                ])),
            ],
        )
        .unwrap();
        let b_f64 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("k", DataType::Float64, false),
                Field::new("v", DataType::Float64, true),
            ])),
            vec![
                Arc::new(Float64Array::from(vec![1.5f64, 0.0f64])),
                Arc::new(Float64Array::from(vec![Some(0.0), Some(f64::NAN)])),
            ],
        )
        .unwrap();
        write_parquet(&f16_l, &b_f16);
        write_parquet(&f64_r, &b_f64);

        let src_f16 = open_source(f16_l.to_str().unwrap()).await.unwrap();
        let src_f64 = open_source(f64_r.to_str().unwrap()).await.unwrap();
        let mut f_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        f_opts.key_columns = vec!["k".to_owned()];
        let f_rep = tier2_diff(Some(src_f16.as_ref()), src_f64.as_ref(), &f_opts)
            .await
            .unwrap();
        assert_eq!(f_rep.outcome, ExitOutcome::Clean);
        assert_eq!((f_rep.added, f_rep.removed, f_rep.modified), (0, 0, 0));
        assert!(f_rep.canonicalized_float_count >= 3);

        // Narrowing Float64 -> Float16 value column under --strict triggers ExitOutcome::Error
        let f64_val_l = dir.path().join("f64_val_l.parquet");
        let f32_val_r = dir.path().join("f32_val_r.parquet");
        write_parquet(
            &f64_val_l,
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("v", DataType::Float64, false),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Float64Array::from(vec![1.0, 2.0])),
                ],
            )
            .unwrap(),
        );
        write_parquet(
            &f32_val_r,
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("v", DataType::Float32, false),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Float32Array::from(vec![1.0, 2.0])),
                ],
            )
            .unwrap(),
        );
        let src_f64_val = open_source(f64_val_l.to_str().unwrap()).await.unwrap();
        let src_f32_val = open_source(f32_val_r.to_str().unwrap()).await.unwrap();
        let mut f_narrow_strict = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        f_narrow_strict.key_columns = vec!["id".to_owned()];
        f_narrow_strict.strict = true;
        let f_narrow_rep = tier2_diff(
            Some(src_f64_val.as_ref()),
            src_f32_val.as_ref(),
            &f_narrow_strict,
        )
        .await
        .unwrap();
        assert_eq!(f_narrow_rep.outcome, ExitOutcome::Error);

        // C5: Colliding `--rename b=a` rejected on both live diff and diff --against .snap
        let l_c5 = dir.path().join("l_c5.parquet");
        let r_c5 = dir.path().join("r_c5.parquet");
        let s_c5 = dir.path().join("s_c5.snap");
        write_parquet(
            &l_c5,
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("a", DataType::Int64, false),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Int64Array::from(vec![10, 20])),
                ],
            )
            .unwrap(),
        );
        write_parquet(
            &r_c5,
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("a", DataType::Int64, false),
                    Field::new("b", DataType::Int64, false),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Int64Array::from(vec![10, 20])),
                    Arc::new(Int64Array::from(vec![99, 99])),
                ],
            )
            .unwrap(),
        );
        let src_lc5 = open_source(l_c5.to_str().unwrap()).await.unwrap();
        let src_rc5 = open_source(r_c5.to_str().unwrap()).await.unwrap();
        let mut snap_opts_c5 = SnapshotOptions::new(&s_c5, Arc::new(MemoryBudget::default()));
        snap_opts_c5.key_columns = vec!["id".to_owned()];
        write_snapshot(src_lc5.as_ref(), &snap_opts_c5)
            .await
            .unwrap();

        let mut c5_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        c5_opts.key_columns = vec!["id".to_owned()];
        c5_opts.renames.insert("b".to_owned(), "a".to_owned());
        let live_c5_err = tier2_diff(Some(src_lc5.as_ref()), src_rc5.as_ref(), &c5_opts)
            .await
            .unwrap_err();
        assert!(matches!(live_c5_err, LakeDiffError::InvalidContract(_)));

        let mut c5_snap_opts = c5_opts.clone();
        c5_snap_opts.against_snap = Some(s_c5.clone());
        let snap_c5_err = tier2_diff(None, src_rc5.as_ref(), &c5_snap_opts)
            .await
            .unwrap_err();
        assert!(matches!(snap_c5_err, LakeDiffError::InvalidContract(_)));

        // C9: `--against .snap` + `--schema-mode intersect` rejects schema mismatch cleanly
        let mut c9_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        c9_opts.key_columns = vec!["id".to_owned()];
        c9_opts.schema_mode = SchemaMode::Intersect;
        c9_opts.against_snap = Some(s_c5.clone());
        let c9_err = tier2_diff(None, src_rc5.as_ref(), &c9_opts)
            .await
            .unwrap_err();
        assert!(matches!(c9_err, LakeDiffError::Unsupported(_)));

        // When `--ignore-columns b` makes schemas match, `--against .snap --schema-mode intersect` succeeds
        c9_opts.ignore_columns = vec!["b".to_owned()];
        let c9_ok = tier2_diff(None, src_rc5.as_ref(), &c9_opts).await.unwrap();
        assert_eq!(c9_ok.outcome, ExitOutcome::Clean);

        // C6: Single-side missing `--key` with incompatible value col or strict mode -> Err(SchemaIncompatible)
        let l_c6 = dir.path().join("l_c6.parquet");
        let r_c6 = dir.path().join("r_c6.parquet");
        write_parquet(
            &l_c6,
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("k_only_left", DataType::Int64, false),
                    Field::new("v", DataType::Int64, false),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    Arc::new(Int64Array::from(vec![10])),
                    Arc::new(Int64Array::from(vec![100])),
                ],
            )
            .unwrap(),
        );
        write_parquet(
            &r_c6,
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("v", DataType::Utf8, false),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    Arc::new(StringArray::from(vec!["100"])),
                ],
            )
            .unwrap(),
        );
        let src_lc6 = open_source(l_c6.to_str().unwrap()).await.unwrap();
        let src_rc6 = open_source(r_c6.to_str().unwrap()).await.unwrap();
        let mut c6_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        c6_opts.key_columns = vec!["k_only_left".to_owned()];
        assert!(matches!(
            tier2_diff(Some(src_lc6.as_ref()), src_rc6.as_ref(), &c6_opts)
                .await
                .unwrap_err(),
            LakeDiffError::SchemaIncompatible(_)
        ));
        c6_opts.schema_mode = SchemaMode::Strict;
        assert!(matches!(
            tier2_diff(Some(src_lc6.as_ref()), src_rc6.as_ref(), &c6_opts)
                .await
                .unwrap_err(),
            LakeDiffError::SchemaIncompatible(_)
        ));

        // C6 constraint: PARQUET:field_id-renamed PK (`id` <-> `user_id`) still works!
        let mut fid1_l = HashMap::new();
        fid1_l.insert("PARQUET:field_id".to_owned(), "1".to_owned());
        let mut fid2_l = HashMap::new();
        fid2_l.insert("PARQUET:field_id".to_owned(), "2".to_owned());
        let l_fid = dir.path().join("l_fid.parquet");
        let r_fid = dir.path().join("r_fid.parquet");
        write_parquet(
            &l_fid,
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false).with_metadata(fid1_l.clone()),
                    Field::new("v", DataType::Int64, false).with_metadata(fid2_l.clone()),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    Arc::new(Int64Array::from(vec![10])),
                ],
            )
            .unwrap(),
        );
        write_parquet(
            &r_fid,
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("user_id", DataType::Int64, false).with_metadata(fid1_l),
                    Field::new("v", DataType::Int64, false).with_metadata(fid2_l),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    Arc::new(Int64Array::from(vec![20])),
                ],
            )
            .unwrap(),
        );
        let src_lfid = open_source(l_fid.to_str().unwrap()).await.unwrap();
        let src_rfid = open_source(r_fid.to_str().unwrap()).await.unwrap();
        let mut fid_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        fid_opts.key_columns = vec!["id".to_owned()];
        let fid_rep = tier2_diff(Some(src_lfid.as_ref()), src_rfid.as_ref(), &fid_opts)
            .await
            .unwrap();
        assert_eq!(
            (fid_rep.added, fid_rep.removed, fid_rep.modified),
            (0, 0, 1)
        );

        // C10: Concrete nested List/Struct/Map values in diff samples
        let make_nested = |list_vals: &[i32], struct_a: i64, map_val: i32| -> RecordBatch {
            let mut lb = ListBuilder::new(Int32Builder::new());
            for &x in list_vals {
                lb.values().append_value(x);
            }
            lb.append(true);
            let list_arr: ArrayRef = Arc::new(lb.finish());

            let st_arr: ArrayRef = Arc::new(StructArray::new(
                Fields::from(vec![Field::new("a", DataType::Int64, false)]),
                vec![Arc::new(Int64Array::from(vec![struct_a])) as ArrayRef],
                None,
            ));

            let mut mb = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
            mb.keys().append_value("k");
            mb.values().append_value(map_val);
            mb.append(true).unwrap();
            let map_arr: ArrayRef = Arc::new(mb.finish());

            RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("tags", list_arr.data_type().clone(), false),
                    Field::new("meta", st_arr.data_type().clone(), false),
                    Field::new("attrs", map_arr.data_type().clone(), false),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    list_arr,
                    st_arr,
                    map_arr,
                ],
            )
            .unwrap()
        };

        let nl = dir.path().join("nested_l.parquet");
        let nr = dir.path().join("nested_r.parquet");
        write_parquet(&nl, &make_nested(&[1, 2], 1, 10));
        write_parquet(&nr, &make_nested(&[1, 3], 2, 20));
        let src_nl = open_source(nl.to_str().unwrap()).await.unwrap();
        let src_nr = open_source(nr.to_str().unwrap()).await.unwrap();
        let mut n_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        n_opts.key_columns = vec!["id".to_owned()];
        let n_rep = tier2_diff(Some(src_nl.as_ref()), src_nr.as_ref(), &n_opts)
            .await
            .unwrap();
        assert_eq!(n_rep.modified, 1);
        let ch = &n_rep.samples[0].changed_columns;
        assert_eq!(ch["tags"], ("[1, 2]".to_owned(), "[1, 3]".to_owned()));
        assert_eq!(ch["meta"], ("{a: 1}".to_owned(), "{a: 2}".to_owned()));
        assert_eq!(ch["attrs"], ("{k: 10}".to_owned(), "{k: 20}".to_owned()));
    }

    #[tokio::test]
    async fn tier2_diff_multibyte_utf8_nested_truncation_no_panic() {
        use arrow_array::builder::{ListBuilder, MapBuilder, StringBuilder};
        use arrow_array::{ArrayRef, StructArray};
        use arrow_schema::Fields;

        let dir = tempfile::tempdir().unwrap();
        let make_batch = |last_elem: &str, ch: &str| -> RecordBatch {
            let mut lb = ListBuilder::new(StringBuilder::new());
            let repeated = "é".repeat(26);
            for _ in 0..9 {
                lb.values().append_value(&repeated);
            }
            lb.values().append_value(last_elem);
            lb.append(true);
            let list_arr: ArrayRef = Arc::new(lb.finish());

            let s_val = ch.repeat(100);
            let st_arr: ArrayRef = Arc::new(StructArray::new(
                Fields::from(vec![
                    Field::new("a", DataType::Utf8, false),
                    Field::new("b", DataType::Utf8, false),
                ]),
                vec![
                    Arc::new(StringArray::from(vec![s_val.as_str()])) as ArrayRef,
                    Arc::new(StringArray::from(vec![s_val.as_str()])) as ArrayRef,
                ],
                None,
            ));

            let mut mb = MapBuilder::new(None, StringBuilder::new(), StringBuilder::new());
            for idx in 0..6 {
                mb.keys().append_value(format!("k{idx}_{ch}"));
                mb.values().append_value(ch.repeat(30));
            }
            mb.append(true).unwrap();
            let map_arr: ArrayRef = Arc::new(mb.finish());

            RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("items", list_arr.data_type().clone(), false),
                    Field::new("meta", st_arr.data_type().clone(), false),
                    Field::new("attrs", map_arr.data_type().clone(), false),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    list_arr,
                    st_arr,
                    map_arr,
                ],
            )
            .unwrap()
        };

        let left_path = dir.path().join("utf8_l.parquet");
        let right_path = dir.path().join("utf8_r.parquet");
        write_parquet(&left_path, &make_batch(&"é".repeat(26), "中"));
        write_parquet(&right_path, &make_batch(&"á".repeat(26), "🚀"));

        let src_l = open_source(left_path.to_str().unwrap()).await.unwrap();
        let src_r = open_source(right_path.to_str().unwrap()).await.unwrap();
        let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.key_columns = vec!["id".to_owned()];

        let rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 1));
        assert_eq!(rep.samples.len(), 1);
        let ch = &rep.samples[0].changed_columns;
        assert!(ch["items"].0.ends_with(", ...]"));
        assert!(ch["items"].1.ends_with(", ...]"));
        assert!(ch["meta"].0.ends_with(", ...}"));
        assert!(ch["meta"].1.ends_with(", ...}"));
        assert!(ch["attrs"].0.ends_with(", ...}"));
        assert!(ch["attrs"].1.ends_with(", ...}"));
    }

    #[test]
    fn parallel_hash_workers_caps_wide_rows_to_one() {
        let budget = MemoryBudget::default();
        assert_eq!(parallel_hash_workers(&budget, 4096), 1);
        assert_eq!(parallel_hash_workers(&budget, 65536), 1);
        assert!(parallel_hash_workers(&budget, 128) >= 1);
    }

    #[tokio::test]
    async fn tier2_diff_populates_column_attribution_details_and_segment_attribution() {
        let dir = tempfile::tempdir().unwrap();
        let n = 40i64;
        let ids: Vec<i64> = (0..n).collect();
        let regions: Vec<&str> = (0..n)
            .map(|i| if i < 20 { "us-east" } else { "eu-west" })
            .collect();
        let left_vals: Vec<Option<i64>> = (0..n)
            .map(|i| if i == 0 { None } else { Some(100) })
            .collect();
        let right_vals: Vec<Option<i64>> = (0..n)
            .map(|i| if i < 20 { Some(120) } else { Some(100) })
            .collect();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("region", DataType::Utf8, false),
            Field::new("amount", DataType::Int64, true),
        ]));
        let l_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids.clone())),
                Arc::new(StringArray::from(regions.clone())),
                Arc::new(Int64Array::from(left_vals)),
            ],
        )
        .unwrap();
        let r_batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(regions)),
                Arc::new(Int64Array::from(right_vals)),
            ],
        )
        .unwrap();

        let l_path = dir.path().join("left_seg.parquet");
        let r_path = dir.path().join("right_seg.parquet");
        write_parquet(&l_path, &l_batch);
        write_parquet(&r_path, &r_batch);

        let src_l = open_source(l_path.to_str().unwrap()).await.unwrap();
        let src_r = open_source(r_path.to_str().unwrap()).await.unwrap();
        let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.key_columns = vec!["id".to_owned()];

        let rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 20));
        assert_eq!(rep.column_attribution_details.len(), 1);
        let det = &rep.column_attribution_details[0];
        assert_eq!(det.column, "amount");
        assert_eq!(det.modified_count, 20);
        assert_eq!(det.null_to_val, 1);
        assert_eq!(det.val_to_null, 0);
        assert_eq!(det.mean_delta, Some(20.0));
        assert_eq!(det.max_abs_delta, Some(20.0));

        assert!(!rep.segment_attribution.is_empty());
        let region_seg = rep
            .segment_attribution
            .iter()
            .find(|s| s.column == "region")
            .expect("region segment attribution present");
        assert_eq!(region_seg.kind, SampleKind::Modified);
        assert_eq!(region_seg.value, "us-east");
        assert_eq!(region_seg.segment_count, 20);
        assert!(region_seg.lift >= 1.5);
        assert!(region_seg.js_surprise > 0.0);
    }

    fn write_parquet_rgs(path: &Path, batches: &[RecordBatch]) {
        use parquet::file::properties::{EnabledStatistics, WriterProperties};
        let file = File::create(path).unwrap();
        let props = WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build();
        let mut writer = ArrowWriter::try_new(file, batches[0].schema(), Some(props)).unwrap();
        for batch in batches {
            writer.write(batch).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();
    }

    struct MockIdentitySource {
        inner: Box<dyn LakeSource>,
        override_identities: Vec<FileContentIdentity>,
    }

    impl LakeSource for MockIdentitySource {
        fn uri_display(&self) -> &str {
            self.inner.uri_display()
        }

        fn snapshot_meta(
            &self,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<TableSnapshotMeta>> + Send + '_>,
        > {
            self.inner.snapshot_meta()
        }

        fn open_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>> {
            self.inner.open_scan(opts)
        }

        fn open_indexed_scan(
            &self,
            opts: ScanOptions,
        ) -> Result<mpsc::Receiver<Result<lakediff_source::IndexedBatch>>> {
            self.inner.open_indexed_scan(opts)
        }

        fn open_hashed_scan(
            &self,
            opts: ScanOptions,
            hash_plan: Arc<CompiledHashPlan>,
        ) -> Result<mpsc::Receiver<Result<HashedBatchChunk>>> {
            self.inner.open_hashed_scan(opts, hash_plan)
        }

        fn hydrate_rows(
            &self,
            requests: &[HydrationRequest],
            projected_columns: &[String],
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>,
        > {
            self.inner.hydrate_rows(requests, projected_columns)
        }

        fn hydrate_rows_with_budget(
            &self,
            requests: &[HydrationRequest],
            projected_columns: &[String],
            budget: &MemoryBudget,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>,
        > {
            self.inner
                .hydrate_rows_with_budget(requests, projected_columns, budget)
        }

        fn hydrate_columns_cached(
            &self,
            requests: &[HydrationRequest],
            projected_columns: &[String],
            budget: &MemoryBudget,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>,
        > {
            self.inner
                .hydrate_columns_cached(requests, projected_columns, budget)
        }

        fn scan_footprint(
            &self,
            projected_columns: Option<&[String]>,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<TableScanFootprint>> + Send + '_>,
        > {
            self.inner.scan_footprint(projected_columns)
        }

        fn file_identity_metadata(
            &self,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<Vec<FileContentIdentity>>> + Send + '_>,
        > {
            let idents = self.override_identities.clone();
            Box::pin(async move { Ok(idents) })
        }

        fn row_group_chunk_hashes(
            &self,
            file_idx: u32,
            rg_indices: &[usize],
            aligned_root_cols: &[String],
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<Vec<ChunkHashOutcome>>> + Send + '_>,
        > {
            self.inner
                .row_group_chunk_hashes(file_idx, rg_indices, aligned_root_cols)
        }

        fn exact_key_bounds(
            &self,
            key_column: &str,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<Vec<Vec<RowGroupKeyBounds>>>> + Send + '_>,
        > {
            self.inner.exact_key_bounds(key_column)
        }
    }

    #[tokio::test]
    async fn gate2_rg_chunk_pruning_ignored_col_and_disable_seam() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("l_rgs.parquet");
        let right_path = dir.path().join("r_rgs.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
            Field::new("ignored_ts", DataType::Int64, false),
        ]));
        let make_rg = |ids: std::ops::Range<i64>, val_offset: i64, ts_offset: i64| {
            let id_vec: Vec<i64> = ids.collect();
            let val_vec: Vec<i64> = id_vec.iter().map(|i| i + val_offset).collect();
            let ts_vec: Vec<i64> = id_vec.iter().map(|i| i + ts_offset).collect();
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(id_vec)),
                    Arc::new(Int64Array::from(val_vec)),
                    Arc::new(Int64Array::from(ts_vec)),
                ],
            )
            .unwrap()
        };

        // RG0 [0..50) identical on projected cols (id, val), different ignored_ts!
        // RG1 [50..100) modified val on Right!
        // RG2 [100..150) identical on all cols!
        write_parquet_rgs(
            &left_path,
            &[
                make_rg(0..50, 0, 0),
                make_rg(50..100, 0, 0),
                make_rg(100..150, 0, 0),
            ],
        );
        write_parquet_rgs(
            &right_path,
            &[
                make_rg(0..50, 0, 999),
                make_rg(50..100, 1, 0),
                make_rg(100..150, 0, 0),
            ],
        );

        let src_l = open_source(left_path.to_str().unwrap()).await.unwrap();
        let src_r = open_source(right_path.to_str().unwrap()).await.unwrap();

        let mut pruned_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        pruned_opts.key_columns = vec!["id".to_owned()];
        pruned_opts.ignore_columns = vec!["ignored_ts".to_owned()];
        let pruned_rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &pruned_opts)
            .await
            .unwrap();
        assert_eq!(pruned_rep.pruned_row_groups, 2);
        assert_eq!(pruned_rep.pruned_rows, 100);
        assert_eq!(
            (pruned_rep.added, pruned_rep.removed, pruned_rep.modified),
            (0, 0, 50)
        );
        assert_eq!(pruned_rep.scan_path, "path_a");

        let mut unpruned_opts = pruned_opts;
        unpruned_opts.disable_content_pruning = true;
        let unpruned_rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &unpruned_opts)
            .await
            .unwrap();
        assert_eq!(unpruned_rep.pruned_files, 0);
        assert_eq!(unpruned_rep.pruned_row_groups, 0);
        assert_eq!(
            (
                unpruned_rep.added,
                unpruned_rep.removed,
                unpruned_rep.modified
            ),
            (0, 0, 50)
        );
        assert_eq!(
            pruned_rep.column_attribution_details,
            unpruned_rep.column_attribution_details
        );
    }

    #[tokio::test]
    async fn gate3_fixpoint_cascade_and_dup_pk_unpruning_across_on_dup() {
        let dir = tempfile::tempdir().unwrap();
        let l_dir = dir.path().join("left");
        let r_dir = dir.path().join("right");
        std::fs::create_dir_all(&l_dir).unwrap();
        std::fs::create_dir_all(&r_dir).unwrap();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let make_b = |ids: Vec<i64>, vals: Vec<i64>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Int64Array::from(vals)),
                ],
            )
            .unwrap()
        };

        // p0: duplicate id=5 inside an identical file (1..10). Must be un-pruned by Gate 3 Step 2!
        // p1: disjoint (100..110), unique -> stays pruned!
        // p2: (5..20) overlaps p0 once p0 is un-pruned, OR test cascade via overlapping unskipped p3!
        write_parquet(
            &l_dir.join("p0.parquet"),
            &make_b(vec![1, 5, 5, 10], vec![10, 50, 50, 100]),
        );
        write_parquet(
            &r_dir.join("p0.parquet"),
            &make_b(vec![1, 5, 5, 10], vec![10, 50, 50, 100]),
        );

        write_parquet(
            &l_dir.join("p1.parquet"),
            &make_b(vec![100, 101], vec![1, 2]),
        );
        write_parquet(
            &r_dir.join("p1.parquet"),
            &make_b(vec![100, 101], vec![1, 2]),
        );

        write_parquet(&l_dir.join("p2.parquet"), &make_b(vec![8, 12], vec![8, 12]));
        write_parquet(&r_dir.join("p2.parquet"), &make_b(vec![8, 12], vec![8, 12]));

        let src_l = open_source(l_dir.to_str().unwrap()).await.unwrap();
        let src_r = open_source(r_dir.to_str().unwrap()).await.unwrap();

        // --on-dup Error must fail with duplicate PK (p0 un-pruned in Gate 3 Step 2, p2 un-pruned in Step 3 fixpoint, p1 stays pruned)
        let mut err_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        err_opts.key_columns = vec!["id".to_owned()];
        err_opts.on_dup = OnDupPolicy::Error;
        let err = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &err_opts)
            .await
            .unwrap_err();
        assert!(matches!(err, LakeDiffError::InvalidContract(_)));

        // --on-dup Warn reports exact duplicate_pk_count == 2 while keeping disjoint p1 pruned
        let mut warn_opts = err_opts.clone();
        warn_opts.on_dup = OnDupPolicy::Warn;
        let warn_rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &warn_opts)
            .await
            .unwrap();
        assert_eq!(warn_rep.duplicate_pk_count, 2);
        assert_eq!(warn_rep.pruned_row_groups + warn_rep.pruned_files, 1);
        assert_eq!(warn_rep.pruned_rows, 2);
        assert_eq!(
            (warn_rep.added, warn_rep.removed, warn_rep.modified),
            (0, 0, 0)
        );

        // --on-dup Match also reports duplicate_pk_count == 2
        let mut match_opts = err_opts;
        match_opts.on_dup = OnDupPolicy::Match;
        let match_rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &match_opts)
            .await
            .unwrap();
        assert_eq!(match_rep.duplicate_pk_count, 2);
    }

    #[tokio::test]
    async fn per_side_duplicate_pk_counts_warn_and_match() {
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let make_b = |ids: Vec<i64>, vals: Vec<i64>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Int64Array::from(vals)),
                ],
            )
            .unwrap()
        };

        let uniq_p = dir.path().join("uniq.parquet");
        let left_dup_p = dir.path().join("left_dup.parquet");
        let right_dup_p = dir.path().join("right_dup.parquet");

        write_parquet(&uniq_p, &make_b(vec![1, 2], vec![10, 20]));
        write_parquet(&left_dup_p, &make_b(vec![1, 1, 2], vec![10, 10, 20]));
        write_parquet(
            &right_dup_p,
            &make_b(vec![1, 2, 2, 2], vec![10, 20, 20, 20]),
        );

        let src_uniq = open_source(uniq_p.to_str().unwrap()).await.unwrap();
        let src_left_dup = open_source(left_dup_p.to_str().unwrap()).await.unwrap();
        let src_right_dup = open_source(right_dup_p.to_str().unwrap()).await.unwrap();

        for policy in [OnDupPolicy::Warn, OnDupPolicy::Match] {
            let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
            opts.key_columns = vec!["id".to_owned()];
            opts.on_dup = policy;

            // Left-only duplicates: left=1, right=0, total=1
            let left_only = tier2_diff(Some(src_left_dup.as_ref()), src_uniq.as_ref(), &opts)
                .await
                .unwrap();
            assert_eq!(left_only.left_duplicate_pk_count, 1);
            assert_eq!(left_only.right_duplicate_pk_count, 0);
            assert_eq!(
                left_only.duplicate_pk_count,
                left_only.left_duplicate_pk_count
            );

            // Right-only duplicates: left=0, right=2, total=2
            let right_only = tier2_diff(Some(src_uniq.as_ref()), src_right_dup.as_ref(), &opts)
                .await
                .unwrap();
            assert_eq!(right_only.left_duplicate_pk_count, 0);
            assert_eq!(right_only.right_duplicate_pk_count, 2);
            assert_eq!(
                right_only.duplicate_pk_count,
                right_only.right_duplicate_pk_count
            );

            // Both-side duplicates: left=1, right=2, total=3
            let both = tier2_diff(Some(src_left_dup.as_ref()), src_right_dup.as_ref(), &opts)
                .await
                .unwrap();
            assert_eq!(both.left_duplicate_pk_count, 1);
            assert_eq!(both.right_duplicate_pk_count, 2);
            assert_eq!(
                both.duplicate_pk_count,
                both.left_duplicate_pk_count + both.right_duplicate_pk_count
            );
        }
    }

    #[tokio::test]
    async fn gate1_etag_store_kind_filtering_and_float_pk_exclusion() {
        let dir = tempfile::tempdir().unwrap();
        let p_l = dir.path().join("l.parquet");
        let p_r = dir.path().join("r.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![10, 20, 30])),
            ],
        )
        .unwrap();
        write_parquet(&p_l, &batch);
        write_parquet(&p_r, &batch);

        let file_size = std::fs::metadata(&p_l).unwrap().len();
        let make_ident = |kind: StoreKind, etag: &str, strong: bool, ver: Option<&str>| {
            vec![FileContentIdentity {
                file_idx: 0,
                path: "data/part-0.parquet".to_owned(),
                file_size_bytes: Some(file_size),
                store_kind: Some(kind),
                e_tag: Some(etag.to_owned()),
                is_strong_md5_etag: strong,
                version: ver.map(str::to_owned),
                local_dev_ino: None,
                mtime_ns: None,
                hive_partitions: Vec::new(),
            }]
        };

        // S3 with matching strong 32-hex ETag -> Gate 1 prunes!
        let s3_l = MockIdentitySource {
            inner: open_source(p_l.to_str().unwrap()).await.unwrap(),
            override_identities: make_ident(
                StoreKind::S3,
                "\"0123456789ABCDEF0123456789ABCDEF\"",
                true,
                Some("v1"),
            ),
        };
        let s3_r = MockIdentitySource {
            inner: open_source(p_r.to_str().unwrap()).await.unwrap(),
            override_identities: make_ident(
                StoreKind::S3,
                "0123456789abcdef0123456789abcdef",
                true,
                Some("v1"),
            ),
        };
        let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.key_columns = vec!["id".to_owned()];
        let s3_rep = tier2_diff(Some(&s3_l), &s3_r, &opts).await.unwrap();
        assert_eq!(s3_rep.pruned_files, 1);
        assert_eq!(s3_rep.pruned_rows, 3);

        // Azure with identical ETag -> Gate 1 rejects (falls through to Gate 2 chunk hash; test weak/diff size or Azure + float PK)!
        let fp_l = dir.path().join("fp_l.parquet");
        let fp_r = dir.path().join("fp_r.parquet");
        let fp_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Float64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let fp_batch = RecordBatch::try_new(
            fp_schema,
            vec![
                Arc::new(Float64Array::from(vec![-0.0, 1.0])),
                Arc::new(Int64Array::from(vec![10, 20])),
            ],
        )
        .unwrap();
        write_parquet(&fp_l, &fp_batch);
        write_parquet(&fp_r, &fp_batch);
        let fp_src_l = open_source(fp_l.to_str().unwrap()).await.unwrap();
        let fp_src_r = open_source(fp_r.to_str().unwrap()).await.unwrap();
        let fp_rep = tier2_diff(Some(fp_src_l.as_ref()), fp_src_r.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!(fp_rep.pruned_files, 0);
        assert_eq!(fp_rep.pruned_row_groups, 0);
    }

    #[tokio::test]
    async fn path_b_and_one_col_phase2_equivalence() {
        let dir = tempfile::tempdir().unwrap();
        let p_l = dir.path().join("wide_l.parquet");
        let p_r = dir.path().join("wide_r.parquet");

        // 20 columns across 4 RGs so projected_cols >= 16 triggers 1-col Phase-2 under 1 MiB budget
        let mut fields = vec![Field::new("id", DataType::Int64, false)];
        for c in 0..19 {
            fields.push(Field::new(format!("c{c:02}"), DataType::Utf8, false));
        }
        let schema = Arc::new(Schema::new(fields));

        let make_rg = |start: i64, count: i64, mutate_c0: bool| {
            let mut cols: Vec<arrow_array::ArrayRef> =
                vec![Arc::new(Int64Array::from_iter_values(start..start + count))];
            for c in 0..19 {
                let vals: Vec<String> = (start..start + count)
                    .map(|i| {
                        if c == 0 && mutate_c0 && i % 2 == 0 {
                            format!("mut_{i:04}_pad_xxxxxxxxxxxxxxxxxxxx")
                        } else {
                            format!("val_{c}_{i:04}_pad_xxxxxxxxxxxxxxxxxxxx")
                        }
                    })
                    .collect();
                cols.push(Arc::new(StringArray::from(vals)));
            }
            RecordBatch::try_new(Arc::clone(&schema), cols).unwrap()
        };

        let l_rgs: Vec<RecordBatch> = (0..4).map(|rg| make_rg(rg * 25, 25, false)).collect();
        let r_rgs: Vec<RecordBatch> = (0..4).map(|rg| make_rg(rg * 25, 25, true)).collect();
        write_parquet_rgs(&p_l, &l_rgs);
        write_parquet_rgs(&p_r, &r_rgs);

        let src_l = open_source(p_l.to_str().unwrap()).await.unwrap();
        let src_r = open_source(p_r.to_str().unwrap()).await.unwrap();

        let mut opts_a = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_a.key_columns = vec!["id".to_owned()];
        opts_a.test_force_path = ScanPathOverride::ForceNormal;
        let rep_a = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts_a)
            .await
            .unwrap();
        assert_eq!(rep_a.scan_path, "path_a");

        let mut opts_b = DiffOptions::with_budget(Arc::new(MemoryBudget::new(1024 * 1024)));
        opts_b.key_columns = vec!["id".to_owned()];
        opts_b.test_force_path = ScanPathOverride::ForceOneCol;
        opts_b.test_max_window_rows = Some(16);
        let rep_b = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts_b)
            .await
            .unwrap();
        assert_eq!(rep_b.scan_path, "path_b");
        assert_eq!(
            (rep_a.added, rep_a.removed, rep_a.modified),
            (rep_b.added, rep_b.removed, rep_b.modified)
        );
        assert_eq!(
            rep_a.column_attribution_details,
            rep_b.column_attribution_details
        );
        assert_eq!(rep_a.samples.len(), rep_b.samples.len());
        assert_eq!(
            rep_a.samples[0].changed_columns,
            rep_b.samples[0].changed_columns
        );
    }

    #[tokio::test]
    async fn gate2_prefilter_skips_chunk_hashes_on_compressed_size_mismatch() {
        struct ChunkHashRecordingSource {
            inner: Box<dyn LakeSource>,
            hashed_rgs: std::sync::Mutex<Vec<usize>>,
        }

        impl LakeSource for ChunkHashRecordingSource {
            fn uri_display(&self) -> &str {
                self.inner.uri_display()
            }
            fn snapshot_meta(
                &self,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<TableSnapshotMeta>> + Send + '_>,
            > {
                self.inner.snapshot_meta()
            }
            fn open_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>> {
                self.inner.open_scan(opts)
            }
            fn open_indexed_scan(
                &self,
                opts: ScanOptions,
            ) -> Result<mpsc::Receiver<Result<lakediff_source::IndexedBatch>>> {
                self.inner.open_indexed_scan(opts)
            }
            fn open_hashed_scan(
                &self,
                opts: ScanOptions,
                hash_plan: Arc<CompiledHashPlan>,
            ) -> Result<mpsc::Receiver<Result<HashedBatchChunk>>> {
                self.inner.open_hashed_scan(opts, hash_plan)
            }
            fn hydrate_rows(
                &self,
                requests: &[HydrationRequest],
                projected_columns: &[String],
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>,
            > {
                self.inner.hydrate_rows(requests, projected_columns)
            }
            fn hydrate_rows_with_budget(
                &self,
                requests: &[HydrationRequest],
                projected_columns: &[String],
                budget: &MemoryBudget,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>,
            > {
                self.inner
                    .hydrate_rows_with_budget(requests, projected_columns, budget)
            }
            fn hydrate_columns_cached(
                &self,
                requests: &[HydrationRequest],
                projected_columns: &[String],
                budget: &MemoryBudget,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>,
            > {
                self.inner
                    .hydrate_columns_cached(requests, projected_columns, budget)
            }
            fn scan_footprint(
                &self,
                projected_columns: Option<&[String]>,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<TableScanFootprint>> + Send + '_>,
            > {
                self.inner.scan_footprint(projected_columns)
            }
            fn file_identity_metadata(
                &self,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<Vec<FileContentIdentity>>> + Send + '_>,
            > {
                self.inner.file_identity_metadata()
            }
            fn row_group_chunk_hashes(
                &self,
                file_idx: u32,
                rg_indices: &[usize],
                aligned_root_cols: &[String],
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<Vec<ChunkHashOutcome>>> + Send + '_>,
            > {
                self.hashed_rgs
                    .lock()
                    .unwrap()
                    .extend_from_slice(rg_indices);
                self.inner
                    .row_group_chunk_hashes(file_idx, rg_indices, aligned_root_cols)
            }
            fn exact_key_bounds(
                &self,
                key_column: &str,
            ) -> std::pin::Pin<
                Box<
                    dyn std::future::Future<Output = Result<Vec<Vec<RowGroupKeyBounds>>>>
                        + Send
                        + '_,
                >,
            > {
                self.inner.exact_key_bounds(key_column)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("l_prefilter.parquet");
        let r_path = dir.path().join("r_prefilter.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("txt", DataType::Utf8, false),
        ]));
        let make_rg = |ids: std::ops::Range<i64>, pad_len: usize, diverse: bool| {
            let id_vec: Vec<i64> = ids.collect();
            let pad = "a".repeat(pad_len);
            let txt_vec: Vec<String> = id_vec
                .iter()
                .map(|i| {
                    if diverse {
                        format!(
                            "diverse_value_{i}_{:016x}_{pad}",
                            i.wrapping_mul(2_654_435_761)
                        )
                    } else {
                        format!("const_{pad}")
                    }
                })
                .collect();
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(id_vec)),
                    Arc::new(StringArray::from(txt_vec)),
                ],
            )
            .unwrap()
        };

        // RG0: identical on both sides; RG1: same num_rows (50) but distinct compressed sizes on L vs R.
        write_parquet_rgs(
            &l_path,
            &[make_rg(0..50, 4, false), make_rg(50..100, 32, true)],
        );
        write_parquet_rgs(
            &r_path,
            &[make_rg(0..50, 4, false), make_rg(50..100, 128, true)],
        );

        let l_src = ChunkHashRecordingSource {
            inner: open_source(l_path.to_str().unwrap()).await.unwrap(),
            hashed_rgs: std::sync::Mutex::new(Vec::new()),
        };
        let r_src = ChunkHashRecordingSource {
            inner: open_source(r_path.to_str().unwrap()).await.unwrap(),
            hashed_rgs: std::sync::Mutex::new(Vec::new()),
        };

        let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.key_columns = vec!["id".to_owned()];
        let rep = tier2_diff(Some(&l_src), &r_src, &opts).await.unwrap();
        assert_eq!(rep.pruned_row_groups, 1);
        assert_eq!(rep.modified, 50);
        assert_eq!(&*l_src.hashed_rgs.lock().unwrap(), &[0]);
        assert_eq!(&*r_src.hashed_rgs.lock().unwrap(), &[0]);
    }

    #[tokio::test]
    async fn in_memory_parallel_probe_matches_sequential_with_dups() {
        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("par_l.parquet");
        let r_path = dir.path().join("par_r.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        // 2,500 rows (> 1024 parallel probe threshold) with duplicates, modified, added, removed.
        let mut l_ids = Vec::with_capacity(2500);
        let mut l_vals = Vec::with_capacity(2500);
        let mut r_ids = Vec::with_capacity(2500);
        let mut r_vals = Vec::with_capacity(2500);
        for i in 0..2500i64 {
            // Introduce duplicate PKs around 10..20 and 1500..1510
            let l_id = if (15..20).contains(&i) { 10 } else { i };
            l_ids.push(l_id);
            l_vals.push(i * 10);

            let r_id = if (15..18).contains(&i) { 10 } else { i + 5 };
            r_ids.push(r_id);
            let r_val = if i % 100 == 0 {
                i * 10 + 1
            } else if (15..18).contains(&i) {
                i * 10
            } else {
                (i + 5) * 10
            };
            r_vals.push(r_val);
        }

        let l_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(l_ids)),
                Arc::new(Int64Array::from(l_vals)),
            ],
        )
        .unwrap();
        let r_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(r_ids)),
                Arc::new(Int64Array::from(r_vals)),
            ],
        )
        .unwrap();
        write_parquet(&l_path, &l_batch);
        write_parquet(&r_path, &r_batch);

        let src_l = open_source(l_path.to_str().unwrap()).await.unwrap();
        let src_r = open_source(r_path.to_str().unwrap()).await.unwrap();

        let mut seq_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::new(6 * 1024 * 1024)));
        seq_opts.key_columns = vec!["id".to_owned()];
        seq_opts.on_dup = OnDupPolicy::Warn;
        seq_opts.disable_content_pruning = true;

        let mut par_opts = seq_opts.clone();
        par_opts.budget = Arc::new(MemoryBudget::default());

        let seq_rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &seq_opts)
            .await
            .unwrap();
        let par_rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &par_opts)
            .await
            .unwrap();

        assert_eq!(
            (seq_rep.added, seq_rep.removed, seq_rep.modified),
            (par_rep.added, par_rep.removed, par_rep.modified)
        );
        assert_eq!(seq_rep.duplicate_pk_count, par_rep.duplicate_pk_count);
        assert_eq!(seq_rep.column_attribution, par_rep.column_attribution);
    }

    #[tokio::test]
    async fn tolerance_validation_rejects_invalid_values_and_against_snap() {
        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("val_l.parquet");
        let r_path = dir.path().join("val_r.parquet");
        let snap_path = dir.path().join("val.snap");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(Float64Array::from(vec![1.0])),
            ],
        )
        .unwrap();
        write_parquet(&l_path, &batch);
        write_parquet(&r_path, &batch);

        let l_src = open_source(l_path.to_str().unwrap()).await.unwrap();
        let r_src = open_source(r_path.to_str().unwrap()).await.unwrap();

        let mut snap_opts = SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::default()));
        snap_opts.key_columns = vec!["id".to_owned()];
        write_snapshot(l_src.as_ref(), &snap_opts).await.unwrap();

        for bad in [-0.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let abs_opts = DiffOptions {
                key_columns: vec!["id".to_owned()],
                float_abs_tol: Some(bad),
                ..Default::default()
            };
            assert!(matches!(
                tier2_diff(Some(l_src.as_ref()), r_src.as_ref(), &abs_opts).await,
                Err(LakeDiffError::InvalidContract(_))
            ));

            let rel_opts = DiffOptions {
                key_columns: vec!["id".to_owned()],
                float_rel_tol: Some(bad),
                ..Default::default()
            };
            assert!(matches!(
                tier2_diff(Some(l_src.as_ref()), r_src.as_ref(), &rel_opts).await,
                Err(LakeDiffError::InvalidContract(_))
            ));
        }

        let snap_abs = DiffOptions {
            key_columns: vec!["id".to_owned()],
            against_snap: Some(snap_path.clone()),
            float_abs_tol: Some(1e-6),
            ..Default::default()
        };
        assert!(matches!(
            tier2_diff(None, r_src.as_ref(), &snap_abs).await,
            Err(LakeDiffError::InvalidContract(_))
        ));

        let snap_rel = DiffOptions {
            key_columns: vec!["id".to_owned()],
            against_snap: Some(snap_path),
            float_rel_tol: Some(1e-3),
            ..Default::default()
        };
        assert!(matches!(
            tier2_diff(None, r_src.as_ref(), &snap_rel).await,
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn float_values_within_tolerance_handles_nan_inf_null_and_bounds() {
        assert!(float_values_within_tolerance(None, None, 0.0, 0.0));
        assert!(!float_values_within_tolerance(None, Some(0.0), 1.0, 1.0));
        assert!(!float_values_within_tolerance(Some(0.0), None, 1.0, 1.0));
        assert!(float_values_within_tolerance(
            Some(f64::NAN),
            Some(f64::NAN),
            0.0,
            0.0
        ));
        assert!(!float_values_within_tolerance(
            Some(f64::NAN),
            Some(0.0),
            1.0,
            1.0
        ));
        assert!(float_values_within_tolerance(
            Some(f64::INFINITY),
            Some(f64::INFINITY),
            0.0,
            0.0
        ));
        assert!(float_values_within_tolerance(
            Some(f64::NEG_INFINITY),
            Some(f64::NEG_INFINITY),
            0.0,
            0.0
        ));
        assert!(!float_values_within_tolerance(
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            1e10,
            1.0
        ));
        assert!(!float_values_within_tolerance(
            Some(f64::INFINITY),
            Some(1e308),
            1e10,
            1.0
        ));
        assert!(float_values_within_tolerance(
            Some(100.0),
            Some(100.05),
            0.0,
            1e-3
        ));
        assert!(!float_values_within_tolerance(
            Some(100.0),
            Some(100.2),
            0.0,
            1e-3
        ));
    }

    #[tokio::test]
    async fn float_tolerance_filters_standard_one_col_spill_and_write_diff() {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("tol_l.parquet");
        let r_path = dir.path().join("tol_r.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, true),
            Field::new("f32_val", DataType::Float32, true),
            Field::new("tag", DataType::Utf8, true),
        ]));

        // id=1: within abs_tol (1e-7 <= 1e-6)
        // id=2: within rel_tol (100.0 vs 100.05 with rel_tol=1e-3)
        // id=3: score NaN/NaN + f32_val within abs_tol (2.0 vs 2.0+1e-7) -> match in Phase 2
        // id=4: +Inf vs -Inf -> truly modified
        // id=5: score within tol, tag changed -> truly modified (tag only)
        // id=6: score outside tol (10.0 vs 10.5) -> truly modified
        // id=7: removed
        let l_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6, 7])),
                Arc::new(Float64Array::from(vec![
                    Some(1.0),
                    Some(100.0),
                    Some(f64::NAN),
                    Some(f64::INFINITY),
                    Some(5.0),
                    Some(10.0),
                    Some(99.0),
                ])),
                Arc::new(Float32Array::from(vec![
                    Some(2.0),
                    Some(3.0),
                    Some(2.0),
                    Some(4.0),
                    Some(5.0),
                    Some(6.0),
                    Some(7.0),
                ])),
                Arc::new(StringArray::from(vec![
                    Some("ok"),
                    Some("ok"),
                    Some("nan"),
                    Some("flip"),
                    Some("before"),
                    Some("big"),
                    Some("gone"),
                ])),
            ],
        )
        .unwrap();
        // id=8 added
        let r_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6, 8])),
                Arc::new(Float64Array::from(vec![
                    Some(1.0 + 1e-7),
                    Some(100.05),
                    Some(f64::NAN),
                    Some(f64::NEG_INFINITY),
                    Some(5.0 + 1e-8),
                    Some(10.5),
                    Some(88.0),
                ])),
                Arc::new(Float32Array::from(vec![
                    Some(2.0 + 5e-7),
                    Some(3.0),
                    Some(2.0 + 5e-7),
                    Some(4.0),
                    Some(5.0),
                    Some(6.0),
                    Some(8.0),
                ])),
                Arc::new(StringArray::from(vec![
                    Some("ok"),
                    Some("ok"),
                    Some("nan"),
                    Some("flip"),
                    Some("after"),
                    Some("big"),
                    Some("new"),
                ])),
            ],
        )
        .unwrap();
        write_parquet(&l_path, &l_batch);
        write_parquet(&r_path, &r_batch);

        let l_src = open_source(l_path.to_str().unwrap()).await.unwrap();
        let r_src = open_source(r_path.to_str().unwrap()).await.unwrap();

        for (label, force_path, force_spill) in [
            ("auto_ram", ScanPathOverride::Auto, false),
            ("one_col_spill", ScanPathOverride::ForceOneCol, true),
        ] {
            let export_path = dir.path().join(format!("export_{label}.parquet"));
            let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
            opts.key_columns = vec!["id".to_owned()];
            opts.float_abs_tol = Some(1e-6);
            opts.float_rel_tol = Some(1e-3);
            opts.attribution_samples = 1; // Smaller than modified count; tolerance must still check ALL.
            opts.write_diff = Some(export_path.clone());
            opts.test_force_path = force_path;
            opts.force_spill = force_spill;

            let rep = tier2_diff(Some(l_src.as_ref()), r_src.as_ref(), &opts)
                .await
                .unwrap();

            assert_eq!(rep.added, 1, "{label}");
            assert_eq!(rep.removed, 1, "{label}");
            assert_eq!(rep.modified, 3, "{label}");
            assert_eq!(rep.within_tolerance_rows, 3, "{label}");
            assert_eq!(rep.attribution_mode, AttributionMode::Exact, "{label}");
            assert_eq!(
                rep.column_attribution.get("score").copied(),
                Some(2),
                "{label}"
            );
            assert_eq!(
                rep.column_attribution.get("tag").copied(),
                Some(1),
                "{label}"
            );
            assert_eq!(rep.column_attribution.get("f32_val"), None, "{label}");
            assert_eq!(rep.outcome, ExitOutcome::Finding, "{label}");
            assert_eq!(
                rep.exported_diff_path.as_deref(),
                Some(export_path.to_string_lossy().as_ref()),
                "{label}"
            );
            assert_eq!(rep.exported_diff_rows, 5, "{label}");

            // Ensure no within-tolerance row (id 1, 2, 3) leaked into samples or exported Parquet.
            let mod_samples: Vec<_> = rep
                .samples
                .iter()
                .filter(|s| s.kind == SampleKind::Modified)
                .collect();
            assert_eq!(mod_samples.len(), 3, "{label}");
            for s in &mod_samples {
                assert!(
                    !matches!(s.key.as_str(), "1" | "2" | "3"),
                    "{label}: {}",
                    s.key
                );
                if s.key == "5" {
                    assert!(s.changed_columns.contains_key("tag"));
                    assert!(!s.changed_columns.contains_key("score"));
                }
            }

            let file = File::open(&export_path).unwrap();
            let reader = ParquetRecordBatchReaderBuilder::try_new(file)
                .unwrap()
                .build()
                .unwrap();
            let mut exported_ids = Vec::new();
            for batch_res in reader {
                let b = batch_res.unwrap();
                let ids = b
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                for i in 0..b.num_rows() {
                    exported_ids.push(ids.value(i));
                }
            }
            exported_ids.sort_unstable();
            assert_eq!(exported_ids, vec![4, 5, 6, 7, 8], "{label}");
        }

        // All-within-tolerance diff recomputes outcome to Clean and passes --max-diff 0.
        let clean_l = dir.path().join("clean_l.parquet");
        let clean_r = dir.path().join("clean_r.parquet");
        let clean_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, false),
        ]));
        write_parquet(
            &clean_l,
            &RecordBatch::try_new(
                Arc::clone(&clean_schema),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Float64Array::from(vec![10.0, 20.0])),
                ],
            )
            .unwrap(),
        );
        write_parquet(
            &clean_r,
            &RecordBatch::try_new(
                clean_schema,
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Float64Array::from(vec![10.0 + 1e-8, 20.0 - 1e-8])),
                ],
            )
            .unwrap(),
        );
        let cl_src = open_source(clean_l.to_str().unwrap()).await.unwrap();
        let cr_src = open_source(clean_r.to_str().unwrap()).await.unwrap();
        let clean_export = dir.path().join("clean_export.parquet");
        let clean_opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            float_abs_tol: Some(1e-6),
            max_diff: Some(MaxDiffThreshold::Count(0)),
            write_diff: Some(clean_export.clone()),
            ..Default::default()
        };
        let clean_rep = tier2_diff(Some(cl_src.as_ref()), cr_src.as_ref(), &clean_opts)
            .await
            .unwrap();
        assert_eq!(clean_rep.modified, 0);
        assert_eq!(clean_rep.within_tolerance_rows, 2);
        assert_eq!(clean_rep.outcome, ExitOutcome::Clean);
        assert!(clean_rep.samples.is_empty());
        assert!(clean_rep.column_attribution.is_empty());
        assert!(clean_rep.segment_attribution.is_empty());
        assert_eq!(clean_rep.exported_diff_rows, 0);
        assert!(clean_export.exists());
    }

    #[tokio::test]
    async fn write_diff_and_tolerance_spill_over_65536_rows() {
        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("big_l.parquet");
        let r_path = dir.path().join("big_r.parquet");
        let out_path = dir.path().join("big_diff.parquet");

        // Far more modified rows than a 16 MiB budget lets the export sequences buffer, so
        // they spill sorted runs.
        let n = 70_000i64;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Float64, false),
        ]));
        let l_ids: Vec<i64> = (0..n).collect();
        let l_vals: Vec<f64> = l_ids.iter().map(|&i| i as f64).collect();
        let r_ids: Vec<i64> = (0..n).collect();
        // Even rows within tol (+1e-8), odd rows outside tol (+2.0).
        let r_vals: Vec<f64> = r_ids
            .iter()
            .map(|&i| {
                if i % 2 == 0 {
                    i as f64 + 1e-8
                } else {
                    i as f64 + 2.0
                }
            })
            .collect();

        write_parquet(
            &l_path,
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(l_ids)),
                    Arc::new(Float64Array::from(l_vals)),
                ],
            )
            .unwrap(),
        );
        write_parquet(
            &r_path,
            &RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(r_ids)),
                    Arc::new(Float64Array::from(r_vals)),
                ],
            )
            .unwrap(),
        );

        let l_src = open_source(l_path.to_str().unwrap()).await.unwrap();
        let r_src = open_source(r_path.to_str().unwrap()).await.unwrap();

        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            float_abs_tol: Some(1e-6),
            write_diff: Some(out_path.clone()),
            ..DiffOptions::with_budget(Arc::new(MemoryBudget::new(16 * 1024 * 1024)))
        };

        let rep = tier2_diff(Some(l_src.as_ref()), r_src.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!(rep.within_tolerance_rows, 35_000);
        assert_eq!(rep.modified, 35_000);
        assert_eq!(rep.exported_diff_rows, 35_000);
        assert!(out_path.exists());
    }

    #[tokio::test]
    async fn select_columns_validation_and_filtering() {
        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("sel_l.parquet");
        let r_path = dir.path().join("sel_r.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("keep_col", DataType::Utf8, false),
            Field::new("ignored_by_select", DataType::Int64, false),
        ]));
        write_parquet(
            &l_path,
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(StringArray::from(vec!["a", "b"])),
                    Arc::new(Int64Array::from(vec![10, 20])),
                ],
            )
            .unwrap(),
        );
        write_parquet(
            &r_path,
            &RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(StringArray::from(vec!["a", "b"])),
                    Arc::new(Int64Array::from(vec![999, 888])),
                ],
            )
            .unwrap(),
        );

        let left = open_source(&l_path.display().to_string()).await.unwrap();
        let right = open_source(&r_path.display().to_string()).await.unwrap();

        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            select_columns: vec!["id".to_owned(), "keep_col".to_owned()],
            ..Default::default()
        };
        let rep = tier2_diff(Some(left.as_ref()), right.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!(rep.outcome, ExitOutcome::Clean);
        assert_eq!(rep.modified, 0);

        let bad_key = DiffOptions {
            key_columns: vec!["id".to_owned()],
            select_columns: vec!["keep_col".to_owned()],
            ..Default::default()
        };
        assert!(matches!(
            tier2_diff(Some(left.as_ref()), right.as_ref(), &bad_key).await,
            Err(LakeDiffError::InvalidContract(_))
        ));

        let overlap = DiffOptions {
            key_columns: vec!["id".to_owned()],
            select_columns: vec!["id".to_owned(), "keep_col".to_owned()],
            ignore_columns: vec!["keep_col".to_owned()],
            ..Default::default()
        };
        assert!(matches!(
            tier2_diff(Some(left.as_ref()), right.as_ref(), &overlap).await,
            Err(LakeDiffError::InvalidContract(_))
        ));

        let unknown = DiffOptions {
            key_columns: vec!["id".to_owned()],
            select_columns: vec!["id".to_owned(), "does_not_exist".to_owned()],
            ..Default::default()
        };
        assert!(matches!(
            tier2_diff(Some(left.as_ref()), right.as_ref(), &unknown).await,
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[tokio::test]
    async fn expect_rules_transition_matrix_and_shapley_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("v4_l.parquet");
        let r_path = dir.path().join("v4_r.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("region", DataType::Utf8, false),
            Field::new("status", DataType::Utf8, true),
            Field::new("amount", DataType::Float64, false),
        ]));
        write_parquet(
            &l_path,
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                    Arc::new(StringArray::from(vec!["us", "us", "eu", "eu"])),
                    Arc::new(StringArray::from(vec![
                        Some("pending"),
                        Some("pending"),
                        Some("active"),
                        Some("active"),
                    ])),
                    Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0, 40.0])),
                ],
            )
            .unwrap(),
        );
        write_parquet(
            &r_path,
            &RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                    Arc::new(StringArray::from(vec!["us", "us", "eu", "eu"])),
                    Arc::new(StringArray::from(vec![
                        Some("active"),
                        Some("active"),
                        Some("active"),
                        None,
                    ])),
                    Arc::new(Float64Array::from(vec![25.0, 35.0, 30.0, 40.0])),
                ],
            )
            .unwrap(),
        );

        let left = open_source(&l_path.display().to_string()).await.unwrap();
        let right = open_source(&r_path.display().to_string()).await.unwrap();

        let exp_fail = DiffExpectation::from_toml_str(
            r#"
min_row_count_ratio = 0.9
forbid_changes_on = ["region"]
[max_sum_delta_pct]
amount = 10.0
[max_val_to_null_pct]
status = 10.0
"#,
        )
        .unwrap();

        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            max_diff: Some(MaxDiffThreshold::Percent(100.0)),
            attribution_samples: 1,
            expect: Some(exp_fail),
            shapley: true,
            ..Default::default()
        };

        let rep = tier2_diff(Some(left.as_ref()), right.as_ref(), &opts)
            .await
            .unwrap();

        assert_eq!(rep.outcome, ExitOutcome::Finding);
        assert_eq!(rep.attribution_mode, AttributionMode::Exact);
        assert!(rep.pruning_disabled_reason.is_some());

        let sum_rule = rep
            .expect_results
            .iter()
            .find(|r| r.rule_id == "expect.max_sum_delta_pct")
            .unwrap();
        assert!(!sum_rule.passed);
        let null_rule = rep
            .expect_results
            .iter()
            .find(|r| r.rule_id == "expect.max_val_to_null_pct")
            .unwrap();
        assert!(!null_rule.passed);
        let region_rule = rep
            .expect_results
            .iter()
            .find(|r| r.rule_id == "expect.forbid_changes_on")
            .unwrap();
        assert!(region_rule.passed);

        let status_trans = rep
            .transition_matrix
            .iter()
            .find(|t| t.column == "status")
            .unwrap();
        assert_eq!(status_trans.total_modified, 3);
        assert_eq!(status_trans.pairs[0].from_val, "pending");
        assert_eq!(status_trans.pairs[0].to_val, "active");
        assert_eq!(status_trans.pairs[0].count, 2);

        let region_sum = rep
            .shapley_attributions
            .iter()
            .find(|a| {
                a.dimension == "region"
                    && a.metric_col.as_deref() == Some("amount")
                    && a.metric == ShapleyMetric::Sum
            })
            .unwrap();
        assert!((region_sum.delta_total - 30.0).abs() < 1e-9);
        assert!(region_sum.residual.abs() < 1e-9);
        assert_eq!(region_sum.slices[0].slice_key, "us");
        assert!((region_sum.slices[0].contribution - 30.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn keyless_iblt_fast_path_and_overflow_multiset_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let make_batch = |ids: Vec<i64>, tags: Vec<&str>| -> RecordBatch {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("tag", DataType::Utf8, false),
            ]));
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(tags)),
                ],
            )
            .unwrap()
        };

        let l_fast = dir.path().join("l_fast.parquet");
        let r_fast = dir.path().join("r_fast.parquet");
        let l_ids: Vec<i64> = (0..100).collect();
        let l_tags: Vec<&str> = vec!["same"; 100];
        let r_ids: Vec<i64> = (1..101).collect();
        let r_tags: Vec<&str> = vec!["same"; 100];
        write_parquet(&l_fast, &make_batch(l_ids, l_tags));
        write_parquet(&r_fast, &make_batch(r_ids, r_tags));

        let src_l = open_source(l_fast.to_str().unwrap()).await.unwrap();
        let src_r = open_source(r_fast.to_str().unwrap()).await.unwrap();
        let opts = DiffOptions {
            keyless: true,
            ..Default::default()
        };
        let rep_fast = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts)
            .await
            .unwrap();
        assert!(rep_fast.keyless);
        assert!(rep_fast.iblt_fast_path);
        assert_eq!(
            (rep_fast.added, rep_fast.removed, rep_fast.modified),
            (1, 1, 0)
        );
        assert_eq!(rep_fast.duplicate_pk_count, 0);

        let l_dup = dir.path().join("l_dup.parquet");
        let r_dup = dir.path().join("r_dup.parquet");
        write_parquet(
            &l_dup,
            &make_batch(vec![1, 1, 2], vec!["dup", "dup", "same"]),
        );
        write_parquet(&r_dup, &make_batch(vec![2, 3], vec!["same", "added"]));
        let src_ld = open_source(l_dup.to_str().unwrap()).await.unwrap();
        let src_rd = open_source(r_dup.to_str().unwrap()).await.unwrap();
        let rep_dup = tier2_diff(Some(src_ld.as_ref()), src_rd.as_ref(), &opts)
            .await
            .unwrap();
        assert!(rep_dup.keyless);
        assert!(!rep_dup.iblt_fast_path);
        assert_eq!(
            (rep_dup.added, rep_dup.removed, rep_dup.modified),
            (1, 2, 0)
        );
        assert_eq!(rep_dup.duplicate_pk_count, 0);

        let l_big = dir.path().join("l_big.parquet");
        let r_big = dir.path().join("r_big.parquet");
        let big_l_ids: Vec<i64> = (0..2000).collect();
        let big_r_ids: Vec<i64> = (2000..4000).collect();
        write_parquet(&l_big, &make_batch(big_l_ids, vec!["v"; 2000]));
        write_parquet(&r_big, &make_batch(big_r_ids, vec!["v"; 2000]));
        let src_lb = open_source(l_big.to_str().unwrap()).await.unwrap();
        let src_rb = open_source(r_big.to_str().unwrap()).await.unwrap();
        let rep_big = tier2_diff(Some(src_lb.as_ref()), src_rb.as_ref(), &opts)
            .await
            .unwrap();
        assert!(rep_big.keyless);
        assert!(!rep_big.iblt_fast_path);
        assert_eq!(
            (rep_big.added, rep_big.removed, rep_big.modified),
            (2000, 2000, 0)
        );
        assert_eq!(rep_big.duplicate_pk_count, 0);
    }

    #[tokio::test]
    async fn vector_diff_min_cosine_norm_tol_and_triage_pack() {
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};

        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("l_vec.parquet");
        let r_path = dir.path().join("r_vec.parquet");

        let make_vec_batch = |ids: Vec<i64>,
                              vecs: Vec<[f32; 3]>,
                              scores: Vec<f64>,
                              notes: Vec<Option<&str>>|
         -> RecordBatch {
            let mut lb = FixedSizeListBuilder::new(Float32Builder::new(), 3);
            for v in vecs {
                lb.values().append_value(v[0]);
                lb.values().append_value(v[1]);
                lb.values().append_value(v[2]);
                lb.append(true);
            }
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new(
                    "emb",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        3,
                    ),
                    false,
                ),
                Field::new("score", DataType::Float64, false),
                Field::new("note", DataType::Utf8, true),
            ]));
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(lb.finish()),
                    Arc::new(Float64Array::from(scores)),
                    Arc::new(StringArray::from(notes)),
                ],
            )
            .unwrap()
        };

        write_parquet(
            &l_path,
            &make_vec_batch(
                vec![1, 2, 3, 4, 5],
                vec![
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                ],
                vec![1.0, 1.0, 1.0, 10.0, 5.0],
                vec![Some("a"), Some("b"), Some("c"), Some("ok"), Some("gone")],
            ),
        );
        write_parquet(
            &r_path,
            &make_vec_batch(
                vec![1, 2, 3, 4, 6],
                vec![
                    [1.0, 0.01, 0.0],
                    [2.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                vec![1.0, 1.0, 1.0, 100.0, 6.0],
                vec![Some("a"), Some("b"), Some("c"), None, Some("new")],
            ),
        );

        let src_l = open_source(l_path.to_str().unwrap()).await.unwrap();
        let src_r = open_source(r_path.to_str().unwrap()).await.unwrap();

        let jsonl_path = dir.path().join("triage.jsonl");
        let opts_jsonl = DiffOptions {
            key_columns: vec!["id".to_owned()],
            min_cosine: Some(0.95),
            norm_tol: Some(0.05),
            write_triage_pack: Some(jsonl_path.clone()),
            ..Default::default()
        };
        let rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts_jsonl)
            .await
            .unwrap();
        assert!(rep.pruning_disabled_reason.is_some());
        assert_eq!(rep.within_tolerance_rows, 1);
        assert_eq!((rep.added, rep.removed, rep.modified), (1, 1, 3));
        assert_eq!(rep.vector_diff.len(), 1);
        let vd = &rep.vector_diff[0];
        assert_eq!(vd.column, "emb");
        assert_eq!(vd.matched_pairs, 3);
        assert_eq!(vd.within_tolerance_pairs, 1);
        assert_eq!(vd.drifted_pairs, 2);
        assert!(rep.triage_pack_path.is_some());
        assert!(rep.triage_pack_rows >= 5);
        assert!(jsonl_path.exists());
        let jsonl_text = std::fs::read_to_string(&jsonl_path).unwrap();
        assert!(jsonl_text.contains("MaxCosineDistance"));
        assert!(jsonl_text.contains("MaxNumericDelta"));
        assert!(jsonl_text.contains("ValToNull"));
        assert!(jsonl_text.contains("Removed"));
        assert!(jsonl_text.contains("Added"));

        let pq_path = dir.path().join("triage.parquet");
        let opts_pq = DiffOptions {
            write_triage_pack: Some(pq_path.clone()),
            ..opts_jsonl
        };
        let rep_pq = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts_pq)
            .await
            .unwrap();
        assert!(pq_path.exists());
        assert_eq!(rep_pq.triage_pack_rows, rep.triage_pack_rows);
    }

    #[tokio::test]
    async fn byte_exact_page_skip_across_on_dup_modes() {
        use parquet::file::properties::{EnabledStatistics, WriterProperties};

        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("l_pages.parquet");
        let r_path = dir.path().join("r_pages.parquet");
        let r_mut_path = dir.path().join("r_mut_pages.parquet");

        let write_multipage = |path: &Path, mutate_last_page: bool, mutate_dict: bool| {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("val", DataType::Utf8, false),
            ]));
            let props = WriterProperties::builder()
                .set_dictionary_enabled(true)
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_data_page_size_limit(64)
                .set_data_page_row_count_limit(10)
                .build();
            let file = File::create(path).unwrap();
            let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
            let ids: Vec<i64> = (0..30).collect();
            let vals_owned: Vec<String> = (0..30)
                .map(|i| {
                    if mutate_dict && i == 29 {
                        "dict_v_mutated".to_owned()
                    } else if mutate_last_page && i == 29 {
                        "dict_v_0".to_owned()
                    } else {
                        format!("dict_v_{}", i % 3)
                    }
                })
                .collect();
            let vals: Vec<&str> = vals_owned.iter().map(String::as_str).collect();
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(vals)),
                ],
            )
            .unwrap();
            writer.write(&batch.slice(0, 10)).unwrap();
            writer.write(&batch.slice(10, 10)).unwrap();
            writer.write(&batch.slice(20, 10)).unwrap();
            writer.close().unwrap();
        };

        write_multipage(&l_path, false, false);
        write_multipage(&r_path, true, false);
        write_multipage(&r_mut_path, false, true);

        let src_l = open_source(l_path.to_str().unwrap()).await.unwrap();
        let src_r = open_source(r_path.to_str().unwrap()).await.unwrap();
        let src_r_mut = open_source(r_mut_path.to_str().unwrap()).await.unwrap();

        for on_dup in [OnDupPolicy::Error, OnDupPolicy::Warn, OnDupPolicy::Match] {
            let opts = DiffOptions {
                key_columns: vec!["id".to_owned()],
                on_dup,
                ..Default::default()
            };
            let rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts)
                .await
                .unwrap();
            let ps = rep.page_skip.expect("page_skip should be populated");
            assert!(
                ps.rows_skipped > 0,
                "expected rows_skipped > 0 for {on_dup:?}, got {ps:?}"
            );
            assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 1));
        }

        let mut_opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            on_dup: OnDupPolicy::Error,
            ..Default::default()
        };
        let mut_rep = tier2_diff(Some(src_l.as_ref()), src_r_mut.as_ref(), &mut_opts)
            .await
            .unwrap();
        let mut_ps = mut_rep.page_skip.expect("page_skip should be populated");
        assert_eq!(mut_ps.rows_skipped, 0);
        assert_eq!(mut_rep.modified, 1);
    }

    #[tokio::test]
    async fn page_skip_disabled_on_mixed_path_a_and_path_b() {
        use parquet::file::properties::{EnabledStatistics, WriterProperties};

        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("l_mixed.parquet");
        let r_path = dir.path().join("r_mixed.parquet");

        let write_multipage = |path: &Path| {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("val", DataType::Utf8, false),
            ]));
            let props = WriterProperties::builder()
                .set_dictionary_enabled(true)
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_data_page_size_limit(64)
                .set_data_page_row_count_limit(10)
                .build();
            let file = File::create(path).unwrap();
            let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
            let ids: Vec<i64> = (0..30).collect();
            let vals_owned: Vec<String> = (0..30).map(|i| format!("dict_v_{}", i % 3)).collect();
            let vals: Vec<&str> = vals_owned.iter().map(String::as_str).collect();
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(vals)),
                ],
            )
            .unwrap();
            writer.write(&batch.slice(0, 10)).unwrap();
            writer.write(&batch.slice(10, 10)).unwrap();
            writer.write(&batch.slice(20, 10)).unwrap();
            writer.close().unwrap();
        };

        write_multipage(&l_path);
        write_multipage(&r_path);

        let src_l = open_source(l_path.to_str().unwrap()).await.unwrap();
        let src_r = open_source(r_path.to_str().unwrap()).await.unwrap();

        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            test_force_path: ScanPathOverride::ForceNormal,
            test_right_force_path: Some(ScanPathOverride::ForceOneCol),
            ..Default::default()
        };
        let rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 0));
        assert_eq!(rep.scan_path, "path_b");
        let ps = rep.page_skip.expect("page_skip should be populated");
        assert_eq!(ps.rows_skipped, 0);
        assert_eq!(
            ps.fallback_reason.as_deref(),
            Some("path_b_wide_scan_active")
        );
    }

    #[tokio::test]
    async fn page_skip_pk_check_budget_exceeded_falls_back_cleanly() {
        use parquet::file::properties::{EnabledStatistics, WriterProperties};

        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("l_budget.parquet");
        let r_path = dir.path().join("r_budget.parquet");

        let write_large_multipage = |path: &Path, mutate_last: bool| {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("val", DataType::Utf8, false),
            ]));
            let props = WriterProperties::builder()
                .set_dictionary_enabled(true)
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_data_page_size_limit(4096)
                .set_data_page_row_count_limit(2000)
                .build();
            let file = File::create(path).unwrap();
            let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
            let total = 20_000_i64;
            let ids: Vec<i64> = (0..total).collect();
            let vals_owned: Vec<String> = (0..total)
                .map(|i| {
                    if mutate_last && i == total - 1 {
                        "dict_v_0".to_owned()
                    } else {
                        format!("dict_v_{}", i % 3)
                    }
                })
                .collect();
            let vals: Vec<&str> = vals_owned.iter().map(String::as_str).collect();
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(vals)),
                ],
            )
            .unwrap();
            for start in (0..total as usize).step_by(2000) {
                writer.write(&batch.slice(start, 2000)).unwrap();
            }
            writer.close().unwrap();
        };

        write_large_multipage(&l_path, false);
        write_large_multipage(&r_path, true);

        let src_l = open_source(l_path.to_str().unwrap()).await.unwrap();
        let src_r = open_source(r_path.to_str().unwrap()).await.unwrap();

        let tiny_budget = Arc::new(MemoryBudget::new(1024 * 1024));
        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            budget: Arc::clone(&tiny_budget),
            test_force_path: ScanPathOverride::ForceNormal,
            ..Default::default()
        };
        let rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts)
            .await
            .unwrap();
        let ps = rep.page_skip.expect("page_skip should be populated");
        assert_eq!(ps.rows_skipped, 0);
        assert_eq!(
            ps.fallback_reason.as_deref(),
            Some("page_skip_pk_check_budget_exceeded")
        );
        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 1));
    }

    #[tokio::test]
    async fn page_skip_right_side_duplicate_key_caught_by_on_dup_error() {
        use parquet::file::properties::{EnabledStatistics, WriterProperties};

        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("l_rdup.parquet");
        let r_path = dir.path().join("r_rdup.parquet");

        let write_file = |path: &Path, dup_last_row_id: bool| {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("val", DataType::Utf8, false),
            ]));
            let props = WriterProperties::builder()
                .set_dictionary_enabled(true)
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_data_page_size_limit(64)
                .set_data_page_row_count_limit(10)
                .build();
            let file = File::create(path).unwrap();
            let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
            let ids: Vec<i64> = (0..30)
                .map(|i| if dup_last_row_id && i == 29 { 0 } else { i })
                .collect();
            let vals_owned: Vec<String> = (0..30).map(|i| format!("dict_v_{}", i % 3)).collect();
            let vals: Vec<&str> = vals_owned.iter().map(String::as_str).collect();
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(vals)),
                ],
            )
            .unwrap();
            writer.write(&batch.slice(0, 10)).unwrap();
            writer.write(&batch.slice(10, 10)).unwrap();
            writer.write(&batch.slice(20, 10)).unwrap();
            writer.close().unwrap();
        };

        write_file(&l_path, false);
        write_file(&r_path, true);

        let src_l = open_source(l_path.to_str().unwrap()).await.unwrap();
        let src_r = open_source(r_path.to_str().unwrap()).await.unwrap();

        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            on_dup: OnDupPolicy::Error,
            ..Default::default()
        };
        let res = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts).await;
        assert!(
            matches!(
                &res,
                Err(LakeDiffError::InvalidContract(msg)) if msg.contains("duplicate primary key")
            ),
            "expected duplicate primary key InvalidContract error from right-side duplicate across skipped+unskipped pages, got {res:?}"
        );
    }
}

#[derive(Debug, Clone, Default)]
struct ColDetailAcc {
    modified_count: u64,
    null_to_val: u64,
    val_to_null: u64,
    /// Exact, so `mean_delta` does not depend on the order pairs are summed in.
    sum_delta: ExactFloatSum,
    numeric_pairs: u64,
    max_abs_delta: Option<f64>,
}

const MAX_SEGMENT_COLS: usize = 20;
const MAX_SEGMENT_CARDINALITY: usize = 64;

#[derive(Debug, Clone)]
struct SegmentColState {
    canonical_name: String,
    right_field_name: String,
    counts: HashMap<String, u64>,
    disabled: bool,
}

#[derive(Debug, Default)]
struct SegmentBaselineTracker {
    total_rows: u64,
    cols: Vec<SegmentColState>,
}

impl SegmentBaselineTracker {
    fn from_plan(plan: &SchemaAlignmentPlan, right_schema: &Schema) -> Option<Self> {
        let mut string_or_bool = Vec::new();
        let mut other = Vec::new();
        for col in &plan.value_columns {
            if let ColumnAlignSource::Present { field_name, .. } = &col.right
                && let Ok(field) = right_schema.field_with_name(field_name)
                && is_segment_candidate_type(field.data_type())
            {
                let state = SegmentColState {
                    canonical_name: col.canonical_name.clone(),
                    right_field_name: field_name.clone(),
                    counts: HashMap::new(),
                    disabled: false,
                };
                if matches!(
                    field.data_type(),
                    DataType::Utf8
                        | DataType::LargeUtf8
                        | DataType::Utf8View
                        | DataType::Boolean
                        | DataType::Dictionary(_, _)
                ) {
                    string_or_bool.push(state);
                } else {
                    other.push(state);
                }
            }
        }
        let mut cols = string_or_bool;
        cols.extend(other);
        cols.truncate(MAX_SEGMENT_COLS);
        if cols.is_empty() {
            None
        } else {
            Some(Self {
                total_rows: 0,
                cols,
            })
        }
    }

    fn clone_empty(&self) -> Self {
        Self {
            total_rows: 0,
            cols: self
                .cols
                .iter()
                .map(|c| SegmentColState {
                    canonical_name: c.canonical_name.clone(),
                    right_field_name: c.right_field_name.clone(),
                    counts: HashMap::new(),
                    disabled: c.disabled,
                })
                .collect(),
        }
    }

    fn clone_with_data(&self) -> Self {
        Self {
            total_rows: self.total_rows,
            cols: self.cols.clone(),
        }
    }

    fn update_column(&mut self, right_field_name: &str, arr: &dyn Array) {
        let mut scratch = String::with_capacity(32);
        for col_state in &mut self.cols {
            if col_state.disabled || col_state.right_field_name != right_field_name {
                continue;
            }
            accumulate_segment_array(col_state, arr, &mut scratch);
        }
    }

    fn update_batch(&mut self, batch: &RecordBatch) {
        let n = batch.num_rows();
        self.total_rows = self.total_rows.saturating_add(n as u64);
        let mut scratch = String::with_capacity(32);
        for col_state in &mut self.cols {
            if col_state.disabled {
                continue;
            }
            let Some(arr) = batch.column_by_name(&col_state.right_field_name) else {
                continue;
            };
            accumulate_segment_array(col_state, arr.as_ref(), &mut scratch);
        }
    }

    fn merge(&mut self, other: &Self) {
        self.total_rows = self.total_rows.saturating_add(other.total_rows);
        for (dst, src) in self.cols.iter_mut().zip(other.cols.iter()) {
            if dst.disabled {
                continue;
            }
            if src.disabled {
                dst.disabled = true;
                dst.counts.clear();
                continue;
            }
            for (k, &v) in &src.counts {
                if let Some(cnt) = dst.counts.get_mut(k) {
                    *cnt = cnt.saturating_add(v);
                } else if dst.counts.len() >= MAX_SEGMENT_CARDINALITY {
                    dst.disabled = true;
                    dst.counts.clear();
                    break;
                } else {
                    dst.counts.insert(k.clone(), v);
                }
            }
        }
    }
}

#[derive(Debug)]
struct SegmentObserverFactory {
    shared: Arc<std::sync::Mutex<SegmentBaselineTracker>>,
}

impl BatchObserverFactory for SegmentObserverFactory {
    fn new_worker(&self) -> Box<dyn WorkerBatchObserver> {
        let local = self
            .shared
            .lock()
            .map(|g| g.clone_empty())
            .unwrap_or_default();
        Box::new(SegmentWorkerObserver {
            local,
            shared: Arc::clone(&self.shared),
        })
    }
}

struct SegmentWorkerObserver {
    local: SegmentBaselineTracker,
    shared: Arc<std::sync::Mutex<SegmentBaselineTracker>>,
}

impl WorkerBatchObserver for SegmentWorkerObserver {
    fn observe_batch(&mut self, batch: &RecordBatch) {
        self.local.update_batch(batch);
    }

    fn observe_row_count(&mut self, rows: usize) {
        self.local.total_rows = self.local.total_rows.saturating_add(rows as u64);
    }

    fn observe_column(&mut self, right_field_name: &str, array: &dyn Array) {
        self.local.update_column(right_field_name, array);
    }

    fn finish(self: Box<Self>) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.merge(&self.local);
        }
    }
}

fn is_segment_candidate_type(dt: &DataType) -> bool {
    match dt {
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Date32 => true,
        DataType::Dictionary(_, val_dt) => matches!(
            val_dt.as_ref(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ),
        _ => false,
    }
}

fn record_segment_str(col_state: &mut SegmentColState, val: &str, delta: u64) -> bool {
    if delta == 0 {
        return true;
    }
    if let Some(cnt) = col_state.counts.get_mut(val) {
        *cnt += delta;
        true
    } else if col_state.counts.len() >= MAX_SEGMENT_CARDINALITY {
        col_state.disabled = true;
        col_state.counts.clear();
        false
    } else {
        col_state.counts.insert(val.to_owned(), delta);
        true
    }
}

fn disable_segment_col(col_state: &mut SegmentColState) {
    col_state.disabled = true;
    col_state.counts.clear();
}

fn accumulate_segment_str<'a>(
    col_state: &mut SegmentColState,
    len: usize,
    mut get: impl FnMut(usize) -> Option<&'a str>,
) {
    for row in 0..len {
        let val = get(row).unwrap_or("NULL");
        if val.len() > 256 {
            disable_segment_col(col_state);
            return;
        }
        if !record_segment_str(col_state, val, 1) {
            return;
        }
    }
}

fn accumulate_segment_prim<T>(
    col_state: &mut SegmentColState,
    arr: &dyn Array,
    scratch: &mut String,
) where
    T: arrow_array::ArrowPrimitiveType,
    T::Native: std::fmt::Display,
{
    use std::fmt::Write as _;

    let Some(pa) = arr
        .as_any()
        .downcast_ref::<arrow_array::PrimitiveArray<T>>()
    else {
        disable_segment_col(col_state);
        return;
    };
    let nc = pa.null_count();
    for row in 0..pa.len() {
        if nc > 0 && pa.is_null(row) {
            if !record_segment_str(col_state, "NULL", 1) {
                return;
            }
            continue;
        }
        scratch.clear();
        if write!(scratch, "{}", pa.value(row)).is_err()
            || !record_segment_str(col_state, scratch.as_str(), 1)
        {
            return;
        }
    }
}

fn accumulate_segment_dict<K: ArrowDictionaryKeyType>(
    col_state: &mut SegmentColState,
    arr: &dyn Array,
) {
    let Some(dict) = arr.as_any().downcast_ref::<DictionaryArray<K>>() else {
        disable_segment_col(col_state);
        return;
    };
    let n = dict.len();
    let values = dict.values();
    let mut idx_counts = vec![0u64; values.len()];
    let mut null_cnt = 0u64;
    let keys = dict.keys();
    if keys.null_count() == 0 {
        for &k in keys.values() {
            if let Some(slot) = idx_counts.get_mut(k.as_usize()) {
                *slot += 1;
            } else {
                disable_segment_col(col_state);
                return;
            }
        }
    } else {
        for row in 0..n {
            if keys.is_null(row) {
                null_cnt += 1;
            } else if let Some(slot) = idx_counts.get_mut(keys.value(row).as_usize()) {
                *slot += 1;
            } else {
                disable_segment_col(col_state);
                return;
            }
        }
    }
    if null_cnt > 0 && !record_segment_str(col_state, "NULL", null_cnt) {
        return;
    }
    for (idx, &cnt) in idx_counts.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        let Some(formatted) = format_segment_scalar(values.as_ref(), idx) else {
            disable_segment_col(col_state);
            return;
        };
        if !record_segment_str(col_state, &formatted, cnt) {
            return;
        }
    }
}

fn accumulate_segment_array(
    col_state: &mut SegmentColState,
    arr: &dyn Array,
    scratch: &mut String,
) {
    match arr.data_type() {
        DataType::Utf8 => {
            let Some(sa) = arr.as_any().downcast_ref::<StringArray>() else {
                disable_segment_col(col_state);
                return;
            };
            let nc = sa.null_count();
            accumulate_segment_str(col_state, sa.len(), |r| {
                if nc > 0 && sa.is_null(r) {
                    None
                } else {
                    Some(sa.value(r))
                }
            });
        }
        DataType::LargeUtf8 => {
            let Some(sa) = arr.as_any().downcast_ref::<LargeStringArray>() else {
                disable_segment_col(col_state);
                return;
            };
            let nc = sa.null_count();
            accumulate_segment_str(col_state, sa.len(), |r| {
                if nc > 0 && sa.is_null(r) {
                    None
                } else {
                    Some(sa.value(r))
                }
            });
        }
        DataType::Utf8View => {
            let Some(sa) = arr.as_any().downcast_ref::<StringViewArray>() else {
                disable_segment_col(col_state);
                return;
            };
            let nc = sa.null_count();
            accumulate_segment_str(col_state, sa.len(), |r| {
                if nc > 0 && sa.is_null(r) {
                    None
                } else {
                    Some(sa.value(r))
                }
            });
        }
        DataType::Boolean => {
            let Some(ba) = arr.as_any().downcast_ref::<BooleanArray>() else {
                disable_segment_col(col_state);
                return;
            };
            let (mut t_cnt, mut f_cnt, mut n_cnt) = (0u64, 0u64, 0u64);
            if ba.null_count() == 0 {
                for row in 0..ba.len() {
                    if ba.value(row) {
                        t_cnt += 1;
                    } else {
                        f_cnt += 1;
                    }
                }
            } else {
                for row in 0..ba.len() {
                    if ba.is_null(row) {
                        n_cnt += 1;
                    } else if ba.value(row) {
                        t_cnt += 1;
                    } else {
                        f_cnt += 1;
                    }
                }
            }
            let _ = record_segment_str(col_state, "NULL", n_cnt)
                && record_segment_str(col_state, "true", t_cnt)
                && record_segment_str(col_state, "false", f_cnt);
        }
        DataType::Int8 => {
            accumulate_segment_prim::<arrow_array::types::Int8Type>(col_state, arr, scratch);
        }
        DataType::Int16 => {
            accumulate_segment_prim::<arrow_array::types::Int16Type>(col_state, arr, scratch);
        }
        DataType::Int32 => accumulate_segment_prim::<Int32Type>(col_state, arr, scratch),
        DataType::Int64 => accumulate_segment_prim::<Int64Type>(col_state, arr, scratch),
        DataType::UInt8 => accumulate_segment_prim::<UInt8Type>(col_state, arr, scratch),
        DataType::UInt16 => accumulate_segment_prim::<UInt16Type>(col_state, arr, scratch),
        DataType::UInt32 => accumulate_segment_prim::<UInt32Type>(col_state, arr, scratch),
        DataType::UInt64 => accumulate_segment_prim::<UInt64Type>(col_state, arr, scratch),
        DataType::Date32 => {
            accumulate_segment_prim::<arrow_array::types::Date32Type>(col_state, arr, scratch);
        }
        DataType::Dictionary(key_dt, _) => match key_dt.as_ref() {
            DataType::Int8 => accumulate_segment_dict::<Int8Type>(col_state, arr),
            DataType::Int16 => accumulate_segment_dict::<Int16Type>(col_state, arr),
            DataType::Int32 => accumulate_segment_dict::<Int32Type>(col_state, arr),
            DataType::Int64 => accumulate_segment_dict::<Int64Type>(col_state, arr),
            DataType::UInt8 => accumulate_segment_dict::<UInt8Type>(col_state, arr),
            DataType::UInt16 => accumulate_segment_dict::<UInt16Type>(col_state, arr),
            DataType::UInt32 => accumulate_segment_dict::<UInt32Type>(col_state, arr),
            DataType::UInt64 => accumulate_segment_dict::<UInt64Type>(col_state, arr),
            _ => disable_segment_col(col_state),
        },
        _ => disable_segment_col(col_state),
    }
}

fn format_segment_scalar(arr: &dyn Array, row: usize) -> Option<String> {
    if row >= arr.len() || arr.is_null(row) {
        return Some("NULL".to_owned());
    }
    match arr.data_type() {
        DataType::Utf8 => {
            let s = arr.as_any().downcast_ref::<StringArray>()?.value(row);
            if s.len() > 256 {
                None
            } else {
                Some(s.to_owned())
            }
        }
        DataType::LargeUtf8 => {
            let s = arr.as_any().downcast_ref::<LargeStringArray>()?.value(row);
            if s.len() > 256 {
                None
            } else {
                Some(s.to_owned())
            }
        }
        DataType::Utf8View => {
            let s = arr.as_any().downcast_ref::<StringViewArray>()?.value(row);
            if s.len() > 256 {
                None
            } else {
                Some(s.to_owned())
            }
        }
        DataType::Boolean => Some(
            arr.as_any()
                .downcast_ref::<BooleanArray>()?
                .value(row)
                .to_string(),
        ),
        DataType::Int8 => Some(
            arr.as_any()
                .downcast_ref::<Int8Array>()?
                .value(row)
                .to_string(),
        ),
        DataType::Int16 => Some(
            arr.as_any()
                .downcast_ref::<Int16Array>()?
                .value(row)
                .to_string(),
        ),
        DataType::Int32 => Some(
            arr.as_any()
                .downcast_ref::<Int32Array>()?
                .value(row)
                .to_string(),
        ),
        DataType::Int64 => Some(
            arr.as_any()
                .downcast_ref::<Int64Array>()?
                .value(row)
                .to_string(),
        ),
        DataType::UInt8 => Some(
            arr.as_any()
                .downcast_ref::<UInt8Array>()?
                .value(row)
                .to_string(),
        ),
        DataType::UInt16 => Some(
            arr.as_any()
                .downcast_ref::<UInt16Array>()?
                .value(row)
                .to_string(),
        ),
        DataType::UInt32 => Some(
            arr.as_any()
                .downcast_ref::<UInt32Array>()?
                .value(row)
                .to_string(),
        ),
        DataType::UInt64 => Some(
            arr.as_any()
                .downcast_ref::<UInt64Array>()?
                .value(row)
                .to_string(),
        ),
        DataType::Date32 => Some(
            arr.as_any()
                .downcast_ref::<Date32Array>()?
                .value(row)
                .to_string(),
        ),
        DataType::Dictionary(key_dt, _) => match key_dt.as_ref() {
            DataType::Int8 => format_dict_segment_scalar::<Int8Type>(arr, row),
            DataType::Int16 => format_dict_segment_scalar::<Int16Type>(arr, row),
            DataType::Int32 => format_dict_segment_scalar::<Int32Type>(arr, row),
            DataType::Int64 => format_dict_segment_scalar::<Int64Type>(arr, row),
            DataType::UInt8 => format_dict_segment_scalar::<UInt8Type>(arr, row),
            DataType::UInt16 => format_dict_segment_scalar::<UInt16Type>(arr, row),
            DataType::UInt32 => format_dict_segment_scalar::<UInt32Type>(arr, row),
            DataType::UInt64 => format_dict_segment_scalar::<UInt64Type>(arr, row),
            _ => None,
        },
        _ => None,
    }
}

fn format_dict_segment_scalar<K: ArrowDictionaryKeyType>(
    arr: &dyn Array,
    row: usize,
) -> Option<String> {
    let dict = arr.as_any().downcast_ref::<DictionaryArray<K>>()?;
    let idx = dict.keys().value(row).as_usize();
    format_segment_scalar(dict.values().as_ref(), idx)
}

fn compute_segment_attribution(
    seg_baseline: Option<&SegmentBaselineTracker>,
    surviving_cols: &[&SegmentColState],
    mod_counts: &[HashMap<String, u64>],
    evaluated_pairs: u64,
) -> Vec<SegmentAttribution> {
    let Some(baseline) = seg_baseline else {
        return Vec::new();
    };
    if evaluated_pairs == 0 || baseline.total_rows == 0 || surviving_cols.is_empty() {
        return Vec::new();
    }

    let total_eval = evaluated_pairs as f64;
    let total_base = baseline.total_rows as f64;
    let mut out = Vec::new();

    for (seg_idx, col_state) in surviving_cols.iter().enumerate() {
        for (value, &seg_count) in &mod_counts[seg_idx] {
            if seg_count < 10 {
                continue;
            }
            let support = seg_count as f64 / total_eval;
            if support < 0.05 {
                continue;
            }
            let base_count = col_state.counts.get(value).copied().unwrap_or(0);
            let baseline_share = if base_count == 0 {
                1.0 / total_base
            } else {
                base_count as f64 / total_base
            };
            if baseline_share <= 0.0 {
                continue;
            }
            let lift = support / baseline_share;
            if lift < 1.5 {
                continue;
            }
            let b = baseline_share.clamp(1e-12, 1.0);
            let s = support.clamp(1e-12, 1.0);
            let js_surprise = 0.5 * (b * (2.0 * b / (b + s)).ln() + s * (2.0 * s / (b + s)).ln());
            out.push(SegmentAttribution {
                kind: SampleKind::Modified,
                column: col_state.canonical_name.clone(),
                value: value.clone(),
                segment_count: seg_count,
                support_pct: support * 100.0,
                baseline_pct: baseline_share * 100.0,
                lift,
                js_surprise,
            });
        }
    }

    out.sort_by(|a, b| {
        b.js_surprise
            .total_cmp(&a.js_surprise)
            .then_with(|| a.column.cmp(&b.column))
            .then_with(|| a.value.cmp(&b.value))
    });
    out.truncate(3);
    out
}

fn extract_default_null_and_f64(scalar: &DefaultScalar) -> (bool, Option<f64>) {
    match scalar {
        DefaultScalar::Null => (true, None),
        DefaultScalar::Int(v) => (false, Some(*v as f64)),
        DefaultScalar::UInt(v) => (false, Some(*v as f64)),
        DefaultScalar::Float32(v) => (false, v.is_finite().then(|| f64::from(*v))),
        DefaultScalar::Float64(v) => (false, v.is_finite().then_some(*v)),
        DefaultScalar::Decimal { unscaled, scale } => {
            (false, decimal_i256_to_f64(*unscaled, *scale))
        }
        _ => (false, None),
    }
}

fn extract_cell_null_and_f64(
    src: &ColumnAlignSource,
    batch: &RecordBatch,
    row: usize,
) -> (bool, Option<f64>) {
    match src {
        ColumnAlignSource::Default(scalar) => extract_default_null_and_f64(scalar),
        ColumnAlignSource::Present { field_name, .. } => {
            let Some(arr) = batch.column_by_name(field_name) else {
                return (true, None);
            };
            if row >= arr.len() || arr.is_null(row) {
                return (true, None);
            }
            (false, arrow_cell_to_f64(arr.as_ref(), row))
        }
    }
}

fn decimal_i256_to_f64(unscaled: i256, scale: i8) -> Option<f64> {
    let f: f64 = unscaled.to_string().parse().ok()?;
    let scaled = f * 10_f64.powi(-i32::from(scale));
    scaled.is_finite().then_some(scaled)
}

fn arrow_cell_to_f64(arr: &dyn Array, row: usize) -> Option<f64> {
    match arr.data_type() {
        DataType::Int8 => Some(f64::from(
            arr.as_any().downcast_ref::<Int8Array>()?.value(row),
        )),
        DataType::Int16 => Some(f64::from(
            arr.as_any().downcast_ref::<Int16Array>()?.value(row),
        )),
        DataType::Int32 => Some(f64::from(
            arr.as_any().downcast_ref::<Int32Array>()?.value(row),
        )),
        DataType::Int64 => Some(arr.as_any().downcast_ref::<Int64Array>()?.value(row) as f64),
        DataType::UInt8 => Some(f64::from(
            arr.as_any().downcast_ref::<UInt8Array>()?.value(row),
        )),
        DataType::UInt16 => Some(f64::from(
            arr.as_any().downcast_ref::<UInt16Array>()?.value(row),
        )),
        DataType::UInt32 => Some(f64::from(
            arr.as_any().downcast_ref::<UInt32Array>()?.value(row),
        )),
        DataType::UInt64 => Some(arr.as_any().downcast_ref::<UInt64Array>()?.value(row) as f64),
        DataType::Float16 => Some(f64::from(
            arr.as_any()
                .downcast_ref::<Float16Array>()?
                .value(row)
                .to_f32(),
        )),
        DataType::Float32 => Some(f64::from(
            arr.as_any().downcast_ref::<Float32Array>()?.value(row),
        )),
        DataType::Float64 => Some(arr.as_any().downcast_ref::<Float64Array>()?.value(row)),
        DataType::Decimal32(_, scale) => {
            let v = arr.as_any().downcast_ref::<Decimal32Array>()?.value(row);
            let scaled = f64::from(v) * 10_f64.powi(-i32::from(*scale));
            scaled.is_finite().then_some(scaled)
        }
        DataType::Decimal64(_, scale) => {
            let v = arr.as_any().downcast_ref::<Decimal64Array>()?.value(row);
            let scaled = (v as f64) * 10_f64.powi(-i32::from(*scale));
            scaled.is_finite().then_some(scaled)
        }
        DataType::Decimal128(_, scale) => {
            let v = arr.as_any().downcast_ref::<Decimal128Array>()?.value(row);
            let scaled = (v as f64) * 10_f64.powi(-i32::from(*scale));
            scaled.is_finite().then_some(scaled)
        }
        DataType::Decimal256(_, scale) => {
            let v = arr.as_any().downcast_ref::<Decimal256Array>()?.value(row);
            decimal_i256_to_f64(v, *scale)
        }
        _ => None,
    }
}

fn is_transition_data_type(dt: &DataType) -> bool {
    match dt {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Boolean => true,
        DataType::Dictionary(_, val_dt) => matches!(
            val_dt.as_ref(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ),
        _ => false,
    }
}

fn is_transition_align_side(src: &ColumnAlignSource, schema: &Schema) -> bool {
    match src {
        ColumnAlignSource::Present { field_name, .. } => schema
            .field_with_name(field_name)
            .is_ok_and(|f| is_transition_data_type(f.data_type())),
        ColumnAlignSource::Default(scalar) => {
            matches!(scalar, DefaultScalar::String(_) | DefaultScalar::Bool(_))
        }
    }
}

fn is_aligned_transition_column(
    col: &AlignedColumn,
    left_schema: &Schema,
    right_schema: &Schema,
) -> bool {
    is_transition_align_side(&col.left, left_schema)
        || is_transition_align_side(&col.right, right_schema)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => s[..idx].to_owned(),
        None => s.to_owned(),
    }
}

#[derive(Debug, Clone, Default)]
struct TransitionAccumulator {
    counts: BTreeMap<(String, String), u64>,
    truncated: bool,
}

impl TransitionAccumulator {
    fn record(&mut self, from_raw: &str, to_raw: &str) {
        let from_val = truncate_chars(from_raw, TRANSITION_VAL_MAX_CHARS);
        let to_val = truncate_chars(to_raw, TRANSITION_VAL_MAX_CHARS);
        if let Some(cnt) = self.counts.get_mut(&(from_val.clone(), to_val.clone())) {
            *cnt = cnt.saturating_add(1);
            return;
        }
        if self.counts.len() >= MAX_TRANSITIONS_PER_COL {
            self.truncated = true;
            return;
        }
        self.counts.insert((from_val, to_val), 1);
    }
}

fn finalize_transition_matrix(
    value_columns: &[AlignedColumn],
    col_details_acc: &[ColDetailAcc],
    transition_accs: Vec<TransitionAccumulator>,
) -> Vec<ColumnTransitionSummary> {
    let mut out = Vec::new();
    for (col_idx, acc) in transition_accs.into_iter().enumerate() {
        if acc.counts.is_empty() {
            continue;
        }
        let total_modified = col_details_acc
            .get(col_idx)
            .map_or(0, |d| d.modified_count)
            .max(acc.counts.values().copied().sum::<u64>());
        let mut pairs: Vec<TransitionPair> = acc
            .counts
            .into_iter()
            .map(|((from_val, to_val), count)| TransitionPair {
                from_val,
                to_val,
                count,
                pct_of_modified: if total_modified > 0 {
                    (count as f64 / total_modified as f64) * 100.0
                } else {
                    0.0
                },
            })
            .collect();
        pairs.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| a.from_val.cmp(&b.from_val))
                .then_with(|| a.to_val.cmp(&b.to_val))
        });
        if pairs.len() > TOP_K_TRANSITIONS {
            pairs.truncate(TOP_K_TRANSITIONS);
        }
        out.push(ColumnTransitionSummary {
            column: value_columns[col_idx].canonical_name.clone(),
            total_modified,
            pairs,
            truncated: acc.truncated,
        });
    }
    out.sort_by(|a, b| {
        b.total_modified
            .cmp(&a.total_modified)
            .then_with(|| a.column.cmp(&b.column))
    });
    out
}

fn is_shapley_numeric_type(dt: &DataType) -> bool {
    matches!(
        dt,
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
            | DataType::Decimal256(_, _)
    )
}

fn is_numeric_align_side(src: &ColumnAlignSource, schema: &Schema) -> bool {
    match src {
        ColumnAlignSource::Present { field_name, .. } => schema
            .field_with_name(field_name)
            .is_ok_and(|f| is_shapley_numeric_type(f.data_type())),
        ColumnAlignSource::Default(scalar) => matches!(
            scalar,
            DefaultScalar::Int(_)
                | DefaultScalar::UInt(_)
                | DefaultScalar::Float32(_)
                | DefaultScalar::Float64(_)
                | DefaultScalar::Decimal { .. }
        ),
    }
}

#[derive(Debug, Clone, Default)]
struct SliceMultiAccum {
    row_count: u64,
    welfords: Vec<WelfordState>,
}

struct ShapleySideState {
    dim_maps: Vec<BTreeMap<String, SliceMultiAccum>>,
    dim_guards: Vec<StateBudgetGuard>,
    overflowed: Vec<bool>,
    global_welfords: Vec<WelfordState>,
    global_non_finite: Vec<bool>,
}

async fn stream_shapley_side(
    source: &dyn LakeSource,
    proj_cols: Vec<String>,
    use_left: bool,
    dim_cols: &[&AlignedColumn],
    metric_cols: &[(&AlignedColumn, bool)],
    opts: &DiffOptions,
) -> Result<ShapleySideState> {
    let mut scan_opts = ScanOptions::with_budget(Arc::clone(&opts.budget));
    if !proj_cols.is_empty() {
        scan_opts.projected_columns = Some(proj_cols);
    }
    scan_opts.force_path = opts.test_force_path;

    let mut rx = source.open_scan(scan_opts)?;
    let mut dim_guards: Vec<StateBudgetGuard> = (0..dim_cols.len())
        .map(|_| StateBudgetGuard::new(Arc::clone(&opts.budget)))
        .collect();
    let mut dim_maps: Vec<BTreeMap<String, SliceMultiAccum>> =
        vec![BTreeMap::new(); dim_cols.len()];
    let mut overflowed = vec![false; dim_cols.len()];
    let mut global_welfords = vec![WelfordState::default(); metric_cols.len()];
    let mut global_non_finite = vec![false; metric_cols.len()];
    let per_slice_welford_bytes = metric_cols.len() * (std::mem::size_of::<WelfordState>() + 32);

    while let Some(item) = rx.recv().await {
        let batch = item?;
        let n_rows = batch.num_rows();
        for row in 0..n_rows {
            let mut row_vals: Vec<(bool, Option<f64>)> = Vec::with_capacity(metric_cols.len());
            for (m_idx, (m_col, _)) in metric_cols.iter().enumerate() {
                let src = if use_left { &m_col.left } else { &m_col.right };
                let (is_null, val_opt) = extract_cell_null_and_f64(src, &batch, row);
                if let Some(v) = val_opt {
                    if !v.is_finite() {
                        global_non_finite[m_idx] = true;
                    }
                    global_welfords[m_idx].update(v);
                } else if is_null {
                    global_welfords[m_idx].inc_null();
                }
                row_vals.push((is_null, val_opt));
            }

            for (d_idx, d_col) in dim_cols.iter().enumerate() {
                if overflowed[d_idx] {
                    continue;
                }
                let src = if use_left { &d_col.left } else { &d_col.right };
                let slice_key = format_align_source(src, &batch, row);
                if !dim_maps[d_idx].contains_key(&slice_key) {
                    if dim_maps[d_idx].len() >= MAX_SHAPLEY_SLICES_PER_DIM {
                        overflowed[d_idx] = true;
                        dim_maps[d_idx].clear();
                        dim_guards[d_idx].release_all();
                        continue;
                    }
                    let est_bytes = slice_key.len() + 64 + per_slice_welford_bytes;
                    if !dim_guards[d_idx].try_reserve(est_bytes) {
                        overflowed[d_idx] = true;
                        dim_maps[d_idx].clear();
                        dim_guards[d_idx].release_all();
                        continue;
                    }
                    dim_maps[d_idx].insert(
                        slice_key.clone(),
                        SliceMultiAccum {
                            row_count: 0,
                            welfords: vec![WelfordState::default(); metric_cols.len()],
                        },
                    );
                }
                if let Some(entry) = dim_maps[d_idx].get_mut(&slice_key) {
                    entry.row_count = entry.row_count.saturating_add(1);
                    for (m_idx, &(is_null, val_opt)) in row_vals.iter().enumerate() {
                        if let Some(v) = val_opt {
                            entry.welfords[m_idx].update(v);
                        } else if is_null {
                            entry.welfords[m_idx].inc_null();
                        }
                    }
                }
            }
        }
    }

    Ok(ShapleySideState {
        dim_maps,
        dim_guards,
        overflowed,
        global_welfords,
        global_non_finite,
    })
}

fn collect_side_proj_cols(
    dim_cols: &[&AlignedColumn],
    metric_cols: &[(&AlignedColumn, bool)],
    use_left: bool,
) -> Vec<String> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut cols = Vec::new();
    for col in dim_cols
        .iter()
        .copied()
        .chain(metric_cols.iter().map(|(c, _)| *c))
    {
        let src = if use_left { &col.left } else { &col.right };
        if let ColumnAlignSource::Present { field_name, .. } = src
            && seen.insert(field_name.as_str())
        {
            cols.push(field_name.clone());
        }
    }
    cols
}

struct ShapleySide<'a> {
    source: &'a dyn LakeSource,
    schema: &'a Schema,
}

async fn run_shapley_and_sum_observer(
    left: ShapleySide<'_>,
    right: ShapleySide<'_>,
    plan: &SchemaAlignmentPlan,
    opts: &DiffOptions,
    shapley_enabled: bool,
    sum_delta_cols: &[String],
) -> Result<(
    Vec<DimensionAttributionReport>,
    BTreeMap<String, (f64, f64)>,
)> {
    let mut dim_cols: Vec<&AlignedColumn> = Vec::new();
    if shapley_enabled {
        for col in &plan.value_columns {
            if dim_cols.len() >= MAX_SHAPLEY_DIMS {
                break;
            }
            if is_aligned_transition_column(col, left.schema, right.schema) {
                dim_cols.push(col);
            }
        }
    }

    let mut metric_cols: Vec<(&AlignedColumn, bool)> = Vec::new();
    let mut seen_metrics: HashSet<&str> = HashSet::new();
    if shapley_enabled {
        for col in &plan.value_columns {
            if metric_cols.len() >= MAX_SHAPLEY_METRICS {
                break;
            }
            if is_numeric_align_side(&col.left, left.schema)
                || is_numeric_align_side(&col.right, right.schema)
            {
                seen_metrics.insert(col.canonical_name.as_str());
                metric_cols.push((col, true));
            }
        }
    }

    for col_name in sum_delta_cols {
        if seen_metrics.contains(col_name.as_str()) {
            continue;
        }
        if let Some(col) = plan
            .value_columns
            .iter()
            .chain(plan.key_columns.iter())
            .find(|c| c.canonical_name == *col_name)
            && (is_numeric_align_side(&col.left, left.schema)
                || is_numeric_align_side(&col.right, right.schema))
        {
            seen_metrics.insert(col.canonical_name.as_str());
            metric_cols.push((col, false));
        }
    }

    if dim_cols.is_empty() && metric_cols.is_empty() {
        return Ok((Vec::new(), BTreeMap::new()));
    }

    let left_proj = collect_side_proj_cols(&dim_cols, &metric_cols, true);
    let right_proj = collect_side_proj_cols(&dim_cols, &metric_cols, false);

    let (left_res, right_res) = tokio::try_join!(
        stream_shapley_side(left.source, left_proj, true, &dim_cols, &metric_cols, opts),
        stream_shapley_side(
            right.source,
            right_proj,
            false,
            &dim_cols,
            &metric_cols,
            opts
        ),
    )?;
    let _ = (&left_res.dim_guards, &right_res.dim_guards);

    let mut global_metric_sums = BTreeMap::new();
    for (m_idx, (m_col, _)) in metric_cols.iter().enumerate() {
        let lw = &left_res.global_welfords[m_idx];
        let rw = &right_res.global_welfords[m_idx];
        let l_sum = if left_res.global_non_finite[m_idx] {
            f64::NAN
        } else {
            lw.exact_sum()
        };
        let r_sum = if right_res.global_non_finite[m_idx] {
            f64::NAN
        } else {
            rw.exact_sum()
        };
        global_metric_sums.insert(m_col.canonical_name.clone(), (l_sum, r_sum));
    }

    let mut shapley_attributions = Vec::new();
    if shapley_enabled {
        let to_slice_map = |side_map: &BTreeMap<String, SliceMultiAccum>,
                            m_idx: Option<usize>|
         -> BTreeMap<String, SliceAccum> {
            side_map
                .iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        SliceAccum {
                            row_count: v.row_count,
                            welford: m_idx
                                .map_or_else(WelfordState::default, |i| v.welfords[i].clone()),
                        },
                    )
                })
                .collect()
        };
        for (d_idx, d_col) in dim_cols.iter().enumerate() {
            if left_res.overflowed[d_idx] || right_res.overflowed[d_idx] {
                shapley_attributions.push(DimensionAttributionReport {
                    dimension: d_col.canonical_name.clone(),
                    metric_col: None,
                    metric: ShapleyMetric::Count,
                    delta_total: 0.0,
                    residual: 0.0,
                    simpson_flag: false,
                    overflowed: true,
                    status_unknown: true,
                    slices: Vec::new(),
                });
                continue;
            }
            let l_count_map = to_slice_map(&left_res.dim_maps[d_idx], None);
            let r_count_map = to_slice_map(&right_res.dim_maps[d_idx], None);
            shapley_attributions.push(decompose_dimension_midpoint(
                &d_col.canonical_name,
                None,
                ShapleyMetric::Count,
                &l_count_map,
                &r_count_map,
            ));

            for (m_idx, (m_col, include_in_shapley)) in metric_cols.iter().enumerate() {
                if !include_in_shapley {
                    continue;
                }
                let l_m_map = to_slice_map(&left_res.dim_maps[d_idx], Some(m_idx));
                let r_m_map = to_slice_map(&right_res.dim_maps[d_idx], Some(m_idx));
                for metric in [
                    ShapleyMetric::Sum,
                    ShapleyMetric::Avg,
                    ShapleyMetric::PopVariance,
                ] {
                    shapley_attributions.push(decompose_dimension_midpoint(
                        &d_col.canonical_name,
                        Some(&m_col.canonical_name),
                        metric,
                        &l_m_map,
                        &r_m_map,
                    ));
                }
            }
        }
    }

    Ok((shapley_attributions, global_metric_sums))
}

struct ExpectationCounts<'a> {
    left_rows: u64,
    right_rows: u64,
    matched_rows: u64,
    acc: &'a DiffAccumulator,
}

fn evaluate_expectations(
    exp: &DiffExpectation,
    counts: ExpectationCounts<'_>,
    column_attribution: &BTreeMap<String, u64>,
    column_attribution_details: &[ColumnAttributionDetail],
    global_metric_sums: &BTreeMap<String, (f64, f64)>,
    evaluated_attr_cols: &HashSet<&str>,
) -> (Vec<RuleResult>, Vec<Finding>, bool) {
    let ExpectationCounts {
        left_rows,
        right_rows,
        matched_rows,
        acc,
    } = counts;
    let mut results = Vec::new();
    let mut findings = Vec::new();
    let mut any_failed = false;

    let mut push_rule =
        |rule_id: &str, column: Option<&str>, passed: bool, failed_count: u64, message: String| {
            if !passed {
                any_failed = true;
                findings.push(Finding {
                    rule_id: rule_id.to_owned(),
                    severity: Severity::Error,
                    column: column.map(str::to_owned),
                    message: message.clone(),
                    location: None,
                });
            }
            results.push(RuleResult {
                duplicate_stats: None,
                duplicate_key_samples: Vec::new(),
                violation_samples: Vec::new(),
                redacted: false,
                rule_id: rule_id.to_owned(),
                column: column.map(str::to_owned),
                passed,
                failed_count,
                message,
            });
        };

    if exp.append_only {
        let violations = acc.removed.saturating_add(acc.modified);
        let passed = violations == 0;
        push_rule(
            "expect.append_only",
            None,
            passed,
            violations,
            format!(
                "append_only={} (removed={}, modified={})",
                if passed { "ok" } else { "violated" },
                acc.removed,
                acc.modified
            ),
        );
    }

    let ratio = if left_rows == 0 {
        if right_rows == 0 { 1.0 } else { f64::INFINITY }
    } else {
        right_rows as f64 / left_rows as f64
    };

    if let Some(min_r) = exp.min_row_count_ratio {
        let passed = ratio >= min_r;
        push_rule(
            "expect.min_row_count_ratio",
            None,
            passed,
            if passed { 0 } else { 1 },
            format!(
                "row_count_ratio={ratio:.6} (right={right_rows}, left={left_rows}) vs min_row_count_ratio={min_r:.6}"
            ),
        );
    }

    if let Some(max_r) = exp.max_row_count_ratio {
        let passed = ratio <= max_r;
        push_rule(
            "expect.max_row_count_ratio",
            None,
            passed,
            if passed { 0 } else { 1 },
            format!(
                "row_count_ratio={ratio:.6} (right={right_rows}, left={left_rows}) vs max_row_count_ratio={max_r:.6}"
            ),
        );
    }

    if let Some(max_rem_pct) = exp.max_removed_pct {
        let rem_pct = if left_rows == 0 {
            0.0
        } else {
            (acc.removed as f64 / left_rows as f64) * 100.0
        };
        let passed = rem_pct <= max_rem_pct;
        push_rule(
            "expect.max_removed_pct",
            None,
            passed,
            if passed { 0 } else { acc.removed },
            format!(
                "removed_pct={rem_pct:.4}% (removed={}) vs max_removed_pct={max_rem_pct:.4}%",
                acc.removed
            ),
        );
    }

    if let Some(max_add_pct) = exp.max_added_pct {
        let add_pct = if left_rows == 0 {
            if acc.added > 0 { 100.0 } else { 0.0 }
        } else {
            (acc.added as f64 / left_rows as f64) * 100.0
        };
        let passed = add_pct <= max_add_pct;
        push_rule(
            "expect.max_added_pct",
            None,
            passed,
            if passed { 0 } else { acc.added },
            format!(
                "added_pct={add_pct:.4}% (added={}) vs max_added_pct={max_add_pct:.4}%",
                acc.added
            ),
        );
    }

    if let Some(max_mod_pct) = exp.max_modified_pct {
        let mod_pct = if left_rows == 0 {
            0.0
        } else {
            (acc.modified as f64 / left_rows as f64) * 100.0
        };
        let passed = mod_pct <= max_mod_pct;
        push_rule(
            "expect.max_modified_pct",
            None,
            passed,
            if passed { 0 } else { acc.modified },
            format!(
                "modified_pct={mod_pct:.4}% (modified={}) vs max_modified_pct={max_mod_pct:.4}%",
                acc.modified
            ),
        );
    }

    for col in &exp.forbid_changes_on {
        if !evaluated_attr_cols.contains(col.as_str()) {
            push_rule(
                "expect.forbid_changes_on",
                Some(col),
                false,
                1,
                format!(
                    "column `{col}` was not evaluated (excluded by --select/--ignore-columns or --keyless)"
                ),
            );
            continue;
        }
        let changed = column_attribution.get(col).copied().unwrap_or(0);
        let passed = changed == 0;
        push_rule(
            "expect.forbid_changes_on",
            Some(col),
            passed,
            changed,
            format!("column `{col}` had {changed} modified cell(s) (forbid_changes_on)"),
        );
    }

    let detail_by_col: HashMap<&str, &ColumnAttributionDetail> = column_attribution_details
        .iter()
        .map(|d| (d.column.as_str(), d))
        .collect();

    for (col, &max_pct) in &exp.max_val_to_null_pct {
        if !evaluated_attr_cols.contains(col.as_str()) {
            push_rule(
                "expect.max_val_to_null_pct",
                Some(col),
                false,
                1,
                format!(
                    "column `{col}` was not evaluated (excluded by --select/--ignore-columns or --keyless)"
                ),
            );
            continue;
        }
        let count = detail_by_col.get(col.as_str()).map_or(0, |d| d.val_to_null);
        let pct = if matched_rows == 0 {
            0.0
        } else {
            (count as f64 / matched_rows as f64) * 100.0
        };
        let passed = pct <= max_pct;
        push_rule(
            "expect.max_val_to_null_pct",
            Some(col),
            passed,
            if passed { 0 } else { count },
            format!(
                "column `{col}` val_to_null_pct={pct:.4}% ({count}/{matched_rows}) vs max={max_pct:.4}%"
            ),
        );
    }

    for (col, &max_pct) in &exp.max_null_to_val_pct {
        if !evaluated_attr_cols.contains(col.as_str()) {
            push_rule(
                "expect.max_null_to_val_pct",
                Some(col),
                false,
                1,
                format!(
                    "column `{col}` was not evaluated (excluded by --select/--ignore-columns or --keyless)"
                ),
            );
            continue;
        }
        let count = detail_by_col.get(col.as_str()).map_or(0, |d| d.null_to_val);
        let pct = if matched_rows == 0 {
            0.0
        } else {
            (count as f64 / matched_rows as f64) * 100.0
        };
        let passed = pct <= max_pct;
        push_rule(
            "expect.max_null_to_val_pct",
            Some(col),
            passed,
            if passed { 0 } else { count },
            format!(
                "column `{col}` null_to_val_pct={pct:.4}% ({count}/{matched_rows}) vs max={max_pct:.4}%"
            ),
        );
    }

    for (col, &max_pct) in &exp.max_sum_delta_pct {
        match global_metric_sums.get(col.as_str()) {
            Some(&(l_sum, r_sum)) if !l_sum.is_finite() || !r_sum.is_finite() => {
                push_rule(
                    "expect.max_sum_delta_pct",
                    Some(col),
                    false,
                    1,
                    format!(
                        "column `{col}` contains non-finite (NaN/Inf) values; cannot evaluate max_sum_delta_pct"
                    ),
                );
            }
            Some(&(l_sum, r_sum)) => {
                let delta_pct = if l_sum.abs() > 0.0 {
                    ((r_sum - l_sum).abs() / l_sum.abs()) * 100.0
                } else if r_sum == 0.0 {
                    0.0
                } else {
                    f64::INFINITY
                };
                let passed = delta_pct <= max_pct;
                push_rule(
                    "expect.max_sum_delta_pct",
                    Some(col),
                    passed,
                    if passed { 0 } else { 1 },
                    format!(
                        "column `{col}` sum_delta_pct={delta_pct:.4}% (left_sum={l_sum:.6}, right_sum={r_sum:.6}) vs max={max_pct:.4}%"
                    ),
                );
            }
            None => {
                push_rule(
                    "expect.max_sum_delta_pct",
                    Some(col),
                    false,
                    1,
                    format!(
                        "column `{col}` not available as a numeric column for max_sum_delta_pct"
                    ),
                );
            }
        }
    }

    for (col, &max_abs) in &exp.max_abs_sum_delta {
        match global_metric_sums.get(col.as_str()) {
            Some(&(l_sum, r_sum)) if !l_sum.is_finite() || !r_sum.is_finite() => {
                push_rule(
                    "expect.max_abs_sum_delta",
                    Some(col),
                    false,
                    1,
                    format!(
                        "column `{col}` contains non-finite (NaN/Inf) values; cannot evaluate max_abs_sum_delta"
                    ),
                );
            }
            Some(&(l_sum, r_sum)) => {
                let abs_delta = (r_sum - l_sum).abs();
                let passed = abs_delta.is_finite() && abs_delta <= max_abs;
                push_rule(
                    "expect.max_abs_sum_delta",
                    Some(col),
                    passed,
                    if passed { 0 } else { 1 },
                    format!(
                        "column `{col}` abs_sum_delta={abs_delta:.6} (left_sum={l_sum:.6}, right_sum={r_sum:.6}) vs max={max_abs:.6}"
                    ),
                );
            }
            None => {
                push_rule(
                    "expect.max_abs_sum_delta",
                    Some(col),
                    false,
                    1,
                    format!(
                        "column `{col}` not available as a numeric column for max_abs_sum_delta"
                    ),
                );
            }
        }
    }

    if let Some(max_mult) = exp.key_multiplicity_max {
        let observed_mult = acc
            .max_key_multiplicity
            .max(if left_rows > 0 || right_rows > 0 {
                1
            } else {
                0
            });
        let passed = observed_mult <= max_mult;
        push_rule(
            "expect.key_multiplicity_max",
            None,
            passed,
            if passed {
                0
            } else {
                acc.duplicate_pk_count.max(1)
            },
            format!("observed key multiplicity={observed_mult} vs key_multiplicity_max={max_mult}"),
        );
    }

    (results, findings, any_failed)
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod expect_fail_closed_tests {
    use super::*;

    #[test]
    fn evaluate_expectations_fails_closed_on_excluded_and_nan_columns() {
        let mut exp = DiffExpectation {
            forbid_changes_on: vec!["secret".to_owned()],
            ..Default::default()
        };
        exp.max_val_to_null_pct.insert("dropped".to_owned(), 0.0);
        exp.max_sum_delta_pct.insert("nan_col".to_owned(), 1.0);
        exp.max_sum_delta_pct.insert("str_col".to_owned(), 5.0);

        let opts = DiffOptions::default();
        let acc = DiffAccumulator::new(&opts);
        let col_attr = BTreeMap::new();
        let mut sums = BTreeMap::new();
        sums.insert("nan_col".to_owned(), (f64::NAN, 10.0));
        let eval_cols = HashSet::new();

        let (results, _, any_failed) = evaluate_expectations(
            &exp,
            ExpectationCounts {
                left_rows: 10,
                right_rows: 10,
                matched_rows: 10,
                acc: &acc,
            },
            &col_attr,
            &[],
            &sums,
            &eval_cols,
        );
        assert!(any_failed);
        assert_eq!(results.len(), 4);
        assert!(results.iter().all(|r| !r.passed));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod keyless_hardening_tests {
    use super::*;
    use arrow_array::{Float64Array, Int64Array};
    use arrow_schema::{DataType, Field, Schema};
    use lakediff_source::open_source;
    use parquet::arrow::ArrowWriter;

    fn write_pq(path: &Path, batch: &RecordBatch) {
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    #[tokio::test]
    async fn keyless_lossy_numeric_is_order_independent_and_intersect_disjoint_fails() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = dir.path().join("l1.parquet");
        let r1 = dir.path().join("r1.parquet");
        let l2 = dir.path().join("l2.parquet");
        let r2 = dir.path().join("r2.parquet");

        let b_l1 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("a", DataType::Int64, false),
                Field::new("b", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
            ],
        )
        .unwrap();
        let b_r1 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("a", DataType::Float64, false),
                Field::new("b", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Float64Array::from(vec![1.0, 2.0])),
                Arc::new(Int64Array::from(vec![10, 20])),
            ],
        )
        .unwrap();
        let b_l2 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("b", DataType::Int64, false),
                Field::new("a", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(Int64Array::from(vec![1, 2])),
            ],
        )
        .unwrap();
        let b_r2 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("b", DataType::Int64, false),
                Field::new("a", DataType::Float64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(Float64Array::from(vec![1.0, 2.0])),
            ],
        )
        .unwrap();
        write_pq(&l1, &b_l1);
        write_pq(&r1, &b_r1);
        write_pq(&l2, &b_l2);
        write_pq(&r2, &b_r2);

        let src_l1 = open_source(&l1.display().to_string()).await.unwrap();
        let src_r1 = open_source(&r1.display().to_string()).await.unwrap();
        let src_l2 = open_source(&l2.display().to_string()).await.unwrap();
        let src_r2 = open_source(&r2.display().to_string()).await.unwrap();

        let opts = DiffOptions {
            keyless: true,
            ..Default::default()
        };
        let rep1 = tier2_diff(Some(src_l1.as_ref()), src_r1.as_ref(), &opts)
            .await
            .unwrap();
        let rep2 = tier2_diff(Some(src_l2.as_ref()), src_r2.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!(rep1.outcome, rep2.outcome);
        assert_eq!(rep1.added, rep2.added);
        assert_eq!(rep1.removed, rep2.removed);
        assert!(rep1.schema_diff.has_lossy_or_tz_warnings());
        assert!(rep2.schema_diff.has_lossy_or_tz_warnings());

        let d_l = dir.path().join("dl.parquet");
        let d_r = dir.path().join("dr.parquet");
        let bd_l = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)])),
            vec![Arc::new(Int64Array::from(vec![1]))],
        )
        .unwrap();
        let bd_r = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("y", DataType::Int64, false)])),
            vec![Arc::new(Int64Array::from(vec![1]))],
        )
        .unwrap();
        write_pq(&d_l, &bd_l);
        write_pq(&d_r, &bd_r);
        let src_dl = open_source(&d_l.display().to_string()).await.unwrap();
        let src_dr = open_source(&d_r.display().to_string()).await.unwrap();
        let intersect_opts = DiffOptions {
            keyless: true,
            schema_mode: SchemaMode::Intersect,
            ..Default::default()
        };
        let err = tier2_diff(Some(src_dl.as_ref()), src_dr.as_ref(), &intersect_opts)
            .await
            .unwrap_err();
        assert!(matches!(err, LakeDiffError::SchemaIncompatible(_)));
    }

    #[tokio::test]
    async fn keyless_overflow_spill_counts_floats_once_and_triage_is_deterministic() {
        let dir = tempfile::tempdir().unwrap();
        let lp = dir.path().join("kl.parquet");
        let rp = dir.path().join("kr.parquet");
        let n_big = 6000usize;
        let l_big: Vec<f64> = (0..n_big).map(|_| -0.0).collect();
        let r_big: Vec<f64> = (0..n_big).map(|i| (i as f64) + 1.0).collect();
        let b_l = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int64, false),
                Field::new("f", DataType::Float64, false),
            ])),
            vec![
                Arc::new(Int64Array::from((0..n_big as i64).collect::<Vec<_>>())),
                Arc::new(Float64Array::from(l_big)),
            ],
        )
        .unwrap();
        let b_r = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int64, false),
                Field::new("f", DataType::Float64, false),
            ])),
            vec![
                Arc::new(Int64Array::from((0..n_big as i64).collect::<Vec<_>>())),
                Arc::new(Float64Array::from(r_big)),
            ],
        )
        .unwrap();
        write_pq(&lp, &b_l);
        write_pq(&rp, &b_r);

        let src_l = open_source(&lp.display().to_string()).await.unwrap();
        let src_r = open_source(&rp.display().to_string()).await.unwrap();
        let opts = DiffOptions {
            keyless: true,
            ..Default::default()
        };
        let rep = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts)
            .await
            .unwrap();
        assert!(rep.spill_triggered);
        assert_eq!(rep.canonicalized_float_count, n_big as u64);

        let tp1 = dir.path().join("triage1.jsonl");
        let tp2 = dir.path().join("triage2.jsonl");
        let b_tl = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)])),
            vec![Arc::new(Int64Array::from((0..20i64).collect::<Vec<_>>()))],
        )
        .unwrap();
        let b_tr = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)])),
            vec![Arc::new(Int64Array::from((10..30i64).collect::<Vec<_>>()))],
        )
        .unwrap();
        let tlp = dir.path().join("tl.parquet");
        let trp = dir.path().join("tr.parquet");
        write_pq(&tlp, &b_tl);
        write_pq(&trp, &b_tr);
        let tsrc_l = open_source(&tlp.display().to_string()).await.unwrap();
        let tsrc_r = open_source(&trp.display().to_string()).await.unwrap();

        let opts_t1 = DiffOptions {
            keyless: true,
            write_triage_pack: Some(tp1.clone()),
            triage_limit: 5,
            ..Default::default()
        };
        let opts_t2 = DiffOptions {
            keyless: true,
            write_triage_pack: Some(tp2.clone()),
            triage_limit: 5,
            ..Default::default()
        };
        tier2_diff(Some(tsrc_l.as_ref()), tsrc_r.as_ref(), &opts_t1)
            .await
            .unwrap();
        tier2_diff(Some(tsrc_l.as_ref()), tsrc_r.as_ref(), &opts_t2)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&tp1).unwrap(), std::fs::read(&tp2).unwrap());
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod page_skip_and_triage_hardening_tests {
    use super::*;
    use arrow_array::{ArrayRef, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use lakediff_source::open_source;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    fn write_multipage(path: &Path, ids: &[i64], regions: &[&str], vals: &[Option<&str>]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("region", DataType::Utf8, false),
            Field::new("val", DataType::Utf8, true),
        ]));
        let props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_data_page_size_limit(256)
            .set_data_page_row_count_limit(50)
            .build();
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(StringArray::from(regions.to_vec())),
                Arc::new(StringArray::from(vals.to_vec())),
            ],
        )
        .unwrap();
        for start in (0..batch.num_rows()).step_by(50) {
            writer
                .write(&batch.slice(start, (batch.num_rows() - start).min(50)))
                .unwrap();
        }
        writer.close().unwrap();
    }

    #[tokio::test]
    async fn page_skip_preserves_exact_segment_baseline_shares() {
        let dir = tempfile::tempdir().unwrap();
        let lp = dir.path().join("ps_l.parquet");
        let rp = dir.path().join("ps_r.parquet");
        let n = 1000usize;
        let ids: Vec<i64> = (0..n as i64).collect();
        let regions: Vec<&str> = (0..n).map(|i| if i < 900 { "us" } else { "eu" }).collect();
        let l_vals_owned: Vec<String> = (0..n).map(|i| format!("v_{i:04}")).collect();
        let r_vals_owned: Vec<String> = (0..n)
            .map(|i| {
                if i >= 980 {
                    format!("changed_{i:04}")
                } else {
                    format!("v_{i:04}")
                }
            })
            .collect();
        let l_vals: Vec<Option<&str>> = l_vals_owned.iter().map(|s| Some(s.as_str())).collect();
        let r_vals: Vec<Option<&str>> = r_vals_owned.iter().map(|s| Some(s.as_str())).collect();
        write_multipage(&lp, &ids, &regions, &l_vals);
        write_multipage(&rp, &ids, &regions, &r_vals);

        let src_l = open_source(&lp.display().to_string()).await.unwrap();
        let src_r = open_source(&rp.display().to_string()).await.unwrap();

        let opts_skip = DiffOptions {
            key_columns: vec!["id".to_owned()],
            ..Default::default()
        };
        let opts_full = DiffOptions {
            key_columns: vec!["id".to_owned()],
            disable_content_pruning: true,
            ..Default::default()
        };
        let rep_skip = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts_skip)
            .await
            .unwrap();
        let rep_full = tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts_full)
            .await
            .unwrap();
        assert!(
            rep_skip
                .page_skip
                .as_ref()
                .is_some_and(|p| p.rows_skipped > 0)
        );
        assert_eq!(rep_skip.segment_attribution, rep_full.segment_attribution);
        assert!(!rep_skip.segment_attribution.is_empty());
        assert!((rep_skip.segment_attribution[0].baseline_pct - 10.0).abs() < 0.01);
        assert!((rep_skip.segment_attribution[0].lift - 10.0).abs() < 0.01);
    }

    #[tokio::test]
    async fn wide_table_triage_emits_val_to_null_and_canonical_modified_pk_hash() {
        let dir = tempfile::tempdir().unwrap();
        let lp = dir.path().join("wide_l.parquet");
        let rp = dir.path().join("wide_r.parquet");
        let rp_perm = dir.path().join("wide_r_perm.parquet");
        let lp_perm = dir.path().join("wide_l_perm.parquet");

        let mut l_fields = vec![Field::new("id", DataType::Int64, false)];
        let mut r_fields = vec![Field::new("id", DataType::Int64, false)];
        for i in 0..45 {
            l_fields.push(Field::new(format!("c_{i}"), DataType::Utf8, true));
            if i != 0 {
                r_fields.push(Field::new(format!("c_{i}"), DataType::Utf8, true));
            }
        }
        let l_schema = Arc::new(Schema::new(l_fields));
        let r_schema = Arc::new(Schema::new(r_fields));

        let make_cols = |n_cols: usize, ids: Vec<i64>, c0_vals: Vec<&str>| -> Vec<ArrayRef> {
            let mut cols: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(ids))];
            for c in 0..n_cols {
                if c == 0 {
                    cols.push(Arc::new(StringArray::from(c0_vals.clone())));
                } else {
                    cols.push(Arc::new(StringArray::from(vec!["same", "same"])));
                }
            }
            cols
        };
        let mut r_cols: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(vec![100, 200]))];
        let mut r_cols_perm: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(vec![200, 100]))];
        for _ in 1..45 {
            r_cols.push(Arc::new(StringArray::from(vec!["same", "same"])));
            r_cols_perm.push(Arc::new(StringArray::from(vec!["same", "same"])));
        }

        let b_l = RecordBatch::try_new(
            Arc::clone(&l_schema),
            make_cols(45, vec![100, 200], vec!["non_null_a", "non_null_b"]),
        )
        .unwrap();
        let b_l_perm = RecordBatch::try_new(
            l_schema,
            make_cols(45, vec![200, 100], vec!["non_null_b", "non_null_a"]),
        )
        .unwrap();
        let b_r = RecordBatch::try_new(Arc::clone(&r_schema), r_cols).unwrap();
        let b_r_perm = RecordBatch::try_new(r_schema, r_cols_perm).unwrap();

        let write_one = |p: &Path, b: &RecordBatch| {
            let f = std::fs::File::create(p).unwrap();
            let mut w = ArrowWriter::try_new(f, b.schema(), None).unwrap();
            w.write(b).unwrap();
            w.close().unwrap();
        };
        write_one(&lp, &b_l);
        write_one(&rp, &b_r);
        write_one(&lp_perm, &b_l_perm);
        write_one(&rp_perm, &b_r_perm);

        let tp1 = dir.path().join("t1.jsonl");
        let tp2 = dir.path().join("t2.jsonl");
        let src_l = open_source(&lp.display().to_string()).await.unwrap();
        let src_r = open_source(&rp.display().to_string()).await.unwrap();
        let src_lp = open_source(&lp_perm.display().to_string()).await.unwrap();
        let src_rp = open_source(&rp_perm.display().to_string()).await.unwrap();

        let opts1 = DiffOptions {
            key_columns: vec!["id".to_owned()],
            test_force_path: ScanPathOverride::ForceOneCol,
            write_triage_pack: Some(tp1.clone()),
            triage_limit: 10,
            ..Default::default()
        };
        let opts2 = DiffOptions {
            key_columns: vec!["id".to_owned()],
            test_force_path: ScanPathOverride::ForceOneCol,
            write_triage_pack: Some(tp2.clone()),
            triage_limit: 10,
            ..Default::default()
        };
        tier2_diff(Some(src_l.as_ref()), src_r.as_ref(), &opts1)
            .await
            .unwrap();
        tier2_diff(Some(src_lp.as_ref()), src_rp.as_ref(), &opts2)
            .await
            .unwrap();

        let raw1 = std::fs::read_to_string(&tp1).unwrap();
        let raw2 = std::fs::read_to_string(&tp2).unwrap();
        assert!(raw1.contains("\"ValToNull\""), "missing ValToNull: {raw1}");
        assert_eq!(
            raw1, raw2,
            "Modified pk_hash must be invariant to row permutation"
        );
        let zero_loc_hash = format!("0x{:032x}", mix128(0));
        assert!(
            !raw1.contains(&zero_loc_hash),
            "pk_hash used physical row offset 0: {raw1}"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod shapley_and_vector_hardening_tests {
    use super::*;
    use arrow_array::{BinaryArray, Float64Array, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use lakediff_source::open_source;
    use parquet::arrow::ArrowWriter;

    fn write_pq(path: &Path, batch: &RecordBatch) {
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    #[tokio::test]
    async fn shapley_overflowed_dimension_is_reported_and_norm_tol_standalone_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let lp = dir.path().join("sh_l.parquet");
        let rp = dir.path().join("sh_r.parquet");
        let n = (MAX_SHAPLEY_SLICES_PER_DIM + 20) as i64;
        let ids: Vec<i64> = (0..n).collect();
        let cats: Vec<String> = (0..n).map(|i| format!("c_{i}")).collect();
        let vals_l: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let vals_r: Vec<f64> = (0..n).map(|i| (i as f64) + 1.0).collect();
        let b_l = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("hi_card", DataType::Utf8, false),
                Field::new("v", DataType::Float64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(ids.clone())),
                Arc::new(StringArray::from(cats.clone())),
                Arc::new(Float64Array::from(vals_l)),
            ],
        )
        .unwrap();
        let b_r = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("hi_card", DataType::Utf8, false),
                Field::new("v", DataType::Float64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(cats)),
                Arc::new(Float64Array::from(vals_r)),
            ],
        )
        .unwrap();
        write_pq(&lp, &b_l);
        write_pq(&rp, &b_r);

        let src_l = open_source(&lp.display().to_string()).await.unwrap();
        let src_r = open_source(&rp.display().to_string()).await.unwrap();
        let rep = tier2_diff(
            Some(src_l.as_ref()),
            src_r.as_ref(),
            &DiffOptions {
                key_columns: vec!["id".to_owned()],
                shapley: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(rep.shapley_attributions.len(), 1);
        assert_eq!(rep.shapley_attributions[0].dimension, "hi_card");
        assert!(rep.shapley_attributions[0].overflowed);
        assert!(rep.shapley_attributions[0].status_unknown);

        let err = tier2_diff(
            Some(src_l.as_ref()),
            src_r.as_ref(),
            &DiffOptions {
                key_columns: vec!["id".to_owned()],
                norm_tol: Some(0.1),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(err, LakeDiffError::InvalidContract(_)));
    }

    #[tokio::test]
    async fn binary_neg_zero_vs_pos_zero_vectors_are_equal() {
        let dir = tempfile::tempdir().unwrap();
        let lp = dir.path().join("zv_l.parquet");
        let rp = dir.path().join("zv_r.parquet");
        let neg_zero: Vec<u8> = [(-0.0_f32).to_le_bytes(), 0.0_f32.to_le_bytes()].concat();
        let pos_zero: Vec<u8> = [0.0_f32.to_le_bytes(), 0.0_f32.to_le_bytes()].concat();
        let b_l = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("emb", DataType::Binary, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(BinaryArray::from_iter_values([neg_zero.as_slice()])),
            ],
        )
        .unwrap();
        let b_r = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("emb", DataType::Binary, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(BinaryArray::from_iter_values([pos_zero.as_slice()])),
            ],
        )
        .unwrap();
        write_pq(&lp, &b_l);
        write_pq(&rp, &b_r);

        let src_l = open_source(&lp.display().to_string()).await.unwrap();
        let src_r = open_source(&rp.display().to_string()).await.unwrap();
        let rep = tier2_diff(
            Some(src_l.as_ref()),
            src_r.as_ref(),
            &DiffOptions {
                key_columns: vec!["id".to_owned()],
                vector_columns: vec![VectorSpec::parse("emb:f32le").unwrap()],
                min_cosine: Some(0.9),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(rep.modified, 0);
        assert!(rep.vector_diff.iter().all(|v| v.drifted_pairs == 0));
    }

    #[test]
    fn radix_sort_matches_std_sort() {
        let cases: Vec<Vec<InFlightRecord>> = vec![
            vec![],
            (0..64)
                .rev()
                .map(|i| InFlightRecord {
                    pk_hash: (0xAAu128 << 120) | u128::from(i as u64),
                    val_hash: i as u64,
                    loc: RowLoc {
                        file_idx: (i % 4) as u32,
                        row_offset: i as u32,
                    },
                })
                .collect(),
            (0..512)
                .map(|i| InFlightRecord {
                    pk_hash: 0x1234_5678_9abc_def0_1111_2222_3333_4444u128,
                    val_hash: (511 - i) as u64 / 3,
                    loc: RowLoc {
                        file_idx: ((511 - i) % 5) as u32,
                        row_offset: (511 - i) as u32,
                    },
                })
                .collect(),
            (0..10_000)
                .map(|i| {
                    let top = 0xABu128 << 120;
                    let low = mix128(u128::from((i as u64) / 2)) & ((1u128 << 120) - 1);
                    InFlightRecord {
                        pk_hash: top | low,
                        val_hash: (i % 7) as u64,
                        loc: RowLoc {
                            file_idx: (i % 3) as u32,
                            row_offset: (10_000 - i) as u32,
                        },
                    }
                })
                .collect(),
        ];
        let mut scratch = Vec::new();
        for orig in cases {
            let mut actual = orig.clone();
            let mut expected = orig;
            sort_records_with_scratch(&mut actual, &mut scratch);
            sort_records_in_place(&mut expected);
            assert_eq!(actual, expected);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod zipfian_and_expect_v2_tests {
    use super::*;
    use arrow_array::{Float64Array, Int64Array};
    use arrow_schema::{DataType, Field, Schema};
    use lakediff_source::open_source;
    use parquet::arrow::ArrowWriter;

    fn write_pq(path: &Path, batch: &RecordBatch) {
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    #[tokio::test]
    async fn zipfian_l2_external_kway_matches_in_memory_and_releases_budget() {
        let dir = tempfile::tempdir().unwrap();
        let l_path = dir.path().join("left.parquet");
        let r_path = dir.path().join("right.parquet");

        let n = 200_000usize;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("val", DataType::Int64, false),
        ]));

        let mut ids: Vec<Option<i64>> = Vec::with_capacity(n);
        let mut l_vals: Vec<i64> = Vec::with_capacity(n);
        let mut r_vals: Vec<i64> = Vec::with_capacity(n);
        for i in 0..n {
            ids.push(if i % 2 == 0 { Some(0) } else { None });
            l_vals.push(i as i64);
            // Half identical (even i), half modified (odd i).
            r_vals.push(if i % 2 == 0 {
                i as i64
            } else {
                (i as i64) + 1_000_000
            });
        }

        write_pq(
            &l_path,
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids.clone())),
                    Arc::new(Int64Array::from(l_vals)),
                ],
            )
            .unwrap(),
        );
        write_pq(
            &r_path,
            &RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Int64Array::from(r_vals)),
                ],
            )
            .unwrap(),
        );

        let left = open_source(&l_path.display().to_string()).await.unwrap();
        let right = open_source(&r_path.display().to_string()).await.unwrap();

        let opts_mem = DiffOptions {
            key_columns: vec!["id".to_owned()],
            on_dup: OnDupPolicy::Match,
            budget: Arc::new(MemoryBudget::new(128 * 1024 * 1024)),
            ..Default::default()
        };
        let rep_mem = tier2_diff(Some(left.as_ref()), right.as_ref(), &opts_mem)
            .await
            .unwrap();

        let opts_1m = DiffOptions {
            key_columns: vec!["id".to_owned()],
            on_dup: OnDupPolicy::Match,
            budget: Arc::new(MemoryBudget::new(1024 * 1024)),
            ..Default::default()
        };
        let rep_1m = tier2_diff(Some(left.as_ref()), right.as_ref(), &opts_1m)
            .await
            .unwrap();

        assert!(rep_1m.spill_triggered, "expected spill under 1 MiB budget");
        assert!(
            rep_1m.l2_spill_triggered,
            "expected L2 spill under Zipfian skew"
        );
        assert_eq!(opts_1m.budget.state_used(), 0);
        assert_eq!(opts_mem.budget.state_used(), 0);

        assert_eq!(rep_1m.left_rows, rep_mem.left_rows);
        assert_eq!(rep_1m.right_rows, rep_mem.right_rows);
        assert_eq!(rep_1m.added, rep_mem.added);
        assert_eq!(rep_1m.removed, rep_mem.removed);
        assert_eq!(rep_1m.modified, rep_mem.modified);
        assert_eq!(rep_1m.duplicate_pk_count, rep_mem.duplicate_pk_count);
        assert_eq!(rep_1m.outcome, rep_mem.outcome);
        assert_eq!(rep_1m.modified, (n / 2) as u64);
        assert_eq!(rep_1m.added, 0);
        assert_eq!(rep_1m.removed, 0);
    }

    #[tokio::test]
    async fn expect_append_only_and_max_abs_sum_delta() {
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("net", DataType::Float64, false),
        ]));

        let base = dir.path().join("base.parquet");
        let insert_only = dir.path().join("insert_only.parquet");
        let deleted = dir.path().join("deleted.parquet");
        let modified_ok_sum = dir.path().join("modified_ok_sum.parquet");
        let modified_bad_sum = dir.path().join("modified_bad_sum.parquet");

        write_pq(
            &base,
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Float64Array::from(vec![1000.0, -1000.0])),
                ],
            )
            .unwrap(),
        );
        write_pq(
            &insert_only,
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2, 3])),
                    Arc::new(Float64Array::from(vec![1000.0, -1000.0, 1.5])),
                ],
            )
            .unwrap(),
        );
        write_pq(
            &deleted,
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    Arc::new(Float64Array::from(vec![1000.0])),
                ],
            )
            .unwrap(),
        );
        write_pq(
            &modified_ok_sum,
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Float64Array::from(vec![1000.0, -998.5])),
                ],
            )
            .unwrap(),
        );
        write_pq(
            &modified_bad_sum,
            &RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Float64Array::from(vec![1000.0, -995.0])),
                ],
            )
            .unwrap(),
        );

        let src_base = open_source(&base.display().to_string()).await.unwrap();
        let src_ins = open_source(&insert_only.display().to_string())
            .await
            .unwrap();
        let src_del = open_source(&deleted.display().to_string()).await.unwrap();
        let src_mod_ok = open_source(&modified_ok_sum.display().to_string())
            .await
            .unwrap();
        let src_mod_bad = open_source(&modified_bad_sum.display().to_string())
            .await
            .unwrap();

        let exp = DiffExpectation::from_toml_str(
            r#"
append_only = true
[max_abs_sum_delta]
net = 2.0
"#,
        )
        .unwrap();

        // Insert-only with delta = 1.5 <= 2.0 -> Clean.
        let opts_clean = DiffOptions {
            key_columns: vec!["id".to_owned()],
            max_diff: Some(MaxDiffThreshold::Percent(100.0)),
            expect: Some(exp.clone()),
            ..Default::default()
        };
        let rep_ins = tier2_diff(Some(src_base.as_ref()), src_ins.as_ref(), &opts_clean)
            .await
            .unwrap();
        assert_eq!(rep_ins.outcome, ExitOutcome::Clean);
        assert!(
            rep_ins
                .expect_results
                .iter()
                .find(|r| r.rule_id == "expect.append_only")
                .unwrap()
                .passed
        );
        assert!(
            rep_ins
                .expect_results
                .iter()
                .find(|r| r.rule_id == "expect.max_abs_sum_delta")
                .unwrap()
                .passed
        );

        // Delete -> append_only fails.
        let rep_del = tier2_diff(Some(src_base.as_ref()), src_del.as_ref(), &opts_clean)
            .await
            .unwrap();
        assert_eq!(rep_del.outcome, ExitOutcome::Finding);
        assert!(
            !rep_del
                .expect_results
                .iter()
                .find(|r| r.rule_id == "expect.append_only")
                .unwrap()
                .passed
        );

        // Modify with |+1.5 - 0.0| = 1.5 <= 2.0 -> append_only fails, max_abs_sum_delta passes.
        let rep_mod_ok = tier2_diff(Some(src_base.as_ref()), src_mod_ok.as_ref(), &opts_clean)
            .await
            .unwrap();
        assert_eq!(rep_mod_ok.outcome, ExitOutcome::Finding);
        assert!(
            !rep_mod_ok
                .expect_results
                .iter()
                .find(|r| r.rule_id == "expect.append_only")
                .unwrap()
                .passed
        );
        assert!(
            rep_mod_ok
                .expect_results
                .iter()
                .find(|r| r.rule_id == "expect.max_abs_sum_delta")
                .unwrap()
                .passed
        );

        // Modify with |+5.0 - 0.0| = 5.0 > 2.0 -> both fail.
        let rep_mod_bad = tier2_diff(Some(src_base.as_ref()), src_mod_bad.as_ref(), &opts_clean)
            .await
            .unwrap();
        assert_eq!(rep_mod_bad.outcome, ExitOutcome::Finding);
        assert!(
            !rep_mod_bad
                .expect_results
                .iter()
                .find(|r| r.rule_id == "expect.max_abs_sum_delta")
                .unwrap()
                .passed
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod sample_priority_tests {
    use super::*;

    fn loc(row_offset: u32) -> RowLoc {
        RowLoc {
            file_idx: 0,
            row_offset,
        }
    }

    #[test]
    fn one_duplicated_key_does_not_fill_the_samples() {
        let opts = DiffOptions {
            on_dup: OnDupPolicy::Warn,
            attribution_samples: 64,
            ..DiffOptions::default()
        };
        let mut acc = DiffAccumulator::new(&opts);
        // Key hash 0 sorts before every other key and owns half of the rows.
        for i in 0..1000u32 {
            let other = mix128(u128::from(i) + 1);
            acc.offer_added(0, loc(i)).unwrap();
            acc.offer_added(other, loc(1000 + i)).unwrap();
            acc.offer_modified(0, Some(loc(i)), loc(i)).unwrap();
            acc.offer_modified(other, Some(loc(1000 + i)), loc(1000 + i))
                .unwrap();
        }

        let (added, _, modified) = select_samples_round_robin(opts.sample_limit, &acc);
        let hot_added = added.iter().filter(|(pk, _)| *pk == 0).count();
        let hot_modified = modified.iter().filter(|(pk, _, _)| *pk == 0).count();
        assert_eq!((added.len(), modified.len()), (10, 10));
        assert!(
            (1..10).contains(&hot_added),
            "{hot_added} of 10 added samples"
        );
        assert!(
            (1..10).contains(&hot_modified),
            "{hot_modified} of 10 modified samples"
        );

        let mut pairs = Vec::new();
        let mut stream = acc.take_attribution_stream().unwrap();
        assert!(stream.next_chunk(usize::MAX, &mut pairs).unwrap());
        let hot = pairs.iter().filter(|(pk, _, _)| *pk == 0).count();
        assert_eq!(pairs.len(), 64);
        assert!((1..64).contains(&hot), "{hot} of 64 attribution pairs");
    }

    #[test]
    fn bottom_k_keeps_the_k_smallest_whatever_the_offer_order() {
        let items: Vec<(u128, u32)> = (0..5000u32).map(|i| (mix128(u128::from(i)), i)).collect();
        let mut expected = items.clone();
        expected.sort_unstable();
        let expected: Vec<u32> = expected[..37].iter().map(|&(_, i)| i).collect();

        let mut forward = BottomK::new(37);
        for &(priority, i) in &items {
            forward.offer(priority, i);
        }
        let (mut back, mut front) = (BottomK::new(37), BottomK::new(37));
        for &(priority, i) in items.iter().rev() {
            if i < 2500 {
                front.offer(priority, i);
            } else {
                back.offer(priority, i);
            }
        }
        back.merge(front);
        assert_eq!(forward.sorted(), expected);
        assert_eq!(back.sorted(), expected);
    }

    #[test]
    fn sorted_seq_spill_reads_back_in_location_order_across_merge_passes() {
        // More than 32 runs (the merge fan-in at this budget), pushed in reverse location order.
        let budget = Arc::new(MemoryBudget::new(8 * 1024 * 1024));
        let mut seq = SpillableSeq::new(&budget, encode_row_loc, decode_row_loc, cmp_row_loc);
        let total = 33 * seq.max_in_mem + 7;
        for i in (0..total).rev() {
            let i = u32::try_from(i).unwrap();
            seq.push(RowLoc {
                file_idx: i / 1000,
                row_offset: i % 1000,
            })
            .unwrap();
        }
        let mut stream = seq.into_stream().unwrap();
        let (mut buf, mut prev, mut seen) = (Vec::new(), None, 0usize);
        while stream.next_chunk(4096, &mut buf).unwrap() {
            for &loc in &buf {
                assert!(prev < Some(loc), "{prev:?} then {loc:?}");
                prev = Some(loc);
            }
            seen += buf.len();
        }
        assert_eq!(seen, total);
    }

    #[test]
    fn sorted_seq_buffers_only_what_the_state_pool_grants() {
        let budget = Arc::new(MemoryBudget::new(8 * 1024 * 1024));
        let mut seq = SpillableSeq::new(&budget, encode_row_loc, decode_row_loc, cmp_row_loc);
        let cap_bytes = seq.max_in_mem * 8;
        assert!(cap_bytes <= budget.state_limit() / 16);
        let mut peak = 0usize;
        for i in 0..u32::try_from(3 * seq.max_in_mem).unwrap() {
            seq.push(loc(i)).unwrap();
            peak = peak.max(budget.state_used());
        }
        // The buffer's bytes are reserved, and it never outgrows its share of the pool.
        assert!(
            peak > 0 && peak <= cap_bytes,
            "peak {peak}, cap {cap_bytes}"
        );
        let stream = seq.into_stream().unwrap();
        drop(stream);
        assert_eq!(budget.state_used(), 0);

        // An exhausted state pool fails the push rather than buffering unreserved.
        let mut hog = StateBudgetGuard::new(Arc::clone(&budget));
        assert!(hog.try_reserve(budget.state_limit()));
        let mut seq = SpillableSeq::new(&budget, encode_row_loc, decode_row_loc, cmp_row_loc);
        assert!(matches!(
            seq.push(loc(0)),
            Err(LakeDiffError::BudgetExceeded(_))
        ));
    }

    #[test]
    fn sorted_seq_keeps_its_minimum_buffer_when_the_pool_fills_later() {
        // Sequences are created with the accumulator, before the in-memory probe sizes itself
        // from the pool's free space; that later fill must not starve them (exit 2 at 16 MiB).
        let budget = Arc::new(MemoryBudget::new(16 * 1024 * 1024));
        let mut seq = SpillableSeq::new(&budget, encode_row_loc, decode_row_loc, cmp_row_loc);
        let mut hog = StateBudgetGuard::new(Arc::clone(&budget));
        let free = budget.state_limit() - budget.state_used();
        assert!(hog.try_reserve(free));
        let n = u32::try_from(3 * MIN_IN_MEM_SEQ_ITEMS).unwrap();
        for i in (0..n).rev() {
            seq.push(loc(i)).unwrap();
        }
        // Reading back happens after the diff has released its state.
        drop(hog);
        let mut stream = seq.into_stream().unwrap();
        let mut buf = Vec::new();
        let mut got = Vec::new();
        while stream.next_chunk(1000, &mut buf).unwrap() {
            got.extend(buf.iter().map(|l| l.row_offset));
        }
        assert_eq!(got, (0..n).collect::<Vec<_>>());
    }

    #[test]
    fn snapshot_removed_samples_keep_every_copy_of_a_key() {
        let opts = DiffOptions {
            against_snap: Some(PathBuf::from("baseline.snap")),
            ..DiffOptions::default()
        };
        let mut acc = DiffAccumulator::new(&opts);
        for copy in 0..3 {
            acc.offer_removed_hash(7, copy).unwrap();
        }
        let (_, removed, _) = select_samples_round_robin(opts.sample_limit, &acc);
        assert_eq!(removed.len(), 3);
        assert!(
            removed
                .iter()
                .all(|c| matches!(c, RemovedCandidate::HashOnly(7)))
        );
    }
}
