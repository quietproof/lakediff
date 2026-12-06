use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;

use arrow_array::types::{
    Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type, DecimalType, Float16Type,
};
use arrow_array::{Array, RecordBatch};
use arrow_buffer::i256;
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use lakediff_core::hasher::{ColumnMajorAccumulator, CompiledHashPlan, DefaultScalar};
use lakediff_core::spill::InFlightRecord;
use lakediff_core::{LakeDiffError, MemoryBudget, Result, StateBudgetGuard};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::RowSelection;
use parquet::basic::{BoundaryOrder, Encoding, PageType, Type as PhysicalType};
use parquet::file::metadata::{
    ColumnChunkMask, ColumnChunkMetaData, ParquetMetaData, RowGroupMetaData,
};
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::statistics::Statistics;
use parquet::schema::types::SchemaDescriptor;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::row_counts::{file_rows, file_rows_hint, row_group_rows};

/// Trustworthiness of column min/max statistics for pruning and reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StatsStatus {
    Exact,
    Truncated,
    NanContaminated,
    Unknown,
}

/// Column chunk statistics and index availability metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnStatsMeta {
    pub name: String,
    pub arrow_type: String,
    pub null_count: Option<u64>,
    pub distinct_count: Option<u64>,
    pub nan_count: Option<u64>,
    pub min_display: Option<String>,
    pub max_display: Option<String>,
    pub min_f64: Option<f64>,
    pub max_f64: Option<f64>,
    pub min_is_exact: bool,
    pub max_is_exact: bool,
    pub status: StatsStatus,
    pub has_bloom_filter: bool,
    pub has_column_index: bool,
    pub has_offset_index: bool,
    pub is_sorted_asc: bool,
    #[serde(default)]
    pub compressed_bytes: u64,
}

/// Row group metadata within a Parquet file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RowGroupMeta {
    pub index: usize,
    pub num_rows: u64,
    pub total_byte_size: u64,
    pub compressed_size: u64,
    pub columns: Vec<ColumnStatsMeta>,
}

/// Metadata for a single Parquet file.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FileMeta {
    pub path: String,
    pub num_rows: u64,
    pub num_row_groups: usize,
    pub file_size_bytes: Option<u64>,
    pub row_groups: Vec<RowGroupMeta>,
    #[serde(default)]
    pub max_estimated_page_bytes: u64,
    #[serde(default)]
    pub max_estimated_page_column: Option<String>,
}

/// Snapshot metadata across all files in a source.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TableSnapshotMeta {
    pub uri: String,
    pub schema_fields: Vec<(String, String)>,
    #[serde(skip)]
    pub arrow_schema: Option<SchemaRef>,
    pub total_rows: u64,
    pub total_files: usize,
    pub files: Vec<FileMeta>,
    #[serde(default)]
    pub max_rg_uncompressed_bytes: u64,
    #[serde(default)]
    pub est_row_bytes: usize,
    #[serde(default)]
    pub file_kv_metadata: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub max_estimated_page_bytes: u64,
    #[serde(default)]
    pub max_estimated_page_column: Option<String>,
}

/// Explicit override for Path A vs Path B (1-column-at-a-time) scan execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScanPathOverride {
    #[default]
    Auto,
    ForceNormal,
    ForceOneCol,
}

/// Projected table footprint used to select Path A vs Path B and reader concurrency.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TableScanFootprint {
    pub est_row_bytes: usize,
    /// Max across active RGs of `rg_proj_uncompressed + rg_proj_compressed` (NO 512 KiB/col padding).
    pub max_rg_proj_data_bytes: u64,
    /// Max across active `(rg, projected_root_col)` of `col_uncompressed_bytes`.
    pub max_col_proj_bytes: u64,
}

/// Object-store backend classification for Gate 1 strong ETag eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    S3,
    R2,
    Gcs,
    Azure,
    Http,
    InMemory,
    Custom,
}

/// File-level identity and metadata used by Gates 0–2 pre-scan pruning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileContentIdentity {
    pub file_idx: u32,
    pub path: String,
    pub file_size_bytes: Option<u64>,
    pub store_kind: Option<StoreKind>,
    pub e_tag: Option<String>,
    pub is_strong_md5_etag: bool,
    pub version: Option<String>,
    pub local_dev_ino: Option<(u64, u64)>,
    pub mtime_ns: Option<i128>,
    pub hive_partitions: Vec<(String, Option<String>)>,
}

/// Timestamp precision unit for [`ExactKeyInterval::Timestamp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyTimeUnit {
    Second,
    Millisecond,
    Microsecond,
    Nanosecond,
}

/// Typed exact min/max interval for Gate 3 key-bounds disjointness pruning.
///
/// `Float16`/`Float32`/`Float64` primary keys are intentionally excluded from Gate 3 partial
/// pruning because `-0.0` and `+0.0` canonicalize to the same hash while comparing ordered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExactKeyInterval {
    Int(i128, i128),
    UInt(u128, u128),
    Decimal {
        min: i256,
        max: i256,
        scale: i8,
    },
    Timestamp {
        min: i128,
        max: i128,
        unit: KeyTimeUnit,
    },
    DateDays(i64, i64),
    Bytes(Vec<u8>, Vec<u8>),
}

/// Per-row-group key column statistics and typed interval for Gate 3 pruning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowGroupKeyBounds {
    pub rg_idx: usize,
    pub num_rows: u64,
    pub null_count: Option<u64>,
    pub distinct_count: Option<u64>,
    pub is_sorted_asc: bool,
    pub status: StatsStatus,
    pub interval: Option<ExactKeyInterval>,
}

/// Descriptor for one leaf column chunk within a row group for Gate 2 structural matching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafChunkDescriptor {
    pub physical_type: String,
    pub logical_type: String,
    pub compression: String,
    pub encodings_bits: u32,
    pub byte_range: Range<u64>,
    pub compressed_size: u64,
}

/// Canonical per-row-group leaf chunk descriptors for Gate 2 raw byte hashing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowGroupChunkDescriptor {
    pub rg_idx: usize,
    pub num_rows: u64,
    pub leaves: Vec<LeafChunkDescriptor>,
}

/// Outcome of hashing raw compressed column chunks for a single row group in Gate 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkHashOutcome {
    Hashed {
        rg_idx: usize,
        descriptor: RowGroupChunkDescriptor,
        xxh3_128: u128,
    },
    NotPrunable {
        rg_idx: usize,
        reason: String,
    },
}

/// Summary of byte-exact page-level skipping applied during a diff scan.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PageSkipSummary {
    pub spans_skipped: usize,
    pub rows_skipped: u64,
    pub fallback_reason: Option<String>,
}

/// Pre-hashed chunk produced by [`LakeSource::open_hashed_scan`].
#[derive(Debug)]
pub struct HashedBatchChunk {
    pub records: Vec<InFlightRecord>,
    /// Strictly the per-chunk delta (`std::mem::take(&mut canon_count)`), never cumulative worker totals.
    pub canonicalized_float_count: u64,
}

/// Per-worker observer receiving decoded batches or Path B columns during `open_hashed_scan`.
pub trait WorkerBatchObserver: Send {
    fn observe_batch(&mut self, batch: &RecordBatch);
    fn observe_row_count(&mut self, rows: usize);
    fn observe_column(&mut self, right_field_name: &str, array: &dyn Array);
    fn finish(self: Box<Self>);
}

/// Factory spawning one [`WorkerBatchObserver`] per scan worker task.
pub trait BatchObserverFactory: std::fmt::Debug + Send + Sync {
    fn new_worker(&self) -> Box<dyn WorkerBatchObserver>;
}

/// Options controlling a streaming Parquet or catalog dataset scan.
#[derive(Debug, Clone)]
pub struct ScanOptions {
    pub projected_columns: Option<Vec<String>>,
    pub page_index_columns: Vec<String>,
    pub budget: Arc<MemoryBudget>,
    /// Optional set of `file_idx`s to skip during `open_indexed_scan` (Tier 0 O(1) pruning).
    pub skip_file_indices: HashSet<u32>,
    /// Optional per-file row-group indices to skip (Gates 2 & 3 pruning).
    pub skip_row_groups: BTreeMap<u32, HashSet<usize>>,
    /// Optional per-file, per-row-group row ranges to skip via `RowSelection`.
    pub skip_row_ranges: BTreeMap<u32, BTreeMap<usize, Vec<Range<u64>>>>,
    /// Optional override scoping `scan_batch_size` and `compute_reader_cap` (never Path B choice).
    pub scan_budget_bytes: Option<usize>,
    pub max_concurrent_readers: Option<usize>,
    pub reader_concurrency_divisor: usize,
    pub batch_observer: Option<Arc<dyn BatchObserverFactory>>,
    pub force_path: ScanPathOverride,
    pub max_window_rows: Option<usize>,
}

impl ScanOptions {
    #[must_use]
    pub fn with_budget(budget: Arc<MemoryBudget>) -> Self {
        Self {
            projected_columns: None,
            page_index_columns: Vec::new(),
            budget,
            skip_file_indices: HashSet::new(),
            skip_row_groups: BTreeMap::new(),
            skip_row_ranges: BTreeMap::new(),
            scan_budget_bytes: None,
            max_concurrent_readers: None,
            reader_concurrency_divisor: 1,
            batch_observer: None,
            force_path: ScanPathOverride::Auto,
            max_window_rows: None,
        }
    }
}

/// Bit flag (`0x8000_0000`) tagging synthetic inlined DuckLake table `file_idx` values
/// in [`IndexedBatch`], [`HydrationRequest`], [`HydratedBatch`], and [`DuckLakeInlinedTableDiffMeta`].
pub const INLINED_FILE_IDX_BIT: u32 = 1 << 31;

/// Encode a 31-bit high word or inlined table index into a tagged `file_idx` with [`INLINED_FILE_IDX_BIT`].
#[must_use]
#[inline]
pub const fn encode_inlined_file_idx(inlined_idx: u32) -> Option<u32> {
    if inlined_idx >= INLINED_FILE_IDX_BIT {
        None
    } else {
        Some(INLINED_FILE_IDX_BIT | inlined_idx)
    }
}

/// Pack a 63-bit DuckLake inlined `row_id` across `(file_idx, row_offset)` with [`INLINED_FILE_IDX_BIT`].
///
/// Returns `None` if `row_id >= (1u64 << 63)`.
#[must_use]
#[inline]
pub const fn encode_inlined_row_loc(row_id: u64) -> Option<(u32, u32)> {
    if row_id >= (1_u64 << 63) {
        None
    } else {
        let hi = (row_id >> 32) as u32;
        let lo = (row_id & 0xFFFF_FFFF) as u32;
        Some((INLINED_FILE_IDX_BIT | hi, lo))
    }
}

/// Return `true` if `file_idx` is tagged as an inlined DuckLake row/table via [`INLINED_FILE_IDX_BIT`].
#[must_use]
#[inline]
pub const fn is_inlined_file_idx(file_idx: u32) -> bool {
    (file_idx & INLINED_FILE_IDX_BIT) != 0
}

/// Decode an inlined `file_idx` back to its 31-bit high word / table index, or `None` if not tagged.
#[must_use]
#[inline]
pub const fn decode_inlined_file_idx(file_idx: u32) -> Option<u32> {
    if is_inlined_file_idx(file_idx) {
        Some(file_idx & !INLINED_FILE_IDX_BIT)
    } else {
        None
    }
}

/// Decode a tagged `(file_idx, row_offset)` pair back into the original 63-bit DuckLake inlined `row_id`.
#[must_use]
#[inline]
pub const fn decode_inlined_row_id(file_idx: u32, row_offset: u32) -> Option<u64> {
    if is_inlined_file_idx(file_idx) {
        Some((((file_idx & 0x7FFF_FFFF) as u64) << 32) | (row_offset as u64))
    } else {
        None
    }
}

pub use lakediff_core::spill::RowOffsetOrigin;

/// Record batch annotated with its deterministic `file_idx` and per-row offsets.
#[derive(Debug, Clone)]
pub struct IndexedBatch {
    pub file_idx: u32,
    pub batch: RecordBatch,
    pub row_offsets: RowOffsetOrigin,
}

/// Phase-2 bounded hydration request targeting specific row offsets within one `file_idx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HydrationRequest {
    pub file_idx: u32,
    pub row_offsets: Vec<u32>,
}

/// Hydrated rows returned by [`LakeSource::hydrate_rows`].
///
/// Invariant: `row_offsets.len() == batch.num_rows()`.
#[derive(Debug, Clone)]
pub struct HydratedBatch {
    pub file_idx: u32,
    pub row_offsets: Vec<u32>,
    pub batch: RecordBatch,
}

/// Per-file column statistics read strictly from `ducklake_file_column_stats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuckLakeFileColumnStat {
    pub data_file_id: i64,
    pub column_id: i64,
    pub value_count: Option<u64>,
    pub null_count: Option<u64>,
    pub min_value: Option<String>,
    pub max_value: Option<String>,
    pub contains_nan: Option<bool>,
    pub min_is_exact: Option<bool>,
    pub max_is_exact: Option<bool>,
}

/// Per-file metadata exposed by `DuckLakeSource` for Tier 0 O(1) pruning & keyless `_ducklake_row_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuckLakeDataFileDiffMeta {
    pub data_file_id: i64,
    pub file_idx: u32,
    pub file_path: String,
    pub delete_fingerprint: u128,
    pub partial_max: Option<i64>,
    pub record_count: u64,
    pub row_id_start: Option<i64>,
    pub mapping_id: Option<i64>,
    pub has_deletes: bool,
}

/// Metadata for an active `ducklake_inlined_data_<table_id>_<schema_version>` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuckLakeInlinedTableDiffMeta {
    pub file_idx: u32,
    pub table_name: String,
    pub schema_version: i64,
    pub active_row_count: u64,
}

/// Snapshot-scoped DuckLake metadata for Tier 0 O(1) file pruning, `initial_default`, and `_ducklake_row_id`.
#[derive(Debug, Clone)]
pub struct DuckLakeDiffMetadata {
    pub catalog_version: String,
    pub snapshot_id: i64,
    pub schema_version: i64,
    pub next_file_id: i64,
    pub table_id: i64,
    pub schema_name: String,
    pub table_name: String,
    pub is_latest_snapshot: bool,
    pub supports_row_id_key: bool,
    pub files: Vec<DuckLakeDataFileDiffMeta>,
    pub inlined_tables: Vec<DuckLakeInlinedTableDiffMeta>,
    pub file_column_stats: Vec<DuckLakeFileColumnStat>,
    pub initial_defaults: BTreeMap<String, DefaultScalar>,
    pub column_ids: BTreeMap<String, i64>,
}

/// Unified abstraction over local, remote, and catalog-backed datasets.
pub trait LakeSource: Send + Sync {
    fn uri_display(&self) -> &str;

    /// Local files and directories this source reads, so writers can refuse to overwrite them.
    fn local_input_paths(&self) -> Vec<std::path::PathBuf> {
        Vec::new()
    }

    fn snapshot_meta(&self)
    -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>>;

    /// Snapshot metadata scoped for Tier-2 diffing (`compressed_bytes` + `max_estimated_page_bytes`
    /// without allocating per-row-group display/min/max stats strings). Defaults to [`Self::snapshot_meta`].
    fn snapshot_meta_for_diff(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
        self.snapshot_meta()
    }

    fn open_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>>;

    fn open_indexed_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<IndexedBatch>>>;

    fn hydrate_rows(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>>;

    fn hydrate_rows_with_budget(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        _budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_rows(requests, projected_columns)
    }

    fn ducklake_diff_metadata(&self) -> Option<&DuckLakeDiffMetadata> {
        None
    }

    fn scan_footprint(
        &self,
        projected_columns: Option<&[String]>,
    ) -> Pin<Box<dyn Future<Output = Result<TableScanFootprint>> + Send + '_>> {
        let _ = projected_columns;
        Box::pin(async move {
            let meta = self.snapshot_meta().await?;
            Ok(TableScanFootprint {
                est_row_bytes: meta.est_row_bytes,
                max_rg_proj_data_bytes: meta.max_rg_uncompressed_bytes,
                max_col_proj_bytes: meta.max_rg_uncompressed_bytes,
            })
        })
    }

    fn open_hashed_scan(
        &self,
        opts: ScanOptions,
        hash_plan: Arc<CompiledHashPlan>,
    ) -> Result<mpsc::Receiver<Result<HashedBatchChunk>>> {
        let mut rx = self.open_indexed_scan(opts)?;
        let (tx, out_rx) = mpsc::channel(4);
        tokio::spawn(async move {
            let mut acc = ColumnMajorAccumulator::default();
            while let Some(item) = rx.recv().await {
                if tx.is_closed() {
                    break;
                }
                let batch = match item {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        break;
                    }
                };
                let plan = Arc::clone(&hash_plan);
                let joined = tokio::task::spawn_blocking(move || {
                    let mut records = Vec::with_capacity(batch.batch.num_rows());
                    let res = acc.hash_batch_into_records(
                        &plan,
                        &batch.batch,
                        batch.file_idx,
                        &batch.row_offsets,
                        &mut records,
                    );
                    let canon = acc.take_canonicalized_float_count();
                    (
                        acc,
                        res.map(|()| HashedBatchChunk {
                            records,
                            canonicalized_float_count: canon,
                        }),
                    )
                })
                .await;
                match joined {
                    Ok((returned_acc, Ok(chunk))) => {
                        acc = returned_acc;
                        if tx.send(Ok(chunk)).await.is_err() {
                            break;
                        }
                    }
                    Ok((_, Err(e))) => {
                        let _ = tx.send(Err(e)).await;
                        break;
                    }
                    Err(e) => {
                        let _ = tx
                            .send(Err(LakeDiffError::Io(std::io::Error::other(e))))
                            .await;
                        break;
                    }
                }
            }
        });
        Ok(out_rx)
    }

    fn file_identity_metadata(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<FileContentIdentity>>> + Send + '_>> {
        Box::pin(async move { Ok(Vec::new()) })
    }

    fn row_group_chunk_hashes(
        &self,
        _file_idx: u32,
        _rg_indices: &[usize],
        _aligned_root_cols: &[String],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<ChunkHashOutcome>>> + Send + '_>> {
        Box::pin(async move { Ok(Vec::new()) })
    }

    /// For composite PKs (`key_columns.len() > 1`), Gate 3 queries `key_columns[0]`
    /// (sound: disjoint first-column intervals imply disjoint composite keys).
    #[allow(clippy::type_complexity)]
    fn exact_key_bounds(
        &self,
        _key_column: &str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<RowGroupKeyBounds>>>> + Send + '_>> {
        Box::pin(async move { Ok(Vec::new()) })
    }

    /// Standardized cached Phase-2 1-column-sequential hydration; defaults to `hydrate_rows_with_budget`.
    fn hydrate_columns_cached(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_rows_with_budget(requests, projected_columns, budget)
    }
}

/// Decide whether to execute Path B (1-column-at-a-time streaming) or Path A.
///
/// Under [`ScanPathOverride::Auto`], evaluates strictly against full `opts.budget.scan_limit()`
/// (never `opts.scan_budget_bytes`, which scopes only `scan_batch_size` and `compute_reader_cap`).
#[must_use]
pub fn should_use_one_col_path(fp: TableScanFootprint, opts: &ScanOptions) -> bool {
    match opts.force_path {
        ScanPathOverride::ForceNormal => false,
        ScanPathOverride::ForceOneCol => true,
        ScanPathOverride::Auto => {
            let full_scan_limit = opts.budget.scan_limit() as u64;
            fp.est_row_bytes >= 4096
                || fp.max_rg_proj_data_bytes > full_scan_limit.saturating_mul(3) / 4
                || fp.max_col_proj_bytes > full_scan_limit.saturating_mul(3) / 8
        }
    }
}

/// Compute the per-reader streaming working set in bytes for Path A (`est_row_bytes < 4096`)
/// vs wide/non-streaming paths.
#[must_use]
pub(crate) fn path_a_streaming_working_set(
    max_rg_proj_data_bytes: u64,
    max_col_proj_bytes: u64,
    est_row_bytes: usize,
) -> u64 {
    if est_row_bytes < 4096 {
        let batch_working = (est_row_bytes as u64)
            .saturating_mul(8192)
            .saturating_mul(4);
        let col_working = max_col_proj_bytes.saturating_mul(3);
        let cap = batch_working
            .saturating_add(col_working)
            .max(4 * 1024 * 1024);
        max_rg_proj_data_bytes.min(cap)
    } else {
        max_rg_proj_data_bytes
    }
}

/// Cap concurrent readers dynamically against `ScanPool`, optional overrides, and `divisor`.
#[allow(dead_code)] // Called by Wave 1B sources
#[must_use]
pub(crate) fn compute_reader_cap(
    budget: &MemoryBudget,
    max_rg_proj_data_bytes: u64,
    max_col_proj_bytes: u64,
    est_row_bytes: usize,
    scan_budget_override: Option<usize>,
    max_readers_override: Option<usize>,
    divisor: usize,
) -> usize {
    let base_max = max_readers_override
        .unwrap_or_else(|| budget.max_local_readers())
        .max(1);
    let max_readers = (base_max / divisor.max(1)).max(1);
    let eff_scan = scan_budget_override
        .unwrap_or_else(|| budget.scan_limit())
        .max(1) as u64;
    let working_set_bytes =
        path_a_streaming_working_set(max_rg_proj_data_bytes, max_col_proj_bytes, est_row_bytes);
    if working_set_bytes == 0 {
        return max_readers;
    }
    if working_set_bytes > eff_scan / 2 {
        return 1;
    }
    let by_scan = usize::try_from(eff_scan / working_set_bytes).unwrap_or(usize::MAX);
    by_scan.min(max_readers).max(1)
}

/// Reservation plan for a Path B row-group window (32 B/row) or bounded fallback.
#[derive(Debug)]
pub enum PathBWindowPlan {
    Windowed {
        window_rows: usize,
        guard: StateBudgetGuard,
    },
    FallbackBoundedMultiCol {
        batch_size: usize,
    },
}

/// Reserve a Path B window in `StatePool` (32 B/row), shrinking down to `budget.path_b_floor_rows()`,
/// and falling back to `FallbackBoundedMultiCol { batch_size: 16 }` on exhaustion (never errors).
#[must_use]
pub fn reserve_path_b_window(rg_rows: usize, opts: &ScanOptions) -> PathBWindowPlan {
    if rg_rows == 0 {
        return PathBWindowPlan::Windowed {
            window_rows: 0,
            guard: StateBudgetGuard::new(Arc::clone(&opts.budget)),
        };
    }

    let default_max_win =
        ((opts.budget.state_limit() / 4) / 32).clamp(opts.budget.path_b_floor_rows(), 1_048_576);
    let max_win = opts.max_window_rows.unwrap_or(default_max_win).max(1);
    let target_max = rg_rows.min(max_win);
    let floor = opts.budget.path_b_floor_rows().min(target_max).max(1);
    let mut guard = StateBudgetGuard::new(Arc::clone(&opts.budget));
    let mut w = target_max;

    loop {
        if guard.try_reserve(w.saturating_mul(32)) {
            return PathBWindowPlan::Windowed {
                window_rows: w,
                guard,
            };
        }
        if w <= floor {
            break;
        }
        w = (w / 2).max(floor);
    }

    PathBWindowPlan::FallbackBoundedMultiCol { batch_size: 16 }
}

/// Validate and compute the compressed byte range (`[start .. start + compressed_size)`) of a
/// Parquet column chunk without calling `ColumnChunkMetaData::byte_range()`.
pub fn safe_column_chunk_byte_range(
    col: &ColumnChunkMetaData,
    file_size: u64,
) -> std::result::Result<Range<u64>, &'static str> {
    let data_off =
        u64::try_from(col.data_page_offset()).map_err(|_| "negative data_page_offset")?;
    let start = if let Some(raw_dict_off) = col.dictionary_page_offset() {
        let dict_off =
            u64::try_from(raw_dict_off).map_err(|_| "negative dictionary_page_offset")?;
        if dict_off < 4 {
            return Err("dictionary_page_offset before PAR1 magic");
        }
        if dict_off > data_off {
            return Err("dictionary_page_offset after data_page_offset");
        }
        dict_off
    } else {
        if data_off < 4 {
            return Err("data_page_offset before PAR1 magic");
        }
        data_off
    };

    let len = u64::try_from(col.compressed_size()).map_err(|_| "negative compressed_size")?;
    if len == 0 {
        return Err("zero compressed_size");
    }
    let end = start
        .checked_add(len)
        .ok_or("column chunk byte range overflow")?;
    if end > file_size {
        return Err("column chunk byte range exceeds file_size");
    }
    Ok(start..end)
}

/// Verify that all byte ranges in `ranges` are valid (`start < end`) and pairwise non-overlapping.
pub fn verify_non_overlapping_ranges(
    ranges: &[Range<u64>],
) -> std::result::Result<(), &'static str> {
    let mut sorted: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for r in ranges {
        if r.start >= r.end {
            return Err("empty or inverted column chunk byte range");
        }
        sorted.push((r.start, r.end));
    }
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err("overlapping column chunk byte ranges");
        }
    }
    Ok(())
}

/// Return a shallow copy of `meta` with `PageIndex` stripped (sharing `FileMetaData` & row groups).
#[must_use]
pub fn strip_page_index(meta: &ParquetMetaData) -> ParquetMetaData {
    meta.clone().into_builder().set_page_index(None).build()
}

/// Normalize a strong 32-hex MD5 ETag (stripping surrounding quotes and lowercasing).
///
/// Returns `None` for weak ETags (`W/"..."`), multipart ETags (`"-N"`), or non-32-hex strings.
#[must_use]
pub fn normalize_strong_32hex_md5_etag(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(trimmed);
    if unquoted.len() == 32 && unquoted.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(unquoted.to_ascii_lowercase())
    } else {
        None
    }
}

/// Extract per-row-group typed [`RowGroupKeyBounds`] for `phys_key_col`, reusing
/// `build_column_stats_meta` validation and excluding `Float16`/`Float32`/`Float64` from
/// [`ExactKeyInterval`].
///
/// # Errors
/// Returns an error naming `file` if a row group's footer `num_rows` is negative.
pub fn extract_exact_key_bounds_from_metadata(
    meta: &ParquetMetaData,
    arrow_schema: &Schema,
    phys_key_col: &str,
    file: impl std::fmt::Display,
) -> Result<Vec<RowGroupKeyBounds>> {
    let schema_descr = meta.file_metadata().schema_descr();
    let leaf_cols = schema_descr.columns();
    let col_idx = leaf_cols
        .iter()
        .position(|c| {
            let parts = c.path().parts();
            parts.len() == 1 && parts[0] == phys_key_col
        })
        .or_else(|| {
            leaf_cols
                .iter()
                .position(|c| c.path().parts().join(".") == phys_key_col)
        });

    let mut out = Vec::with_capacity(meta.num_row_groups());
    for (rg_idx, rg) in meta.row_groups().iter().enumerate() {
        let rg_num_rows = row_group_rows(rg, &file)?;
        let Some(idx) = col_idx else {
            out.push(RowGroupKeyBounds {
                rg_idx,
                num_rows: rg_num_rows,
                null_count: None,
                distinct_count: None,
                is_sorted_asc: false,
                status: StatsStatus::Unknown,
                interval: None,
            });
            continue;
        };

        let leaf = &leaf_cols[idx];
        if leaf.max_rep_level() > 0 {
            out.push(RowGroupKeyBounds {
                rg_idx,
                num_rows: rg_num_rows,
                null_count: None,
                distinct_count: None,
                is_sorted_asc: false,
                status: StatsStatus::Unknown,
                interval: None,
            });
            continue;
        }

        let col_chunk = rg.column(idx);
        let arrow_dt = resolve_arrow_field_type(arrow_schema, leaf.path().parts());
        let max_flat_null_count = Some(rg_num_rows);
        let arrow_type = arrow_dt
            .as_ref()
            .map(|dt| format!("{dt:?}"))
            .unwrap_or_else(|| format!("{:?}", col_chunk.column_type()));
        let is_float = matches!(
            arrow_dt,
            Some(DataType::Float16 | DataType::Float32 | DataType::Float64)
        ) || matches!(
            col_chunk.statistics(),
            Some(Statistics::Float(_) | Statistics::Double(_))
        );

        let rg_page_index = meta.page_index_for_row_group(rg_idx);
        let page_col_index = rg_page_index.column_index(idx);
        let page_nan_count = page_col_index.and_then(sum_page_nan_counts);
        let is_sorted_asc = page_col_index
            .and_then(ColumnIndexMetaData::get_boundary_order)
            .is_some_and(|order| order == BoundaryOrder::ASCENDING);

        let stats = col_chunk.statistics();
        let col_stats = build_column_stats_meta(
            phys_key_col.to_owned(),
            arrow_type,
            arrow_dt.as_ref(),
            is_float,
            stats,
            page_nan_count,
            max_flat_null_count,
            col_chunk.bloom_filter_offset().is_some(),
            col_chunk.column_index_offset().is_some(),
            col_chunk.offset_index_offset().is_some(),
            is_sorted_asc,
            u64::try_from(col_chunk.compressed_size()).unwrap_or(0),
        );

        let interval = if col_stats.status == StatsStatus::Exact && !is_float {
            stats
                .zip(arrow_dt.as_ref())
                .and_then(|(s, dt)| extract_exact_key_interval(s, dt))
        } else {
            None
        };

        out.push(RowGroupKeyBounds {
            rg_idx,
            num_rows: rg_num_rows,
            null_count: col_stats.null_count,
            distinct_count: col_stats.distinct_count,
            is_sorted_asc: col_stats.is_sorted_asc,
            status: col_stats.status,
            interval,
        });
    }
    Ok(out)
}

fn stats_bytes_bounds(stats: &Statistics) -> Option<(&[u8], &[u8])> {
    match stats {
        Statistics::ByteArray(v) => v
            .min_opt()
            .map(|x| x.data())
            .zip(v.max_opt().map(|x| x.data())),
        Statistics::FixedLenByteArray(v) => v
            .min_opt()
            .map(|x| x.data())
            .zip(v.max_opt().map(|x| x.data())),
        _ => None,
    }
}

fn decimal_interval_i128(min: i128, max: i128, scale: i8) -> Option<ExactKeyInterval> {
    (min <= max).then_some(ExactKeyInterval::Decimal {
        min: i256::from_i128(min),
        max: i256::from_i128(max),
        scale,
    })
}

fn extract_exact_key_interval(stats: &Statistics, arrow_dt: &DataType) -> Option<ExactKeyInterval> {
    match arrow_dt {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => None,
        DataType::Boolean => match stats {
            Statistics::Boolean(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                (min <= max).then_some(ExactKeyInterval::Int(i128::from(min), i128::from(max)))
            }
            _ => None,
        },
        DataType::Int8 | DataType::Int16 | DataType::Int32 => match stats {
            Statistics::Int32(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                (min <= max).then_some(ExactKeyInterval::Int(i128::from(min), i128::from(max)))
            }
            _ => None,
        },
        DataType::Int64 => match stats {
            Statistics::Int64(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                (min <= max).then_some(ExactKeyInterval::Int(i128::from(min), i128::from(max)))
            }
            _ => None,
        },
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => match stats {
            Statistics::Int32(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                let (min_u, max_u) = (u128::from(min as u32), u128::from(max as u32));
                (min_u <= max_u).then_some(ExactKeyInterval::UInt(min_u, max_u))
            }
            Statistics::Int64(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                let (min_u, max_u) = (u128::from(min as u64), u128::from(max as u64));
                (min_u <= max_u).then_some(ExactKeyInterval::UInt(min_u, max_u))
            }
            _ => None,
        },
        DataType::Date32 => match stats {
            Statistics::Int32(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                (min <= max).then_some(ExactKeyInterval::DateDays(i64::from(min), i64::from(max)))
            }
            _ => None,
        },
        DataType::Timestamp(tu, _) => match stats {
            Statistics::Int64(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                if min > max {
                    return None;
                }
                let unit = match tu {
                    TimeUnit::Second => KeyTimeUnit::Second,
                    TimeUnit::Millisecond => KeyTimeUnit::Millisecond,
                    TimeUnit::Microsecond => KeyTimeUnit::Microsecond,
                    TimeUnit::Nanosecond => KeyTimeUnit::Nanosecond,
                };
                Some(ExactKeyInterval::Timestamp {
                    min: i128::from(min),
                    max: i128::from(max),
                    unit,
                })
            }
            _ => None,
        },
        DataType::Decimal32(_, s) => match stats {
            Statistics::Int32(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                decimal_interval_i128(i128::from(min), i128::from(max), *s)
            }
            _ => {
                let (min_b, max_b) = stats_bytes_bounds(stats)?;
                let min = i128::from(i32::from_be_bytes(sign_extend_be::<4>(min_b)?));
                let max = i128::from(i32::from_be_bytes(sign_extend_be::<4>(max_b)?));
                decimal_interval_i128(min, max, *s)
            }
        },
        DataType::Decimal64(_, s) => match stats {
            Statistics::Int64(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                decimal_interval_i128(i128::from(min), i128::from(max), *s)
            }
            _ => {
                let (min_b, max_b) = stats_bytes_bounds(stats)?;
                let min = i128::from(i64::from_be_bytes(sign_extend_be::<8>(min_b)?));
                let max = i128::from(i64::from_be_bytes(sign_extend_be::<8>(max_b)?));
                decimal_interval_i128(min, max, *s)
            }
        },
        DataType::Decimal128(_, s) => match stats {
            Statistics::Int32(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                decimal_interval_i128(i128::from(min), i128::from(max), *s)
            }
            Statistics::Int64(v) => {
                let (&min, &max) = v.min_opt().zip(v.max_opt())?;
                decimal_interval_i128(i128::from(min), i128::from(max), *s)
            }
            _ => {
                let (min_b, max_b) = stats_bytes_bounds(stats)?;
                let min = i128::from_be_bytes(sign_extend_be::<16>(min_b)?);
                let max = i128::from_be_bytes(sign_extend_be::<16>(max_b)?);
                decimal_interval_i128(min, max, *s)
            }
        },
        DataType::Decimal256(_, s) => {
            let (min_b, max_b) = stats_bytes_bounds(stats)?;
            let min = i256::from_be_bytes(sign_extend_be::<32>(min_b)?);
            let max = i256::from_be_bytes(sign_extend_be::<32>(max_b)?);
            (min <= max).then_some(ExactKeyInterval::Decimal {
                min,
                max,
                scale: *s,
            })
        }
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => {
            let (min_b, max_b) = stats_bytes_bounds(stats)?;
            (min_b <= max_b).then(|| ExactKeyInterval::Bytes(min_b.to_vec(), max_b.to_vec()))
        }
        _ => None,
    }
}

/// Row-group-scoped selection plan guaranteeing non-overlapping, in-bounds `RowSelection`.
#[derive(Debug)]
pub(crate) struct RowGroupSelectionPlan {
    pub(crate) selected_row_groups: Vec<usize>,
    pub(crate) valid_offsets: Vec<u32>,
    pub(crate) selection: RowSelection,
}

/// Build a panic-free row-group-relative [`RowSelection`] from sorted, deduplicated 0-based file row offsets.
///
/// Offsets `>= file_num_rows` are filtered out cleanly. Returns `None` if no valid offsets exist.
pub(crate) fn build_row_group_selection(
    parquet_meta: &ParquetMetaData,
    sorted_deduped_offsets: &[u32],
    file: impl std::fmt::Display,
) -> Result<Option<RowGroupSelectionPlan>> {
    if sorted_deduped_offsets.is_empty() {
        return Ok(None);
    }

    let mut selected_row_groups = Vec::new();
    let mut valid_offsets = Vec::new();
    let mut ranges: Vec<Range<usize>> = Vec::new();

    let mut cursor = 0_usize;
    let mut rg_start_row = 0_u64;
    let mut selected_base_row = 0_usize;

    for (rg_idx, rg) in parquet_meta.row_groups().iter().enumerate() {
        let rg_rows = row_group_rows(rg, &file)?;
        let rg_end_row = rg_start_row.saturating_add(rg_rows);

        while cursor < sorted_deduped_offsets.len()
            && u64::from(sorted_deduped_offsets[cursor]) < rg_start_row
        {
            cursor += 1;
        }

        let rg_slice_start = cursor;
        while cursor < sorted_deduped_offsets.len()
            && u64::from(sorted_deduped_offsets[cursor]) < rg_end_row
        {
            let file_off = sorted_deduped_offsets[cursor];
            let local_off = usize::try_from(u64::from(file_off) - rg_start_row).unwrap_or(0);
            let rel_off = selected_base_row + local_off;
            if let Some(last) = ranges.last_mut()
                && last.end == rel_off
            {
                last.end += 1;
            } else {
                ranges.push(rel_off..rel_off + 1);
            }
            valid_offsets.push(file_off);
            cursor += 1;
        }

        if cursor > rg_slice_start {
            selected_row_groups.push(rg_idx);
            selected_base_row =
                selected_base_row.saturating_add(usize::try_from(rg_rows).unwrap_or(0));
        }

        rg_start_row = rg_end_row;
        if cursor >= sorted_deduped_offsets.len() {
            break;
        }
    }

    if ranges.is_empty() || valid_offsets.is_empty() {
        return Ok(None);
    }

    let selection = RowSelection::from_consecutive_ranges(ranges.into_iter(), selected_base_row);
    if !selection.selects_any() {
        return Ok(None);
    }

    Ok(Some(RowGroupSelectionPlan {
        selected_row_groups,
        valid_offsets,
        selection,
    }))
}

/// Resolve top-level column names using `ProjectionMask::roots` so literal `.` in column names works,
/// optionally failing when a requested column is missing (used for single-file sources).
pub(crate) fn build_projection_mask_with_strict(
    schema_descr: &SchemaDescriptor,
    projected_columns: Option<&[String]>,
    error_on_missing: bool,
) -> Result<ProjectionMask> {
    let Some(cols) = projected_columns else {
        return Ok(ProjectionMask::all());
    };

    let root_fields = schema_descr.root_schema().get_fields();
    let mut root_indices = Vec::with_capacity(cols.len());

    for col_name in cols {
        if let Some(idx) = root_fields.iter().position(|f| f.name() == col_name) {
            if !root_indices.contains(&idx) {
                root_indices.push(idx);
            }
        } else if error_on_missing {
            return Err(LakeDiffError::SchemaIncompatible(format!(
                "projected column `{col_name}` not found in parquet schema"
            )));
        }
    }

    Ok(ProjectionMask::roots(schema_descr, root_indices))
}

fn is_pure_dictionary_chunk(col_chunk: &ColumnChunkMetaData) -> bool {
    if col_chunk.dictionary_page_offset().is_none() {
        return false;
    }
    if let Some(page_stats) = col_chunk.page_encoding_stats() {
        let mut saw_dict_data_page = false;
        for stat in page_stats {
            if stat.count <= 0 {
                continue;
            }
            if matches!(stat.page_type, PageType::DATA_PAGE | PageType::DATA_PAGE_V2) {
                if matches!(
                    stat.encoding,
                    Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
                ) {
                    saw_dict_data_page = true;
                } else {
                    return false;
                }
            }
        }
        return saw_dict_data_page;
    }
    if let Some(mask) = col_chunk.page_encoding_stats_mask() {
        return mask.is_only(Encoding::RLE_DICTIONARY) || mask.is_only(Encoding::PLAIN_DICTIONARY);
    }
    // Fallback when page_encoding_stats is absent: require dictionary encoding in encodings_mask
    // and reject unencoded DELTA_* fallback encodings (PLAIN is expected for the dictionary page).
    let mask = col_chunk.encodings_mask();
    if mask.as_i32() == 0 {
        return true;
    }
    let has_dict_enc =
        mask.is_set(Encoding::RLE_DICTIONARY) || mask.is_set(Encoding::PLAIN_DICTIONARY);
    let has_delta_fallback = mask.is_set(Encoding::DELTA_BYTE_ARRAY)
        || mask.is_set(Encoding::DELTA_LENGTH_BYTE_ARRAY)
        || mask.is_set(Encoding::DELTA_BINARY_PACKED);
    has_dict_enc && !has_delta_fallback
}

/// Build an optimized Arrow reader schema for `ArrowReaderOptions::with_schema` /
/// `ArrowReaderMetadata::try_new`:
/// 1. Maps `PhysicalType::INT96` to `Timestamp(Microsecond, None)` to avoid silent i64 ns wrap.
/// 2. Rewrites top-level `Utf8 | LargeUtf8` to `Dictionary(Int32, Utf8)` when every row group uses
///    dictionary encoding without unencoded `PLAIN`/`DELTA_*` fallback and average value width is `< 1024 B`,
///    or to `Utf8View` otherwise.
/// 3. Rewrites `Binary | LargeBinary` to `BinaryView`.
///
/// Returns `None` if no field changed.
#[must_use]
pub fn build_optimized_reader_schema(
    base_schema: &Schema,
    parquet_meta: &ParquetMetaData,
) -> Option<SchemaRef> {
    build_arrow_reader_schema_hint(parquet_meta, base_schema, None)
}

fn col_avg_uncompressed_width(
    row_groups: &[RowGroupMetaData],
    col_idx: usize,
    total_rows: u64,
) -> u64 {
    let total_uncompressed: u64 = row_groups
        .iter()
        .map(|rg| u64::try_from(rg.column(col_idx).uncompressed_size()).unwrap_or(0))
        .sum();
    total_uncompressed / total_rows
}

fn build_schema_hint_inner(
    parquet_meta: &ParquetMetaData,
    base_schema: &Schema,
    projected_columns: Option<&[String]>,
    promote_views: bool,
) -> Option<SchemaRef> {
    let schema_descr = parquet_meta.file_metadata().schema_descr();
    let pq_fields = schema_descr.root_schema().get_fields();
    let leaf_cols = schema_descr.columns();
    let total_rows = file_rows_hint(parquet_meta.file_metadata()).max(1);
    let row_groups = parquet_meta.row_groups();

    let mut changed = false;
    let mut new_fields = Vec::with_capacity(base_schema.fields().len());

    for field in base_schema.fields() {
        let is_projected =
            projected_columns.is_none_or(|cols| cols.iter().any(|c| c == field.name()));
        if !is_projected {
            new_fields.push(Arc::clone(field));
            continue;
        }

        let leaf_match = leaf_cols.iter().enumerate().find(|(_, c)| {
            let parts = c.path().parts();
            parts.len() == 1 && parts[0] == *field.name()
        });

        let new_dt = if let Some((col_idx, leaf)) = leaf_match {
            if leaf.physical_type() == PhysicalType::INT96 {
                Some(DataType::Timestamp(TimeUnit::Microsecond, None))
            } else {
                match field.data_type() {
                    DataType::Utf8 | DataType::LargeUtf8 => {
                        let avg_width = col_avg_uncompressed_width(row_groups, col_idx, total_rows);
                        let has_pure_dict = !row_groups.is_empty()
                            && row_groups
                                .iter()
                                .all(|rg| is_pure_dictionary_chunk(rg.column(col_idx)));
                        if has_pure_dict && avg_width < 1024 {
                            Some(DataType::Dictionary(
                                Box::new(DataType::Int32),
                                Box::new(DataType::Utf8),
                            ))
                        } else if promote_views && avg_width < 4096 {
                            Some(DataType::Utf8View)
                        } else {
                            None
                        }
                    }
                    DataType::Binary | DataType::LargeBinary if promote_views => {
                        let avg_width = col_avg_uncompressed_width(row_groups, col_idx, total_rows);
                        (avg_width < 4096).then_some(DataType::BinaryView)
                    }
                    _ => None,
                }
            }
        } else {
            None
        };

        let (annotated_field, variant_changed) =
            if let Some(pq_type) = pq_fields.iter().find(|p| p.name() == field.name()) {
                annotate_field_variant_logical_types(field, pq_type)
            } else {
                (field.as_ref().clone(), false)
            };
        if variant_changed {
            changed = true;
        }

        if let Some(dt) = new_dt
            && &dt != annotated_field.data_type()
        {
            changed = true;
            new_fields.push(Arc::new(annotated_field.with_data_type(dt)));
        } else {
            new_fields.push(Arc::new(annotated_field));
        }
    }

    if !changed {
        None
    } else {
        Some(Arc::new(Schema::new_with_metadata(
            new_fields,
            base_schema.metadata().clone(),
        )))
    }
}

/// Build an Arrow schema hint for `ArrowReaderOptions::with_schema`, optionally scoped to
/// `projected_columns`.
///
/// Promotes `Utf8/LargeUtf8 -> Utf8View` and `Binary/LargeBinary -> BinaryView` only when
/// `avg_width < 4096` so wide blobs do not pin decompressed pages in `ViewBuffer`.
///
/// Returns `None` if no projected field changed.
#[must_use]
pub fn build_arrow_reader_schema_hint(
    parquet_meta: &ParquetMetaData,
    base_schema: &Schema,
    projected_columns: Option<&[String]>,
) -> Option<SchemaRef> {
    build_schema_hint_inner(parquet_meta, base_schema, projected_columns, true)
}

/// Build an Arrow schema hint for sparse `RowSelection` hydration.
///
/// Promotes ONLY `INT96 -> Timestamp(Microsecond, None)` and pure narrow `Dictionary(Int32, Utf8)`
/// (`avg_width < 1024`), and NEVER promotes `Utf8`/`Binary` to `Utf8View`/`BinaryView`.
#[must_use]
pub fn build_hydration_schema_hint(
    parquet_meta: &ParquetMetaData,
    base_schema: &Schema,
    projected_columns: Option<&[String]>,
) -> Option<SchemaRef> {
    build_schema_hint_inner(parquet_meta, base_schema, projected_columns, false)
}

/// Merge Arrow schemas across a directory of Parquet part-files.
///
/// Rejects duplicate root column names within any single file, unions fields in deterministic
/// order, marks fields missing from any file as `nullable = true`, and widens compatible types.
pub fn merge_directory_schemas(schemas: &[SchemaRef]) -> Result<SchemaRef> {
    merge_parquet_schemas(schemas)
}

/// Merge directory schemas while skipping 0-row part-files as schema tie-breakers when
/// non-empty part-files exist (still validating every file for duplicate root names).
pub(crate) fn merge_directory_schemas_with_counts(
    schemas_with_rows: &[(SchemaRef, u64)],
) -> Result<SchemaRef> {
    for (schema, _) in schemas_with_rows {
        let mut seen: HashSet<&str> = HashSet::with_capacity(schema.fields().len());
        for field in schema.fields() {
            if !seen.insert(field.name().as_str()) {
                return Err(LakeDiffError::SchemaIncompatible(format!(
                    "duplicate root column `{}` in parquet schema",
                    field.name()
                )));
            }
        }
    }

    let non_empty: Vec<SchemaRef> = schemas_with_rows
        .iter()
        .filter(|(_, rows)| *rows > 0)
        .map(|(s, _)| Arc::clone(s))
        .collect();
    if non_empty.is_empty() {
        let all: Vec<SchemaRef> = schemas_with_rows
            .iter()
            .map(|(s, _)| Arc::clone(s))
            .collect();
        merge_directory_schemas(&all)
    } else {
        merge_directory_schemas(&non_empty)
    }
}

/// Merge Parquet Arrow schemas across multiple part-files.
///
/// Rejects duplicate root column names within any single file, unions fields in deterministic
/// order, marks fields missing from any file as `nullable = true`, and widens compatible types.
pub fn merge_parquet_schemas(schemas: &[SchemaRef]) -> Result<SchemaRef> {
    if schemas.is_empty() {
        return Ok(Arc::new(Schema::empty()));
    }

    let mut fields: Vec<Field> = Vec::new();
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    let mut seen_counts: Vec<usize> = Vec::new();

    for schema in schemas {
        let mut file_seen: HashSet<&str> = HashSet::with_capacity(schema.fields().len());
        for field in schema.fields() {
            if !file_seen.insert(field.name().as_str()) {
                return Err(LakeDiffError::SchemaIncompatible(format!(
                    "duplicate root column `{}` in parquet schema",
                    field.name()
                )));
            }

            if let Some(&idx) = name_to_idx.get(field.name()) {
                let existing = &mut fields[idx];
                let widened =
                    widen_data_types(existing.data_type(), field.data_type(), field.name())?;
                let nullable = existing.is_nullable()
                    || field.is_nullable()
                    || matches!(existing.data_type(), DataType::Null)
                    || matches!(field.data_type(), DataType::Null);
                *existing = existing
                    .clone()
                    .with_data_type(widened)
                    .with_nullable(nullable);
                seen_counts[idx] += 1;
            } else {
                let idx = fields.len();
                name_to_idx.insert(field.name().clone(), idx);
                fields.push(field.as_ref().clone());
                seen_counts.push(1);
            }
        }
    }

    let total_files = schemas.len();
    for (field, count) in fields.iter_mut().zip(seen_counts.iter()) {
        if *count < total_files {
            *field = field.clone().with_nullable(true);
        }
    }

    Ok(Arc::new(Schema::new(fields)))
}

fn widen_data_types(a: &DataType, b: &DataType, col_name: &str) -> Result<DataType> {
    if a == b {
        return Ok(a.clone());
    }

    match (a, b) {
        (DataType::Null, other) | (other, DataType::Null) => Ok(other.clone()),
        // Dictionary encoding is a per-file writer choice; the logical column is its value type.
        (DataType::Dictionary(_, v), other) | (other, DataType::Dictionary(_, v)) => {
            widen_data_types(v, other, col_name)
        }
        (DataType::Int32, DataType::Int64) | (DataType::Int64, DataType::Int32) => {
            Ok(DataType::Int64)
        }
        (DataType::UInt32, DataType::UInt64) | (DataType::UInt64, DataType::UInt32) => {
            Ok(DataType::UInt64)
        }
        (DataType::Float32, DataType::Float64) | (DataType::Float64, DataType::Float32) => {
            Ok(DataType::Float64)
        }
        (
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View,
        ) => Ok(DataType::Utf8),
        (
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView,
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView,
        ) => Ok(DataType::Binary),
        (DataType::List(fa), DataType::List(fb)) => {
            let inner = widen_data_types(fa.data_type(), fb.data_type(), col_name)?;
            Ok(DataType::List(Arc::new(Field::new("element", inner, true))))
        }
        (DataType::LargeList(fa), DataType::LargeList(fb)) => {
            let inner = widen_data_types(fa.data_type(), fb.data_type(), col_name)?;
            Ok(DataType::LargeList(Arc::new(Field::new(
                "element", inner, true,
            ))))
        }
        _ => Err(LakeDiffError::SchemaIncompatible(format!(
            "incompatible types for column `{col_name}`: {a:?} vs {b:?}"
        ))),
    }
}

/// Estimate the maximum per-reader row-group working set (bytes) and average uncompressed
/// row width (bytes) across all row groups for the requested top-level `projected_columns`.
pub(crate) fn estimate_parquet_scan_footprint(
    parquet_meta: &ParquetMetaData,
    projected_columns: Option<&[String]>,
) -> (u64, usize) {
    let schema_descr = parquet_meta.file_metadata().schema_descr();
    let leaf_cols = schema_descr.columns();
    let total_rows = file_rows_hint(parquet_meta.file_metadata());

    let mut max_est_reader_bytes = 0_u64;
    let mut total_proj_uncompressed = 0_u64;
    let mut total_uncompressed = 0_u64;

    for rg in parquet_meta.row_groups() {
        let rg_total_uncompressed = u64::try_from(rg.total_byte_size()).unwrap_or(0);
        total_uncompressed = total_uncompressed.saturating_add(rg_total_uncompressed);

        let mut rg_uncompressed = 0_u64;
        let mut rg_compressed = 0_u64;
        let mut proj_leaf_cols = 0_u64;

        for (col_idx, col_chunk) in rg.columns().iter().enumerate() {
            let include = match projected_columns {
                None => true,
                Some(cols) => {
                    let root_name = leaf_cols
                        .get(col_idx)
                        .and_then(|c| c.path().parts().first())
                        .map(String::as_str);
                    root_name.is_some_and(|r| cols.iter().any(|p| p == r))
                }
            };
            if include {
                rg_uncompressed = rg_uncompressed
                    .saturating_add(u64::try_from(col_chunk.uncompressed_size()).unwrap_or(0));
                rg_compressed = rg_compressed
                    .saturating_add(u64::try_from(col_chunk.compressed_size()).unwrap_or(0));
                proj_leaf_cols = proj_leaf_cols.saturating_add(1);
            }
        }

        total_proj_uncompressed = total_proj_uncompressed.saturating_add(rg_uncompressed);
        let est_reader_bytes = rg_uncompressed
            .max(rg_compressed)
            .saturating_add(rg_compressed)
            .saturating_add(proj_leaf_cols.saturating_mul(512 * 1024));
        max_est_reader_bytes = max_est_reader_bytes.max(est_reader_bytes);
    }

    let row_bytes_total = if total_proj_uncompressed > 0 {
        total_proj_uncompressed
    } else {
        total_uncompressed
    };
    let est_row_bytes = usize::try_from(row_bytes_total / total_rows.max(1))
        .unwrap_or(64)
        .max(16);

    (max_est_reader_bytes, est_row_bytes)
}

/// Build a `ColumnChunkMask` for the requested page-index column names.
pub(crate) fn build_page_index_mask(
    schema_descr: &SchemaDescriptor,
    page_index_columns: &[String],
) -> ColumnChunkMask {
    if page_index_columns.is_empty() {
        return ColumnChunkMask::none();
    }

    let mut leaf_indices = Vec::new();
    for (idx, col) in schema_descr.columns().iter().enumerate() {
        let root_name = col.path().parts().first().map(String::as_str);
        let full_name = col.name();
        if page_index_columns
            .iter()
            .any(|target| root_name == Some(target.as_str()) || full_name == target)
        {
            leaf_indices.push(idx);
        }
    }
    ColumnChunkMask::columns(leaf_indices)
}

fn resolve_arrow_field_type(schema: &Schema, path_parts: &[String]) -> Option<DataType> {
    if path_parts.is_empty() {
        return None;
    }
    let joined = path_parts.join(".");
    if let Ok(field) = schema.field_with_name(&joined) {
        return Some(field.data_type().clone());
    }
    let mut current = schema.field_with_name(&path_parts[0]).ok()?.data_type();
    for part in &path_parts[1..] {
        match current {
            DataType::Struct(fields) => {
                current = fields.iter().find(|f| f.name() == part)?.data_type();
            }
            _ => return None,
        }
    }
    Some(current.clone())
}

const LAKEDIFF_LOGICAL_TYPE_META_KEY: &str = "lakediff.logical_type";
const LAKEDIFF_VARIANT_LOGICAL_TYPE_VALUE: &str = "variant";

fn annotate_field_variant_logical_types(
    arrow_field: &Field,
    pq_type: &parquet::schema::types::Type,
) -> (Field, bool) {
    let is_pq_variant = matches!(
        pq_type.get_basic_info().logical_type_ref(),
        Some(parquet::basic::LogicalType::Variant(_))
    );
    if is_pq_variant {
        if !lakediff_core::canonical::is_variant_field(arrow_field) {
            let mut meta = arrow_field.metadata().clone();
            meta.insert(
                LAKEDIFF_LOGICAL_TYPE_META_KEY.to_owned(),
                LAKEDIFF_VARIANT_LOGICAL_TYPE_VALUE.to_owned(),
            );
            return (arrow_field.clone().with_metadata(meta), true);
        }
        return (arrow_field.clone(), false);
    }

    if let (
        DataType::Struct(arrow_children),
        parquet::schema::types::Type::GroupType {
            fields: pq_children,
            ..
        },
    ) = (arrow_field.data_type(), pq_type)
    {
        let mut any_changed = false;
        let updated_children: Vec<Field> = arrow_children
            .iter()
            .map(|child| {
                if let Some(pq_child) = pq_children.iter().find(|p| p.name() == child.name()) {
                    let (updated, changed) = annotate_field_variant_logical_types(child, pq_child);
                    any_changed |= changed;
                    updated
                } else {
                    child.as_ref().clone()
                }
            })
            .collect();
        if any_changed {
            return (
                arrow_field
                    .clone()
                    .with_data_type(DataType::Struct(updated_children.into())),
                true,
            );
        }
    }

    (arrow_field.clone(), false)
}

#[must_use]
pub(crate) fn annotate_variant_logical_types(
    arrow_schema: &SchemaRef,
    schema_descr: &SchemaDescriptor,
) -> SchemaRef {
    let pq_fields = schema_descr.root_schema().get_fields();
    let mut any_changed = false;
    let new_fields: Vec<Field> = arrow_schema
        .fields()
        .iter()
        .map(|arrow_field| {
            if let Some(pq_type) = pq_fields.iter().find(|p| p.name() == arrow_field.name()) {
                let (updated, changed) = annotate_field_variant_logical_types(arrow_field, pq_type);
                any_changed |= changed;
                updated
            } else {
                arrow_field.as_ref().clone()
            }
        })
        .collect();
    if any_changed {
        Arc::new(Schema::new_with_metadata(
            new_fields,
            arrow_schema.metadata().clone(),
        ))
    } else {
        Arc::clone(arrow_schema)
    }
}

/// Extract `FileMeta` (including `ColumnStatsMeta` with float `NaN` pruning guard) from `ParquetMetaData`.
pub(crate) fn extract_file_meta(
    path: String,
    file_size_bytes: Option<u64>,
    parquet_meta: &ParquetMetaData,
    arrow_schema: &Schema,
) -> Result<FileMeta> {
    extract_file_meta_inner(path, file_size_bytes, parquet_meta, arrow_schema, true)
}

pub(crate) fn extract_file_meta_for_diff(
    path: String,
    file_size_bytes: Option<u64>,
    parquet_meta: &ParquetMetaData,
    arrow_schema: &Schema,
) -> Result<FileMeta> {
    extract_file_meta_inner(path, file_size_bytes, parquet_meta, arrow_schema, false)
}

fn extract_file_meta_inner(
    path: String,
    file_size_bytes: Option<u64>,
    parquet_meta: &ParquetMetaData,
    arrow_schema: &Schema,
    include_col_stats: bool,
) -> Result<FileMeta> {
    let file_meta = parquet_meta.file_metadata();
    let num_rows = file_rows(file_meta, &path)?;
    let schema_descr = file_meta.schema_descr();
    let leaf_cols = schema_descr.columns();

    let mut max_estimated_page_bytes: u64 = 0;
    let mut max_estimated_page_column: Option<String> = None;

    let mut row_groups = Vec::with_capacity(parquet_meta.num_row_groups());
    for (rg_idx, rg) in parquet_meta.row_groups().iter().enumerate() {
        let rg_num_rows = row_group_rows(rg, &path)?;
        let rg_page_index = parquet_meta.page_index_for_row_group(rg_idx);
        let mut columns = Vec::with_capacity(rg.num_columns());

        for (col_idx, col_chunk) in rg.columns().iter().enumerate() {
            let col_name = leaf_cols
                .get(col_idx)
                .map(|c| c.path().parts().join("."))
                .unwrap_or_else(|| format!("col_{col_idx}"));

            let est_page_bytes =
                estimate_chunk_max_page_bytes(col_chunk, rg_page_index.offset_index(col_idx));
            if est_page_bytes > max_estimated_page_bytes {
                max_estimated_page_bytes = est_page_bytes;
                max_estimated_page_column = Some(col_name.clone());
            }

            let col_stats = if include_col_stats {
                let arrow_dt = leaf_cols
                    .get(col_idx)
                    .and_then(|c| resolve_arrow_field_type(arrow_schema, c.path().parts()));

                let max_flat_null_count = leaf_cols
                    .get(col_idx)
                    .is_some_and(|c| c.max_rep_level() == 0)
                    .then_some(rg_num_rows);

                let arrow_type = arrow_dt
                    .as_ref()
                    .map(|dt| format!("{dt:?}"))
                    .unwrap_or_else(|| format!("{:?}", col_chunk.column_type()));

                let is_float = matches!(
                    arrow_dt,
                    Some(DataType::Float16 | DataType::Float32 | DataType::Float64)
                ) || matches!(
                    col_chunk.statistics(),
                    Some(Statistics::Float(_) | Statistics::Double(_))
                );

                let page_col_index = rg_page_index.column_index(col_idx);
                let page_nan_count = page_col_index.and_then(sum_page_nan_counts);
                let is_sorted_asc = page_col_index
                    .and_then(ColumnIndexMetaData::get_boundary_order)
                    .is_some_and(|order| order == BoundaryOrder::ASCENDING);

                let stats = col_chunk.statistics();
                build_column_stats_meta(
                    col_name,
                    arrow_type,
                    arrow_dt.as_ref(),
                    is_float,
                    stats,
                    page_nan_count,
                    max_flat_null_count,
                    col_chunk.bloom_filter_offset().is_some(),
                    col_chunk.column_index_offset().is_some(),
                    col_chunk.offset_index_offset().is_some(),
                    is_sorted_asc,
                    u64::try_from(col_chunk.compressed_size()).unwrap_or(0),
                )
            } else {
                ColumnStatsMeta {
                    name: col_name,
                    arrow_type: String::new(),
                    null_count: None,
                    distinct_count: None,
                    nan_count: None,
                    min_display: None,
                    max_display: None,
                    min_f64: None,
                    max_f64: None,
                    min_is_exact: false,
                    max_is_exact: false,
                    status: StatsStatus::Unknown,
                    has_bloom_filter: false,
                    has_column_index: false,
                    has_offset_index: false,
                    is_sorted_asc: false,
                    compressed_bytes: u64::try_from(col_chunk.compressed_size()).unwrap_or(0),
                }
            };
            columns.push(col_stats);
        }

        row_groups.push(RowGroupMeta {
            index: rg_idx,
            num_rows: rg_num_rows,
            total_byte_size: u64::try_from(rg.total_byte_size()).unwrap_or(0),
            compressed_size: u64::try_from(rg.compressed_size()).unwrap_or(0),
            columns,
        });
    }

    Ok(FileMeta {
        path,
        num_rows,
        num_row_groups: parquet_meta.num_row_groups(),
        file_size_bytes,
        row_groups,
        max_estimated_page_bytes,
        max_estimated_page_column,
    })
}

fn estimate_chunk_max_page_bytes(
    col_chunk: &ColumnChunkMetaData,
    offset_index: Option<&parquet::file::page_index::offset_index::OffsetIndexMetaData>,
) -> u64 {
    let chunk_uncompressed = u64::try_from(col_chunk.uncompressed_size()).unwrap_or(0);
    let Some(oi) = offset_index.filter(|oi| !oi.page_locations().is_empty()) else {
        return chunk_uncompressed;
    };

    let chunk_compressed = col_chunk.compressed_size().max(1) as f64;
    let ratio = (chunk_uncompressed as f64) / chunk_compressed;
    let unencoded_bytes = oi.unencoded_byte_array_data_bytes();

    oi.page_locations()
        .iter()
        .enumerate()
        .map(|(page_idx, loc)| {
            let scaled = (f64::from(loc.compressed_page_size.max(0)) * ratio)
                .ceil()
                .max(0.0);
            let scaled_u64 = if scaled.is_finite() && scaled <= u64::MAX as f64 {
                scaled as u64
            } else {
                chunk_uncompressed
            };
            let unenc_u64 = unencoded_bytes
                .and_then(|v| v.get(page_idx))
                .and_then(|&b| u64::try_from(b).ok())
                .unwrap_or(0);
            scaled_u64.max(unenc_u64)
        })
        .max()
        .unwrap_or(chunk_uncompressed)
}

/// Collect unique sorted key/value metadata entries from a Parquet file footer.
pub(crate) fn collect_file_kv_metadata(
    parquet_meta: &ParquetMetaData,
    out: &mut BTreeMap<String, Vec<String>>,
) {
    if let Some(kvs) = parquet_meta.file_metadata().key_value_metadata() {
        for kv in kvs {
            let values = out.entry(kv.key.clone()).or_default();
            if let Some(val) = &kv.value
                && !values.contains(val)
            {
                values.push(val.clone());
                values.sort();
            }
        }
    }
}

fn sum_page_nan_counts(index: &ColumnIndexMetaData) -> Option<u64> {
    index
        .nan_counts()
        .map(|counts| counts.iter().map(|&c| u64::try_from(c).unwrap_or(0)).sum())
}

#[allow(clippy::too_many_arguments)]
fn build_column_stats_meta(
    name: String,
    arrow_type: String,
    arrow_dt: Option<&DataType>,
    is_float: bool,
    stats: Option<&Statistics>,
    page_nan_count: Option<u64>,
    max_flat_null_count: Option<u64>,
    has_bloom_filter: bool,
    has_column_index: bool,
    has_offset_index: bool,
    is_sorted_asc: bool,
    compressed_bytes: u64,
) -> ColumnStatsMeta {
    let Some(stats) = stats else {
        return ColumnStatsMeta {
            name,
            arrow_type,
            null_count: None,
            distinct_count: None,
            nan_count: page_nan_count,
            min_display: None,
            max_display: None,
            min_f64: None,
            max_f64: None,
            min_is_exact: false,
            max_is_exact: false,
            status: if is_float && page_nan_count != Some(0) {
                StatsStatus::NanContaminated
            } else {
                StatsStatus::Unknown
            },
            has_bloom_filter,
            has_column_index,
            has_offset_index,
            is_sorted_asc,
            compressed_bytes,
        };
    };

    let mut null_count = stats.null_count_opt();
    let null_count_invalid =
        max_flat_null_count.is_some_and(|max_rows| null_count.is_some_and(|nc| nc > max_rows));
    if null_count_invalid {
        null_count = None;
    }

    let distinct_count = stats.distinct_count_opt();
    let nan_count = stats.nan_count_opt().or(page_nan_count);
    let (min_display, max_display, min_f64, max_f64) = format_stats_bounds(stats, arrow_dt);

    let mut min_is_exact = stats.min_is_exact();
    let mut max_is_exact = stats.max_is_exact();

    let has_nan_bound = min_f64.is_some_and(f64::is_nan) || max_f64.is_some_and(f64::is_nan);

    let is_deprecated_sensitive = matches!(
        arrow_dt,
        Some(
            DataType::Boolean
                | DataType::Float16
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
                | DataType::FixedSizeBinary(_)
                | DataType::Decimal32(_, _)
                | DataType::Decimal64(_, _)
                | DataType::Decimal128(_, _)
                | DataType::Decimal256(_, _)
        )
    ) || matches!(stats, Statistics::FixedLenByteArray(_));

    let deprecated_untrusted = stats.is_min_max_deprecated()
        && (!stats.is_min_max_backwards_compatible() || is_deprecated_sensitive);

    let is_unsigned = matches!(
        arrow_dt,
        Some(DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64)
    );
    let int_inverted = match stats {
        Statistics::Int32(v) => matches!(
            (v.min_opt(), v.max_opt()),
            (Some(&a), Some(&b)) if if is_unsigned { (a as u32) > (b as u32) } else { a > b }
        ),
        Statistics::Int64(v) => matches!(
            (v.min_opt(), v.max_opt()),
            (Some(&a), Some(&b)) if if is_unsigned { (a as u64) > (b as u64) } else { a > b }
        ),
        _ => false,
    };

    let numeric_inverted =
        int_inverted || matches!((min_f64, max_f64), (Some(min_v), Some(max_v)) if min_v > max_v);
    let utf8_inverted = matches!(
        arrow_dt,
        Some(DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View)
    ) && match stats {
        Statistics::ByteArray(v) => {
            matches!((v.min_opt(), v.max_opt()), (Some(a), Some(b)) if a.data() > b.data())
        }
        Statistics::FixedLenByteArray(v) => {
            matches!((v.min_opt(), v.max_opt()), (Some(a), Some(b)) if a.data() > b.data())
        }
        _ => false,
    };

    // Float NaN pruning guard: if nan_count != Some(0), min/max cannot be trusted for pruning.
    let status = if null_count_invalid || deprecated_untrusted || numeric_inverted || utf8_inverted
    {
        min_is_exact = false;
        max_is_exact = false;
        StatsStatus::Unknown
    } else if is_float && (nan_count != Some(0) || has_nan_bound) {
        min_is_exact = false;
        max_is_exact = false;
        StatsStatus::NanContaminated
    } else if min_display.is_none() && max_display.is_none() {
        StatsStatus::Unknown
    } else if min_is_exact && max_is_exact {
        StatsStatus::Exact
    } else {
        StatsStatus::Truncated
    };

    ColumnStatsMeta {
        name,
        arrow_type,
        null_count,
        distinct_count,
        nan_count,
        min_display,
        max_display,
        min_f64,
        max_f64,
        min_is_exact,
        max_is_exact,
        status,
        has_bloom_filter,
        has_column_index,
        has_offset_index,
        is_sorted_asc,
        compressed_bytes,
    }
}

fn format_hex_bytes(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(2 + bytes.len() * 2);
    out.push_str("0x");
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn sign_extend_be<const N: usize>(bytes: &[u8]) -> Option<[u8; N]> {
    if bytes.is_empty() || bytes.len() > N {
        return None;
    }
    let sign_byte = if (bytes[0] & 0x80) != 0 { 0xFF } else { 0x00 };
    let mut buf = [sign_byte; N];
    buf[N - bytes.len()..].copy_from_slice(bytes);
    Some(buf)
}

fn format_single_bytes_bound(bytes: &[u8], arrow_dt: Option<&DataType>) -> (String, Option<f64>) {
    match arrow_dt {
        Some(DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View) => {
            match std::str::from_utf8(bytes) {
                Ok(s) => (s.to_owned(), None),
                Err(_) => (format_hex_bytes(bytes), None),
            }
        }
        Some(
            DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_),
        ) => (format_hex_bytes(bytes), None),
        Some(DataType::Decimal32(p, s)) => {
            if let Some(buf) = sign_extend_be::<4>(bytes) {
                let val = i32::from_be_bytes(buf);
                let display = Decimal32Type::format_decimal(val, *p, *s);
                let f = f64::from(val) * 10_f64.powi(-i32::from(*s));
                (display, Some(f))
            } else {
                (format_hex_bytes(bytes), None)
            }
        }
        Some(DataType::Decimal64(p, s)) => {
            if let Some(buf) = sign_extend_be::<8>(bytes) {
                let val = i64::from_be_bytes(buf);
                let display = Decimal64Type::format_decimal(val, *p, *s);
                let f = (val as f64) * 10_f64.powi(-i32::from(*s));
                (display, Some(f))
            } else {
                (format_hex_bytes(bytes), None)
            }
        }
        Some(DataType::Decimal128(p, s)) => {
            if let Some(buf) = sign_extend_be::<16>(bytes) {
                let val = i128::from_be_bytes(buf);
                let display = Decimal128Type::format_decimal(val, *p, *s);
                let f = (val as f64) * 10_f64.powi(-i32::from(*s));
                (display, Some(f))
            } else {
                (format_hex_bytes(bytes), None)
            }
        }
        Some(DataType::Decimal256(p, s)) => {
            if let Some(buf) = sign_extend_be::<32>(bytes) {
                let val = <Decimal256Type as arrow_array::types::ArrowPrimitiveType>::Native::from_be_bytes(buf);
                let display = Decimal256Type::format_decimal(val, *p, *s);
                (display, None)
            } else {
                (format_hex_bytes(bytes), None)
            }
        }
        Some(DataType::Float16) => {
            if bytes.len() == 2 {
                let val =
                    <Float16Type as arrow_array::types::ArrowPrimitiveType>::Native::from_le_bytes(
                        [bytes[0], bytes[1]],
                    );
                (val.to_string(), Some(val.to_f64()))
            } else {
                (format_hex_bytes(bytes), None)
            }
        }
        _ => (format_hex_bytes(bytes), None),
    }
}

fn format_bytes_bounds(
    min_bytes: Option<&[u8]>,
    max_bytes: Option<&[u8]>,
    arrow_dt: Option<&DataType>,
) -> (Option<String>, Option<String>, Option<f64>, Option<f64>) {
    let (min_disp, min_f) = match min_bytes.map(|b| format_single_bytes_bound(b, arrow_dt)) {
        Some((d, f)) => (Some(d), f),
        None => (None, None),
    };
    let (max_disp, max_f) = match max_bytes.map(|b| format_single_bytes_bound(b, arrow_dt)) {
        Some((d, f)) => (Some(d), f),
        None => (None, None),
    };
    (min_disp, max_disp, min_f, max_f)
}

fn format_stats_bounds(
    stats: &Statistics,
    arrow_dt: Option<&DataType>,
) -> (Option<String>, Option<String>, Option<f64>, Option<f64>) {
    match stats {
        Statistics::Boolean(v) => (
            v.min_opt().map(|x| x.to_string()),
            v.max_opt().map(|x| x.to_string()),
            v.min_opt().map(|&x| if x { 1.0 } else { 0.0 }),
            v.max_opt().map(|&x| if x { 1.0 } else { 0.0 }),
        ),
        Statistics::Int32(v) => match arrow_dt {
            Some(DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64) => (
                v.min_opt().map(|&x| (x as u32).to_string()),
                v.max_opt().map(|&x| (x as u32).to_string()),
                v.min_opt().map(|&x| f64::from(x as u32)),
                v.max_opt().map(|&x| f64::from(x as u32)),
            ),
            Some(DataType::Decimal32(p, s)) => (
                v.min_opt()
                    .map(|&x| Decimal32Type::format_decimal(x, *p, *s)),
                v.max_opt()
                    .map(|&x| Decimal32Type::format_decimal(x, *p, *s)),
                v.min_opt()
                    .map(|&x| f64::from(x) * 10_f64.powi(-i32::from(*s))),
                v.max_opt()
                    .map(|&x| f64::from(x) * 10_f64.powi(-i32::from(*s))),
            ),
            _ => (
                v.min_opt().map(|x| x.to_string()),
                v.max_opt().map(|x| x.to_string()),
                v.min_opt().map(|&x| f64::from(x)),
                v.max_opt().map(|&x| f64::from(x)),
            ),
        },
        Statistics::Int64(v) => match arrow_dt {
            Some(DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64) => (
                v.min_opt().map(|&x| (x as u64).to_string()),
                v.max_opt().map(|&x| (x as u64).to_string()),
                v.min_opt().map(|&x| (x as u64) as f64),
                v.max_opt().map(|&x| (x as u64) as f64),
            ),
            Some(DataType::Decimal64(p, s)) => (
                v.min_opt()
                    .map(|&x| Decimal64Type::format_decimal(x, *p, *s)),
                v.max_opt()
                    .map(|&x| Decimal64Type::format_decimal(x, *p, *s)),
                v.min_opt()
                    .map(|&x| (x as f64) * 10_f64.powi(-i32::from(*s))),
                v.max_opt()
                    .map(|&x| (x as f64) * 10_f64.powi(-i32::from(*s))),
            ),
            _ => (
                v.min_opt().map(|x| x.to_string()),
                v.max_opt().map(|x| x.to_string()),
                v.min_opt().map(|&x| x as f64),
                v.max_opt().map(|&x| x as f64),
            ),
        },
        Statistics::Int96(v) => (
            v.min_opt().map(|x| format!("{x}")),
            v.max_opt().map(|x| format!("{x}")),
            None,
            None,
        ),
        Statistics::Float(v) => (
            v.min_opt().map(|x| x.to_string()),
            v.max_opt().map(|x| x.to_string()),
            v.min_opt().map(|&x| f64::from(x)),
            v.max_opt().map(|&x| f64::from(x)),
        ),
        Statistics::Double(v) => (
            v.min_opt().map(|x| x.to_string()),
            v.max_opt().map(|x| x.to_string()),
            v.min_opt().copied(),
            v.max_opt().copied(),
        ),
        Statistics::ByteArray(v) => format_bytes_bounds(
            v.min_opt().map(|x| x.data()),
            v.max_opt().map(|x| x.data()),
            arrow_dt,
        ),
        Statistics::FixedLenByteArray(v) => format_bytes_bounds(
            v.min_opt().map(|x| x.data()),
            v.max_opt().map(|x| x.data()),
            arrow_dt,
        ),
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;
    use parquet::data_type::ByteArray;
    use parquet::file::metadata::{ColumnChunkMetaData, FileMetaData, RowGroupMetaData};
    use parquet::file::statistics::ValueStatistics;
    use parquet::schema::types::{ColumnDescriptor, ColumnPath, Type as ParquetType};

    #[test]
    fn merge_parquet_schemas_unions_widens_and_rejects_duplicates() {
        let s1 = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("uid", DataType::UInt32, false),
            Field::new("score", DataType::Float32, false),
            Field::new("name", DataType::Utf8View, false),
            Field::new("payload", DataType::BinaryView, true),
            Field::new(
                "tags",
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, false))),
                false,
            ),
            Field::new("only_left", DataType::Null, true),
        ]));
        let s2 = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("uid", DataType::UInt64, false),
            Field::new("score", DataType::Float64, false),
            Field::new("name", DataType::LargeUtf8, false),
            Field::new("payload", DataType::LargeBinary, true),
            Field::new(
                "tags",
                DataType::List(Arc::new(Field::new("element", DataType::Utf8, true))),
                false,
            ),
            Field::new("only_left", DataType::Int64, false),
            Field::new("added_col", DataType::Boolean, false),
        ]));

        let merged = merge_directory_schemas(&[s1, s2]).unwrap();
        assert_eq!(
            merged.field_with_name("id").unwrap().data_type(),
            &DataType::Int64
        );
        assert_eq!(
            merged.field_with_name("uid").unwrap().data_type(),
            &DataType::UInt64
        );
        assert_eq!(
            merged.field_with_name("score").unwrap().data_type(),
            &DataType::Float64
        );
        assert_eq!(
            merged.field_with_name("name").unwrap().data_type(),
            &DataType::Utf8
        );
        assert_eq!(
            merged.field_with_name("payload").unwrap().data_type(),
            &DataType::Binary
        );
        assert_eq!(
            merged.field_with_name("tags").unwrap().data_type(),
            &DataType::List(Arc::new(Field::new("element", DataType::Utf8, true)))
        );
        let only_left = merged.field_with_name("only_left").unwrap();
        assert_eq!(only_left.data_type(), &DataType::Int64);
        assert!(only_left.is_nullable());
        let added = merged.field_with_name("added_col").unwrap();
        assert!(added.is_nullable());

        let dup = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("id", DataType::Int64, false),
        ]));
        let err = merge_directory_schemas(&[dup]).unwrap_err();
        assert!(matches!(err, LakeDiffError::SchemaIncompatible(_)));

        // 0-row file skipped as schema tie-breaker when non-empty files exist.
        let empty_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, true),
            Field::new("bogus", DataType::Binary, true),
        ]));
        let real_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let merged_non_empty = merge_directory_schemas_with_counts(&[
            (Arc::clone(&empty_schema), 0),
            (Arc::clone(&real_schema), 10),
        ])
        .unwrap();
        assert_eq!(merged_non_empty.fields().len(), 1);
        assert_eq!(
            merged_non_empty.field_with_name("id").unwrap().data_type(),
            &DataType::Int64
        );

        // When all files have 0 rows, fallback merges them normally.
        let merged_all_empty =
            merge_directory_schemas_with_counts(&[(empty_schema, 0), (real_schema, 0)]);
        assert!(matches!(
            merged_all_empty,
            Err(LakeDiffError::SchemaIncompatible(_))
        ));
    }

    #[test]
    fn format_stats_bounds_handles_uint64_non_utf8_binary_and_deprecated_stats() {
        // UInt64 physical Int64 with high bit set (u64::MAX == -1_i64)
        let u64_stats = Statistics::Int64(ValueStatistics::new(
            Some(5_i64),
            Some(-1_i64),
            None,
            Some(0),
            false,
        ));
        let u64_meta = build_column_stats_meta(
            "u".to_owned(),
            "UInt64".to_owned(),
            Some(&DataType::UInt64),
            false,
            Some(&u64_stats),
            None,
            Some(100),
            false,
            false,
            false,
            false,
            0,
        );
        assert_eq!(u64_meta.min_display.as_deref(), Some("5"));
        assert_eq!(
            u64_meta.max_display.as_deref(),
            Some("18446744073709551615")
        );
        assert_eq!(u64_meta.min_f64, Some(5.0));
        assert_eq!(u64_meta.max_f64, Some(u64::MAX as f64));
        assert_eq!(u64_meta.status, StatsStatus::Exact);

        // Non-UTF-8 Binary must format as 0x... and never U+FFFD
        let bin_stats = Statistics::ByteArray(ValueStatistics::new(
            Some(ByteArray::from(vec![0xff, 0x00, 0xab])),
            Some(ByteArray::from(vec![0xff, 0xfe])),
            None,
            Some(0),
            false,
        ));
        let bin_meta = build_column_stats_meta(
            "b".to_owned(),
            "Binary".to_owned(),
            Some(&DataType::Binary),
            false,
            Some(&bin_stats),
            None,
            Some(100),
            false,
            false,
            false,
            false,
            0,
        );
        assert_eq!(bin_meta.min_display.as_deref(), Some("0xff00ab"));
        assert_eq!(bin_meta.max_display.as_deref(), Some("0xfffe"));
        assert_eq!(bin_meta.status, StatsStatus::Exact);

        // Unknown arrow_dt on ByteArray must NOT decode as UTF-8
        let unknown_dt_meta = build_column_stats_meta(
            "raw".to_owned(),
            "BYTE_ARRAY".to_owned(),
            None,
            false,
            Some(&Statistics::ByteArray(ValueStatistics::new(
                Some(ByteArray::from("abc".as_bytes().to_vec())),
                Some(ByteArray::from("xyz".as_bytes().to_vec())),
                None,
                Some(0),
                false,
            ))),
            None,
            Some(100),
            false,
            false,
            false,
            false,
            0,
        );
        assert_eq!(unknown_dt_meta.min_display.as_deref(), Some("0x616263"));
        assert_eq!(unknown_dt_meta.max_display.as_deref(), Some("0x78797a"));

        // Decimal128 big-endian two's complement (12345 with scale 2 -> 123.45)
        let dec_stats = Statistics::ByteArray(ValueStatistics::new(
            Some(ByteArray::from(12345_i128.to_be_bytes().to_vec())),
            Some(ByteArray::from(99999_i128.to_be_bytes().to_vec())),
            None,
            Some(0),
            false,
        ));
        let dec_meta = build_column_stats_meta(
            "d".to_owned(),
            "Decimal128(10, 2)".to_owned(),
            Some(&DataType::Decimal128(10, 2)),
            false,
            Some(&dec_stats),
            None,
            Some(100),
            false,
            false,
            false,
            false,
            0,
        );
        assert_eq!(dec_meta.min_display.as_deref(), Some("123.45"));
        assert_eq!(dec_meta.max_display.as_deref(), Some("999.99"));
        assert_eq!(dec_meta.min_f64, Some(123.45));
        assert_eq!(dec_meta.max_f64, Some(999.99));

        // Deprecated v1 stats on UInt64 -> StatsStatus::Unknown
        let dep_stats = Statistics::Int64(ValueStatistics::new(
            Some(-1_i64),
            Some(5_i64),
            None,
            Some(0),
            true,
        ));
        let dep_meta = build_column_stats_meta(
            "u".to_owned(),
            "UInt64".to_owned(),
            Some(&DataType::UInt64),
            false,
            Some(&dep_stats),
            None,
            Some(100),
            false,
            false,
            false,
            false,
            0,
        );
        assert_eq!(dep_meta.status, StatsStatus::Unknown);
        assert!(!dep_meta.min_is_exact);
        assert!(!dep_meta.max_is_exact);

        // Inverted min > max (numeric & UTF-8) -> StatsStatus::Unknown
        let inv_stats = Statistics::Int32(ValueStatistics::new(
            Some(100),
            Some(10),
            None,
            Some(0),
            false,
        ));
        let inv_meta = build_column_stats_meta(
            "i".to_owned(),
            "Int32".to_owned(),
            Some(&DataType::Int32),
            false,
            Some(&inv_stats),
            None,
            Some(100),
            false,
            false,
            false,
            false,
            0,
        );
        assert_eq!(inv_meta.status, StatsStatus::Unknown);

        let inv_utf8_stats = Statistics::ByteArray(ValueStatistics::new(
            Some(ByteArray::from("zebra".as_bytes().to_vec())),
            Some(ByteArray::from("apple".as_bytes().to_vec())),
            None,
            Some(0),
            false,
        ));
        let inv_utf8_meta = build_column_stats_meta(
            "s".to_owned(),
            "Utf8".to_owned(),
            Some(&DataType::Utf8),
            false,
            Some(&inv_utf8_stats),
            None,
            Some(100),
            false,
            false,
            false,
            false,
            0,
        );
        assert_eq!(inv_utf8_meta.status, StatsStatus::Unknown);

        // Flat null_count > rg.num_rows -> StatsStatus::Unknown and null_count cleared
        let bad_null_stats = Statistics::Int32(ValueStatistics::new(
            Some(1),
            Some(10),
            None,
            Some(101),
            false,
        ));
        let bad_null_meta = build_column_stats_meta(
            "n".to_owned(),
            "Int32".to_owned(),
            Some(&DataType::Int32),
            false,
            Some(&bad_null_stats),
            None,
            Some(100),
            false,
            false,
            false,
            false,
            0,
        );
        assert_eq!(bad_null_meta.status, StatsStatus::Unknown);
        assert_eq!(bad_null_meta.null_count, None);
        assert!(!bad_null_meta.min_is_exact);
        assert!(!bad_null_meta.max_is_exact);

        // Repeated column (max_flat_null_count = None) allows null_count > rg.num_rows
        let repeated_null_meta = build_column_stats_meta(
            "items.element".to_owned(),
            "Int32".to_owned(),
            Some(&DataType::Int32),
            false,
            Some(&bad_null_stats),
            None,
            None,
            false,
            false,
            false,
            false,
            0,
        );
        assert_eq!(repeated_null_meta.status, StatsStatus::Exact);
        assert_eq!(repeated_null_meta.null_count, Some(101));
    }

    #[test]
    fn schema_hint_rewrites_dict_utf8_view_binary_view_and_int96() {
        use parquet::file::metadata::PageEncodingStats;

        let f_dict = Arc::new(
            ParquetType::primitive_type_builder("dict_str", PhysicalType::BYTE_ARRAY)
                .build()
                .unwrap(),
        );
        let f_fallback = Arc::new(
            ParquetType::primitive_type_builder("fallback_str", PhysicalType::BYTE_ARRAY)
                .build()
                .unwrap(),
        );
        let f_plain = Arc::new(
            ParquetType::primitive_type_builder("plain_str", PhysicalType::BYTE_ARRAY)
                .build()
                .unwrap(),
        );
        let f_bin = Arc::new(
            ParquetType::primitive_type_builder("bin_col", PhysicalType::BYTE_ARRAY)
                .build()
                .unwrap(),
        );
        let f_ts = Arc::new(
            ParquetType::primitive_type_builder("ts96", PhysicalType::INT96)
                .build()
                .unwrap(),
        );
        let group = Arc::new(
            ParquetType::group_type_builder("schema")
                .with_fields(vec![
                    f_dict.clone(),
                    f_fallback.clone(),
                    f_plain.clone(),
                    f_bin.clone(),
                    f_ts.clone(),
                ])
                .build()
                .unwrap(),
        );
        let descr = Arc::new(SchemaDescriptor::new(group));

        let c_dict = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_dict,
            0,
            0,
            ColumnPath::from("dict_str"),
        )))
        .set_dictionary_page_offset(Some(4))
        .set_encodings(vec![Encoding::PLAIN, Encoding::RLE_DICTIONARY])
        .set_page_encoding_stats(vec![
            PageEncodingStats {
                page_type: PageType::DICTIONARY_PAGE,
                encoding: Encoding::PLAIN,
                count: 1,
            },
            PageEncodingStats {
                page_type: PageType::DATA_PAGE,
                encoding: Encoding::RLE_DICTIONARY,
                count: 1,
            },
        ])
        .set_total_uncompressed_size(1000)
        .build()
        .unwrap();
        let c_fallback = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_fallback,
            0,
            0,
            ColumnPath::from("fallback_str"),
        )))
        .set_dictionary_page_offset(Some(4))
        .set_encodings(vec![Encoding::PLAIN, Encoding::RLE_DICTIONARY])
        .set_page_encoding_stats(vec![
            PageEncodingStats {
                page_type: PageType::DICTIONARY_PAGE,
                encoding: Encoding::PLAIN,
                count: 1,
            },
            PageEncodingStats {
                page_type: PageType::DATA_PAGE,
                encoding: Encoding::RLE_DICTIONARY,
                count: 1,
            },
            PageEncodingStats {
                page_type: PageType::DATA_PAGE,
                encoding: Encoding::PLAIN,
                count: 1,
            },
        ])
        .set_total_uncompressed_size(1000)
        .build()
        .unwrap();
        let c_plain = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_plain,
            0,
            0,
            ColumnPath::from("plain_str"),
        )))
        .set_total_uncompressed_size(1000)
        .build()
        .unwrap();
        let c_bin = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_bin,
            0,
            0,
            ColumnPath::from("bin_col"),
        )))
        .set_total_uncompressed_size(1000)
        .build()
        .unwrap();
        let c_ts = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_ts,
            0,
            0,
            ColumnPath::from("ts96"),
        )))
        .set_total_uncompressed_size(1200)
        .build()
        .unwrap();

        let rg = RowGroupMetaData::builder(descr.clone())
            .set_num_rows(100)
            .set_column_metadata(vec![c_dict, c_fallback, c_plain, c_bin, c_ts])
            .build()
            .unwrap();
        let file_meta = FileMetaData::new(1, 100, None, None, descr, None);
        let pq_meta = ParquetMetaData::new(file_meta, vec![rg]);

        let base_schema = Schema::new(vec![
            Field::new("dict_str", DataType::Utf8, false),
            Field::new("fallback_str", DataType::Utf8, false),
            Field::new("plain_str", DataType::Utf8, false),
            Field::new("bin_col", DataType::Binary, false),
            Field::new(
                "ts96",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                true,
            ),
        ]);

        let hinted = build_optimized_reader_schema(&base_schema, &pq_meta).unwrap();
        assert_eq!(
            hinted.field_with_name("dict_str").unwrap().data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
        );
        assert_eq!(
            hinted.field_with_name("fallback_str").unwrap().data_type(),
            &DataType::Utf8View
        );
        assert_eq!(
            hinted.field_with_name("plain_str").unwrap().data_type(),
            &DataType::Utf8View
        );
        assert_eq!(
            hinted.field_with_name("bin_col").unwrap().data_type(),
            &DataType::BinaryView
        );
        assert_eq!(
            hinted.field_with_name("ts96").unwrap().data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, None)
        );

        // Hydration hint must ONLY promote INT96 and narrow pure Dictionary, NEVER Utf8View/BinaryView.
        let hyd_hinted = build_hydration_schema_hint(&pq_meta, &base_schema, None).unwrap();
        assert_eq!(
            hyd_hinted.field_with_name("dict_str").unwrap().data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
        );
        assert_eq!(
            hyd_hinted
                .field_with_name("fallback_str")
                .unwrap()
                .data_type(),
            &DataType::Utf8
        );
        assert_eq!(
            hyd_hinted.field_with_name("plain_str").unwrap().data_type(),
            &DataType::Utf8
        );
        assert_eq!(
            hyd_hinted.field_with_name("bin_col").unwrap().data_type(),
            &DataType::Binary
        );
        assert_eq!(
            hyd_hinted.field_with_name("ts96").unwrap().data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, None)
        );
    }

    #[test]
    fn schema_hint_skips_view_promotion_for_wide_columns() {
        let f_wide_str = Arc::new(
            ParquetType::primitive_type_builder("wide_str", PhysicalType::BYTE_ARRAY)
                .build()
                .unwrap(),
        );
        let f_wide_bin = Arc::new(
            ParquetType::primitive_type_builder("wide_bin", PhysicalType::BYTE_ARRAY)
                .build()
                .unwrap(),
        );
        let group = Arc::new(
            ParquetType::group_type_builder("schema")
                .with_fields(vec![f_wide_str.clone(), f_wide_bin.clone()])
                .build()
                .unwrap(),
        );
        let descr = Arc::new(SchemaDescriptor::new(group));
        let c_str = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_wide_str,
            0,
            0,
            ColumnPath::from("wide_str"),
        )))
        .set_total_uncompressed_size(100 * 4096)
        .build()
        .unwrap();
        let c_bin = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_wide_bin,
            0,
            0,
            ColumnPath::from("wide_bin"),
        )))
        .set_total_uncompressed_size(100 * 8192)
        .build()
        .unwrap();
        let rg = RowGroupMetaData::builder(descr.clone())
            .set_num_rows(100)
            .set_column_metadata(vec![c_str, c_bin])
            .build()
            .unwrap();
        let file_meta = FileMetaData::new(1, 100, None, None, descr, None);
        let pq_meta = ParquetMetaData::new(file_meta, vec![rg]);
        let base_schema = Schema::new(vec![
            Field::new("wide_str", DataType::Utf8, false),
            Field::new("wide_bin", DataType::Binary, false),
        ]);
        assert!(build_arrow_reader_schema_hint(&pq_meta, &base_schema, None).is_none());
        assert!(build_hydration_schema_hint(&pq_meta, &base_schema, None).is_none());
    }

    #[test]
    fn should_use_one_col_path_uses_full_scan_limit_and_overrides() {
        let budget = Arc::new(MemoryBudget::new(128 * 1024 * 1024));
        let mut opts = ScanOptions::with_budget(Arc::clone(&budget));
        // P2-8: scan_budget_bytes scopes scan_batch_size / reader cap, NEVER Path B selection.
        opts.scan_budget_bytes = Some(16 * 1024 * 1024);

        let fp_medium = TableScanFootprint {
            est_row_bytes: 256,
            max_rg_proj_data_bytes: 18 * 1024 * 1024, // > 3/4 of 16 MiB, but <= 3/4 of 32 MiB (24 MiB)
            max_col_proj_bytes: 4 * 1024 * 1024,
        };
        assert!(!should_use_one_col_path(fp_medium, &opts));

        let fp_wide = TableScanFootprint {
            est_row_bytes: 4096,
            max_rg_proj_data_bytes: 1024,
            max_col_proj_bytes: 1024,
        };
        assert!(should_use_one_col_path(fp_wide, &opts));

        let fp_huge_rg = TableScanFootprint {
            est_row_bytes: 128,
            max_rg_proj_data_bytes: 25 * 1024 * 1024, // > 24 MiB
            max_col_proj_bytes: 1024,
        };
        assert!(should_use_one_col_path(fp_huge_rg, &opts));

        let fp_huge_col = TableScanFootprint {
            est_row_bytes: 128,
            max_rg_proj_data_bytes: 13 * 1024 * 1024,
            max_col_proj_bytes: 13 * 1024 * 1024, // > 3/8 of 32 MiB (12 MiB)
        };
        assert!(should_use_one_col_path(fp_huge_col, &opts));

        opts.force_path = ScanPathOverride::ForceNormal;
        assert!(!should_use_one_col_path(fp_wide, &opts));

        opts.force_path = ScanPathOverride::ForceOneCol;
        assert!(should_use_one_col_path(
            TableScanFootprint {
                est_row_bytes: 16,
                max_rg_proj_data_bytes: 100,
                max_col_proj_bytes: 100,
            },
            &opts
        ));
    }

    #[test]
    fn compute_reader_cap_honors_overrides_and_divisor() {
        let budget = MemoryBudget::default(); // 128 MiB -> scan_limit = 32 MiB
        assert_eq!(compute_reader_cap(&budget, 0, 0, 128, None, Some(4), 1), 4);
        assert_eq!(compute_reader_cap(&budget, 0, 0, 128, None, Some(4), 2), 2);
        assert_eq!(compute_reader_cap(&budget, 0, 0, 128, None, Some(1), 2), 1);
        // Wide/non-streaming (est_row_bytes >= 4096): 10 MiB RG > (16 MiB / 2) => 1 reader under half-budget override
        assert_eq!(
            compute_reader_cap(
                &budget,
                10 * 1024 * 1024,
                0,
                4096,
                Some(16 * 1024 * 1024),
                Some(4),
                1
            ),
            1
        );
        // Narrow streaming Path A (est_row_bytes < 4096): 10.70 MiB RG uses 4 MiB streaming working set => 2 readers/side
        assert_eq!(
            compute_reader_cap(
                &budget,
                11_219_763,
                0,
                120,
                Some(16 * 1024 * 1024),
                Some(4),
                2
            ),
            2
        );
        // 4 MiB RG under 16 MiB override and max_readers 4 => min(16/4, 4) = 4; divisor 2 => 2
        assert_eq!(
            compute_reader_cap(
                &budget,
                4 * 1024 * 1024,
                0,
                128,
                Some(16 * 1024 * 1024),
                Some(4),
                2
            ),
            2
        );
        // Wide/large-column Path A (14 MiB RG, 4 MiB max_col, est_row = 80): working set ~14 MiB
        // caps readers to 2 on 128 MiB and 1 on 96 MiB, while 1.5 MiB RG still allows 4 readers.
        let b128 = MemoryBudget::new(128 * 1024 * 1024);
        assert_eq!(
            compute_reader_cap(
                &b128,
                14 * 1024 * 1024,
                4 * 1024 * 1024,
                80,
                None,
                Some(4),
                1
            ),
            2
        );
        let b96 = MemoryBudget::new(96 * 1024 * 1024); // scan_limit = 24 MiB -> 14 MiB > 12 MiB => 1
        assert_eq!(
            compute_reader_cap(
                &b96,
                14 * 1024 * 1024,
                4 * 1024 * 1024,
                80,
                None,
                Some(4),
                1
            ),
            1
        );
        assert_eq!(
            compute_reader_cap(&b128, 1_500_000, 400_000, 80, None, Some(4), 1),
            4
        );
    }

    #[test]
    fn reserve_path_b_window_scales_default_cap_with_budget() {
        let b128 = Arc::new(MemoryBudget::new(128 * 1024 * 1024));
        let opts128 = ScanOptions::with_budget(Arc::clone(&b128));
        match reserve_path_b_window(2_000_000, &opts128) {
            PathBWindowPlan::Windowed { window_rows, guard } => {
                assert_eq!(window_rows, 655_360);
                assert_eq!(guard.reserved_bytes(), 655_360 * 32);
            }
            PathBWindowPlan::FallbackBoundedMultiCol { .. } => panic!("expected windowed plan"),
        }

        let b64 = Arc::new(MemoryBudget::new(64 * 1024 * 1024));
        let opts64 = ScanOptions::with_budget(Arc::clone(&b64));
        match reserve_path_b_window(2_000_000, &opts64) {
            PathBWindowPlan::Windowed { window_rows, guard } => {
                assert_eq!(window_rows, 327_680);
                assert_eq!(guard.reserved_bytes(), 327_680 * 32);
            }
            PathBWindowPlan::FallbackBoundedMultiCol { .. } => panic!("expected windowed plan"),
        }
    }

    #[test]
    fn reserve_path_b_window_shrinks_and_falls_back_cleanly() {
        let budget = Arc::new(MemoryBudget::new(lakediff_core::budget::MIN_LIMIT_BYTES)); // 1 MiB -> state_limit = 640 KiB
        let mut opts = ScanOptions::with_budget(Arc::clone(&budget));
        opts.max_window_rows = Some(4096);

        // Full window: 4096 * 32 = 128 KiB fits in 640 KiB
        let plan = reserve_path_b_window(10_000, &opts);
        match &plan {
            PathBWindowPlan::Windowed { window_rows, guard } => {
                assert_eq!(*window_rows, 4096);
                assert_eq!(guard.reserved_bytes(), 4096 * 32);
            }
            PathBWindowPlan::FallbackBoundedMultiCol { .. } => panic!("expected windowed plan"),
        }
        drop(plan);
        assert_eq!(budget.state_used(), 0);

        // Occupy almost all of StatePool so 4096 shrinks down toward path_b_floor_rows (1280 rows = 40 KiB)
        let mut hog = StateBudgetGuard::new(Arc::clone(&budget));
        assert!(hog.try_reserve(budget.state_limit() - 48 * 1024));
        let shrunk = reserve_path_b_window(10_000, &opts);
        match shrunk {
            PathBWindowPlan::Windowed { window_rows, .. } => {
                assert!(window_rows >= budget.path_b_floor_rows());
                assert!(window_rows < 4096);
            }
            PathBWindowPlan::FallbackBoundedMultiCol { .. } => {
                panic!("expected shrunk windowed plan")
            }
        }

        // Exhaust StatePool completely -> must fall back without error
        assert!(hog.try_reserve(budget.state_limit() - budget.state_used()));
        let fallback = reserve_path_b_window(10_000, &opts);
        assert!(matches!(
            fallback,
            PathBWindowPlan::FallbackBoundedMultiCol { batch_size: 16 }
        ));
    }

    #[test]
    fn safe_column_chunk_byte_range_and_overlap_validation() {
        let f = Arc::new(
            ParquetType::primitive_type_builder("id", PhysicalType::INT64)
                .build()
                .unwrap(),
        );
        let col_descr = Arc::new(ColumnDescriptor::new(f, 0, 0, ColumnPath::from("id")));

        let valid_no_dict = ColumnChunkMetaData::builder(Arc::clone(&col_descr))
            .set_data_page_offset(4)
            .set_total_compressed_size(120)
            .build()
            .unwrap();
        assert_eq!(
            safe_column_chunk_byte_range(&valid_no_dict, 500),
            Ok(4..124)
        );

        let valid_with_dict = ColumnChunkMetaData::builder(Arc::clone(&col_descr))
            .set_dictionary_page_offset(Some(4))
            .set_data_page_offset(40)
            .set_total_compressed_size(100)
            .build()
            .unwrap();
        assert_eq!(
            safe_column_chunk_byte_range(&valid_with_dict, 200),
            Ok(4..104)
        );

        let bad_dict_zero = ColumnChunkMetaData::builder(Arc::clone(&col_descr))
            .set_dictionary_page_offset(Some(0))
            .set_data_page_offset(40)
            .set_total_compressed_size(100)
            .build()
            .unwrap();
        assert!(safe_column_chunk_byte_range(&bad_dict_zero, 500).is_err());

        let bad_oob = ColumnChunkMetaData::builder(Arc::clone(&col_descr))
            .set_data_page_offset(100)
            .set_total_compressed_size(101)
            .build()
            .unwrap();
        assert!(safe_column_chunk_byte_range(&bad_oob, 200).is_err());

        let zero_len = ColumnChunkMetaData::builder(col_descr)
            .set_data_page_offset(10)
            .set_total_compressed_size(0)
            .build()
            .unwrap();
        assert!(safe_column_chunk_byte_range(&zero_len, 200).is_err());

        assert!(verify_non_overlapping_ranges(&[100..200, 4..100]).is_ok());
        assert!(verify_non_overlapping_ranges(&[100..200, 4..101]).is_err());
        assert!(verify_non_overlapping_ranges(&[10..10, 20..30]).is_err());
    }

    #[test]
    fn normalize_etag_and_strip_page_index() {
        assert_eq!(
            normalize_strong_32hex_md5_etag("\"D41D8CD98F00B204E9800998ECF8427E\""),
            Some("d41d8cd98f00b204e9800998ecf8427e".to_owned())
        );
        assert_eq!(
            normalize_strong_32hex_md5_etag("d41d8cd98f00b204e9800998ecf8427e"),
            Some("d41d8cd98f00b204e9800998ecf8427e".to_owned())
        );
        assert_eq!(
            normalize_strong_32hex_md5_etag("W/\"d41d8cd98f00b204e9800998ecf8427e\""),
            None
        );
        assert_eq!(
            normalize_strong_32hex_md5_etag("\"d41d8cd98f00b204e9800998ecf8427e-2\""),
            None
        );
        assert_eq!(normalize_strong_32hex_md5_etag("0"), None);

        // Build a real in-memory parquet file with page index, then strip it.
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(arrow_array::Int64Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let mut buf = Vec::new();
        let props = parquet::file::properties::WriterProperties::builder()
            .set_statistics_enabled(parquet::file::properties::EnabledStatistics::Page)
            .build();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let opts = parquet::arrow::arrow_reader::ArrowReaderOptions::new()
            .with_page_index_policy(parquet::file::metadata::PageIndexPolicy::Required);
        let arrow_meta =
            parquet::arrow::arrow_reader::ArrowReaderMetadata::load(&bytes::Bytes::from(buf), opts)
                .unwrap();
        assert!(arrow_meta.metadata().page_index().is_some());
        let stripped = strip_page_index(arrow_meta.metadata());
        assert!(stripped.page_index().is_none());
        assert_eq!(stripped.num_row_groups(), 1);
    }

    #[test]
    fn extract_exact_key_bounds_handles_typed_intervals_and_excludes_floats() {
        let f_id = Arc::new(
            ParquetType::primitive_type_builder("id", PhysicalType::INT64)
                .build()
                .unwrap(),
        );
        let f_ts = Arc::new(
            ParquetType::primitive_type_builder("ts", PhysicalType::INT64)
                .build()
                .unwrap(),
        );
        let f_flt = Arc::new(
            ParquetType::primitive_type_builder("flt", PhysicalType::DOUBLE)
                .build()
                .unwrap(),
        );
        let f_str = Arc::new(
            ParquetType::primitive_type_builder("name", PhysicalType::BYTE_ARRAY)
                .build()
                .unwrap(),
        );
        let group = Arc::new(
            ParquetType::group_type_builder("schema")
                .with_fields(vec![
                    f_id.clone(),
                    f_ts.clone(),
                    f_flt.clone(),
                    f_str.clone(),
                ])
                .build()
                .unwrap(),
        );
        let descr = Arc::new(SchemaDescriptor::new(group));

        let c_id = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_id,
            0,
            0,
            ColumnPath::from("id"),
        )))
        .set_statistics(Statistics::Int64(ValueStatistics::new(
            Some(10),
            Some(20),
            Some(11),
            Some(0),
            false,
        )))
        .build()
        .unwrap();

        let c_ts = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_ts,
            0,
            0,
            ColumnPath::from("ts"),
        )))
        .set_statistics(Statistics::Int64(ValueStatistics::new(
            Some(1_000),
            Some(2_000),
            None,
            Some(0),
            false,
        )))
        .build()
        .unwrap();

        let c_flt = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_flt,
            0,
            0,
            ColumnPath::from("flt"),
        )))
        .set_statistics(Statistics::Double(ValueStatistics::new(
            Some(-0.0),
            Some(0.0),
            None,
            Some(0),
            false,
        )))
        .build()
        .unwrap();

        let c_str = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_str,
            0,
            0,
            ColumnPath::from("name"),
        )))
        .set_statistics(Statistics::ByteArray(ValueStatistics::new(
            Some(ByteArray::from("aa")),
            Some(ByteArray::from("zz")),
            None,
            Some(0),
            false,
        )))
        .build()
        .unwrap();

        let rg = RowGroupMetaData::builder(descr.clone())
            .set_num_rows(11)
            .set_column_metadata(vec![c_id, c_ts, c_flt, c_str])
            .build()
            .unwrap();
        let file_meta = FileMetaData::new(1, 11, None, None, descr, None);
        let pq_meta = ParquetMetaData::new(file_meta, vec![rg]);

        let arrow_schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("flt", DataType::Float64, false),
            Field::new("name", DataType::Utf8, false),
        ]);

        let id_bounds =
            extract_exact_key_bounds_from_metadata(&pq_meta, &arrow_schema, "id", "t.parquet")
                .unwrap();
        assert_eq!(id_bounds.len(), 1);
        assert_eq!(id_bounds[0].status, StatsStatus::Exact);
        assert_eq!(id_bounds[0].distinct_count, Some(11));
        assert_eq!(id_bounds[0].interval, Some(ExactKeyInterval::Int(10, 20)));

        let ts_bounds =
            extract_exact_key_bounds_from_metadata(&pq_meta, &arrow_schema, "ts", "t.parquet")
                .unwrap();
        assert_eq!(
            ts_bounds[0].interval,
            Some(ExactKeyInterval::Timestamp {
                min: 1_000,
                max: 2_000,
                unit: KeyTimeUnit::Microsecond,
            })
        );

        let flt_bounds =
            extract_exact_key_bounds_from_metadata(&pq_meta, &arrow_schema, "flt", "t.parquet")
                .unwrap();
        assert_eq!(flt_bounds[0].interval, None);

        let str_bounds =
            extract_exact_key_bounds_from_metadata(&pq_meta, &arrow_schema, "name", "t.parquet")
                .unwrap();
        assert_eq!(
            str_bounds[0].interval,
            Some(ExactKeyInterval::Bytes(b"aa".to_vec(), b"zz".to_vec()))
        );

        let missing =
            extract_exact_key_bounds_from_metadata(&pq_meta, &arrow_schema, "absent", "t.parquet")
                .unwrap();
        assert_eq!(missing[0].status, StatsStatus::Unknown);
        assert_eq!(missing[0].interval, None);
    }

    #[tokio::test]
    async fn default_lake_source_methods_and_open_hashed_scan_emit_per_chunk_float_deltas() {
        struct TwoBatchMockSource {
            batches: Vec<IndexedBatch>,
            schema: SchemaRef,
        }

        impl LakeSource for TwoBatchMockSource {
            fn uri_display(&self) -> &str {
                "mock://two-batch"
            }

            fn snapshot_meta(
                &self,
            ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
                let schema = Arc::clone(&self.schema);
                Box::pin(async move {
                    Ok(TableSnapshotMeta {
                        uri: "mock://two-batch".to_owned(),
                        schema_fields: vec![
                            ("id".to_owned(), "Int64".to_owned()),
                            ("v".to_owned(), "Float64".to_owned()),
                        ],
                        arrow_schema: Some(schema),
                        total_rows: 4,
                        total_files: 1,
                        files: Vec::new(),
                        max_rg_uncompressed_bytes: 128,
                        est_row_bytes: 16,
                        ..Default::default()
                    })
                })
            }

            fn open_scan(&self, _opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>> {
                let (tx, rx) = mpsc::channel(4);
                let batches: Vec<RecordBatch> =
                    self.batches.iter().map(|b| b.batch.clone()).collect();
                tokio::spawn(async move {
                    for b in batches {
                        if tx.send(Ok(b)).await.is_err() {
                            break;
                        }
                    }
                });
                Ok(rx)
            }

            fn open_indexed_scan(
                &self,
                _opts: ScanOptions,
            ) -> Result<mpsc::Receiver<Result<IndexedBatch>>> {
                let (tx, rx) = mpsc::channel(4);
                let batches = self.batches.clone();
                tokio::spawn(async move {
                    for b in batches {
                        if tx.send(Ok(b)).await.is_err() {
                            break;
                        }
                    }
                });
                Ok(rx)
            }

            fn hydrate_rows(
                &self,
                _requests: &[HydrationRequest],
                _projected_columns: &[String],
            ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
                Box::pin(async move { Ok(Vec::new()) })
            }
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Float64, false),
        ]));
        let b1 = IndexedBatch {
            file_idx: 0,
            batch: RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(arrow_array::Int64Array::from(vec![1, 2])),
                    Arc::new(arrow_array::Float64Array::from(vec![-0.0, 1.0])),
                ],
            )
            .unwrap(),
            row_offsets: RowOffsetOrigin::Contiguous(0),
        };
        let b2 = IndexedBatch {
            file_idx: 0,
            batch: RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(arrow_array::Int64Array::from(vec![3, 4])),
                    Arc::new(arrow_array::Float64Array::from(vec![f64::NAN, -0.0])),
                ],
            )
            .unwrap(),
            row_offsets: RowOffsetOrigin::Contiguous(2),
        };
        let src = TwoBatchMockSource {
            batches: vec![b1, b2],
            schema,
        };

        let fp = src.scan_footprint(None).await.unwrap();
        assert_eq!(fp.est_row_bytes, 16);
        assert_eq!(fp.max_rg_proj_data_bytes, 128);
        assert!(src.file_identity_metadata().await.unwrap().is_empty());
        assert!(
            src.row_group_chunk_hashes(0, &[0], &[])
                .await
                .unwrap()
                .is_empty()
        );
        assert!(src.exact_key_bounds("id").await.unwrap().is_empty());
        assert!(
            src.hydrate_columns_cached(&[], &["id".to_owned()], &MemoryBudget::default())
                .await
                .unwrap()
                .is_empty()
        );

        let plan = Arc::new(CompiledHashPlan::for_snapshot(
            &["id".to_owned()],
            &["v".to_owned()],
        ));
        let mut rx = src
            .open_hashed_scan(
                ScanOptions::with_budget(Arc::new(MemoryBudget::default())),
                plan,
            )
            .unwrap();
        let c1 = rx.recv().await.unwrap().unwrap();
        let c2 = rx.recv().await.unwrap().unwrap();
        assert!(rx.recv().await.is_none());

        assert_eq!(c1.records.len(), 2);
        assert_eq!(c1.canonicalized_float_count, 1); // only -0.0 in chunk 1
        assert_eq!(c2.records.len(), 2);
        assert_eq!(c2.canonicalized_float_count, 2); // NaN + -0.0 in chunk 2 (per-chunk delta, NOT cumulative 3)
    }

    #[test]
    fn collect_file_kv_metadata_sorts_and_dedups_values() {
        use parquet::file::metadata::{FileMetaData, KeyValue};
        use parquet::schema::types::{SchemaDescriptor, Type};

        let schema = Arc::new(
            Type::group_type_builder("schema")
                .with_fields(vec![Arc::new(
                    Type::primitive_type_builder("id", PhysicalType::INT64)
                        .build()
                        .unwrap(),
                )])
                .build()
                .unwrap(),
        );
        let descr = Arc::new(SchemaDescriptor::new(schema));

        let m1 = ParquetMetaData::new(
            FileMetaData::new(
                1,
                1,
                None,
                Some(vec![
                    KeyValue::new("writer".to_owned(), Some("duckdb".to_owned())),
                    KeyValue::new("writer".to_owned(), Some("arrow".to_owned())),
                    KeyValue::new("empty_val".to_owned(), None),
                ]),
                Arc::clone(&descr),
                None,
            ),
            vec![],
        );
        let m2 = ParquetMetaData::new(
            FileMetaData::new(
                1,
                1,
                None,
                Some(vec![
                    KeyValue::new("writer".to_owned(), Some("arrow".to_owned())),
                    KeyValue::new("writer".to_owned(), Some("spark".to_owned())),
                ]),
                descr,
                None,
            ),
            vec![],
        );

        let mut kv = BTreeMap::new();
        collect_file_kv_metadata(&m1, &mut kv);
        collect_file_kv_metadata(&m2, &mut kv);

        assert_eq!(
            kv.get("writer"),
            Some(&vec![
                "arrow".to_owned(),
                "duckdb".to_owned(),
                "spark".to_owned()
            ])
        );
        assert_eq!(kv.get("empty_val"), Some(&Vec::new()));
    }

    #[test]
    fn extract_file_meta_estimates_max_page_bytes_with_and_without_offset_index() {
        use parquet::file::metadata::{ColumnChunkMetaData, FileMetaData, RowGroupMetaData};
        use parquet::file::page_index::offset_index::{OffsetIndexMetaData, PageLocation};
        use parquet::schema::types::{SchemaDescriptor, Type};

        let schema = Arc::new(
            Type::group_type_builder("schema")
                .with_fields(vec![
                    Arc::new(
                        Type::primitive_type_builder("id", PhysicalType::INT64)
                            .build()
                            .unwrap(),
                    ),
                    Arc::new(
                        Type::primitive_type_builder("payload", PhysicalType::BYTE_ARRAY)
                            .build()
                            .unwrap(),
                    ),
                ])
                .build()
                .unwrap(),
        );
        let descr = Arc::new(SchemaDescriptor::new(schema));

        let id_chunk = ColumnChunkMetaData::builder(descr.column(0))
            .set_total_compressed_size(100)
            .set_total_uncompressed_size(200)
            .build()
            .unwrap();
        let payload_chunk = ColumnChunkMetaData::builder(descr.column(1))
            .set_total_compressed_size(1_000)
            .set_total_uncompressed_size(4_000)
            .build()
            .unwrap();

        let rg = RowGroupMetaData::builder(Arc::clone(&descr))
            .set_num_rows(10)
            .set_total_byte_size(4_200)
            .set_column_metadata(vec![id_chunk, payload_chunk])
            .build()
            .unwrap();

        let arrow_schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("payload", DataType::Utf8, false),
        ]);

        let meta_no_oi = ParquetMetaData::new(
            FileMetaData::new(1, 10, None, None, Arc::clone(&descr), None),
            vec![rg.clone()],
        );
        let fm_no_oi =
            extract_file_meta("no_oi.parquet".to_owned(), None, &meta_no_oi, &arrow_schema)
                .unwrap();
        assert_eq!(fm_no_oi.max_estimated_page_bytes, 4_000);
        assert_eq!(
            fm_no_oi.max_estimated_page_column.as_deref(),
            Some("payload")
        );

        let payload_oi = OffsetIndexMetaData {
            page_locations: vec![
                PageLocation {
                    offset: 0,
                    compressed_page_size: 250,
                    first_row_index: 0,
                },
                PageLocation {
                    offset: 250,
                    compressed_page_size: 750,
                    first_row_index: 5,
                },
            ],
            unencoded_byte_array_data_bytes: Some(vec![500, 3_500]),
        };
        let id_oi = OffsetIndexMetaData {
            page_locations: vec![PageLocation {
                offset: 0,
                compressed_page_size: 100,
                first_row_index: 0,
            }],
            unencoded_byte_array_data_bytes: None,
        };
        let mut page_index =
            parquet::file::metadata::page_index::PageIndexBuilder::try_new(1, 2).unwrap();
        page_index.try_put_offset_index(id_oi, 0, 0).unwrap();
        page_index.try_put_offset_index(payload_oi, 0, 1).unwrap();
        let meta_with_oi =
            ParquetMetaData::new(FileMetaData::new(1, 10, None, None, descr, None), vec![rg])
                .into_builder()
                .set_page_index(Some(Arc::new(page_index.build())))
                .build();

        let fm_with_oi = extract_file_meta(
            "with_oi.parquet".to_owned(),
            None,
            &meta_with_oi,
            &arrow_schema,
        )
        .unwrap();
        assert_eq!(fm_with_oi.max_estimated_page_bytes, 3_500);
        assert_eq!(
            fm_with_oi.max_estimated_page_column.as_deref(),
            Some("payload")
        );
    }

    #[test]
    fn annotate_variant_logical_types_marks_unannotated_variant_and_respects_extension() {
        use parquet::basic::{LogicalType, Repetition, Type as PhysicalType, VariantType};
        use parquet::schema::types::Type;

        let metadata_leaf = Arc::new(
            Type::primitive_type_builder("metadata", PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::REQUIRED)
                .build()
                .unwrap(),
        );
        let value_leaf = Arc::new(
            Type::primitive_type_builder("value", PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .build()
                .unwrap(),
        );
        let v_unannotated = Arc::new(
            Type::group_type_builder("v_plain")
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(Some(LogicalType::Variant(VariantType {
                    specification_version: None,
                })))
                .with_fields(vec![Arc::clone(&metadata_leaf), Arc::clone(&value_leaf)])
                .build()
                .unwrap(),
        );
        let v_with_ext = Arc::new(
            Type::group_type_builder("v_ext")
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(Some(LogicalType::Variant(VariantType {
                    specification_version: None,
                })))
                .with_fields(vec![metadata_leaf, value_leaf])
                .build()
                .unwrap(),
        );
        let root = Arc::new(
            Type::group_type_builder("schema")
                .with_fields(vec![v_unannotated, v_with_ext])
                .build()
                .unwrap(),
        );
        let descr = SchemaDescriptor::new(root);

        let variant_struct = DataType::Struct(
            vec![
                Field::new("metadata", DataType::Binary, false),
                Field::new("value", DataType::Binary, true),
            ]
            .into(),
        );
        let mut ext_meta = HashMap::new();
        ext_meta.insert(
            "ARROW:extension:name".to_owned(),
            "arrow.parquet.variant".to_owned(),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("v_plain", variant_struct.clone(), true),
            Field::new("v_ext", variant_struct, true).with_metadata(ext_meta),
        ]));

        let annotated = annotate_variant_logical_types(&schema, &descr);
        assert_eq!(
            annotated
                .field_with_name("v_plain")
                .unwrap()
                .metadata()
                .get(LAKEDIFF_LOGICAL_TYPE_META_KEY)
                .map(String::as_str),
            Some(LAKEDIFF_VARIANT_LOGICAL_TYPE_VALUE)
        );
        assert!(
            !annotated
                .field_with_name("v_ext")
                .unwrap()
                .metadata()
                .contains_key(LAKEDIFF_LOGICAL_TYPE_META_KEY)
        );
    }
}
