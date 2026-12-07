use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::future::Future;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, OnceLock};

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use lakediff_core::hasher::{
    ColumnMajorAccumulator, CompiledColumnSource, CompiledHashColumn, CompiledHashPlan,
    DefaultScalar, ROW_INIT_SEED, fold_u128_to_u64,
};
use lakediff_core::spill::{InFlightRecord, RowLoc};
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReader,
    ParquetRecordBatchReaderBuilder, RowSelection,
};
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData};
use parquet::schema::types::SchemaDescriptor;
use tokio::sync::{Semaphore, mpsc};
use twox_hash::xxhash3_128::Hasher as Xxh3_128;

use crate::row_counts::{row_group_rows, row_group_rows_hint};
use crate::traits::{
    ChunkHashOutcome, ExactKeyInterval, FileContentIdentity, HashedBatchChunk, HydratedBatch,
    HydrationRequest, INLINED_FILE_IDX_BIT, IndexedBatch, LakeSource, LeafChunkDescriptor,
    PageSkipSummary, PathBWindowPlan, RowGroupChunkDescriptor, RowGroupKeyBounds, RowOffsetOrigin,
    ScanOptions, StatsStatus, TableScanFootprint, TableSnapshotMeta, WorkerBatchObserver,
    annotate_variant_logical_types, build_arrow_reader_schema_hint, build_hydration_schema_hint,
    build_page_index_mask, build_projection_mask_with_strict, build_row_group_selection,
    collect_file_kv_metadata, compute_reader_cap, estimate_parquet_scan_footprint,
    extract_exact_key_bounds_from_metadata, extract_file_meta, is_inlined_file_idx,
    merge_directory_schemas_with_counts, path_a_streaming_working_set, reserve_path_b_window,
    safe_column_chunk_byte_range, should_use_one_col_path, strip_page_index,
    verify_non_overlapping_ranges,
};
use crate::uri::{extract_hive_partitions, resolve_local_parquet_files};

const PARQUET_ENCRYPTED_MAGIC: [u8; 4] = *b"PARE";
const CHUNK_HASH_READ_BUF_BYTES: usize = 64 * 1024;
const PATH_B_EMIT_CHUNK_ROWS: usize = 8_192;

/// Wraps a local `File` with a `64 KiB` `BufReader` so `parquet-rs` avoids 8 KiB syscall churn.
#[derive(Debug)]
struct BufferedChunkFile {
    file: File,
    len: u64,
}

impl BufferedChunkFile {
    fn from_file(file: File) -> Result<Self> {
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }

    fn try_clone_file(file: &File) -> Result<Self> {
        Self::from_file(file.try_clone()?)
    }
}

impl parquet::file::reader::Length for BufferedChunkFile {
    fn len(&self) -> u64 {
        self.len
    }
}

impl parquet::file::reader::ChunkReader for BufferedChunkFile {
    type T = BufReader<File>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        let mut reader = self.file.try_clone()?;
        reader.seek(SeekFrom::Start(start))?;
        Ok(BufReader::with_capacity(CHUNK_HASH_READ_BUF_BYTES, reader))
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<bytes::Bytes> {
        let mut buf = vec![0u8; length];
        let mut reader = self.file.try_clone()?;
        reader.seek(SeekFrom::Start(start))?;
        reader.read_exact(&mut buf)?;
        Ok(bytes::Bytes::from(buf))
    }
}

/// Cap concurrent local Parquet readers dynamically against `ScanPool` (`budget.scan_limit()`)
/// and `budget.max_local_readers()` using the largest projected row-group reader footprint.
#[must_use]
pub(crate) fn compute_local_reader_cap(budget: &MemoryBudget, max_est_reader_bytes: u64) -> usize {
    compute_reader_cap(budget, max_est_reader_bytes, 0, usize::MAX, None, None, 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LocalFileIdentity {
    dev: u64,
    ino: u64,
    len: u64,
    mtime_nanos: Option<i128>,
}

fn capture_fd_identity(file: &File) -> Result<LocalFileIdentity> {
    let meta = file.metadata()?;
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| i128::from(d.as_secs()) * 1_000_000_000 + i128::from(d.subsec_nanos()));
    #[cfg(unix)]
    let (dev, ino) = {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino())
    };
    #[cfg(not(unix))]
    let (dev, ino) = (0_u64, 0_u64);
    Ok(LocalFileIdentity {
        dev,
        ino,
        len: meta.len(),
        mtime_nanos,
    })
}

fn open_verified_local_file(
    cached_identities: &[OnceLock<LocalFileIdentity>],
    file_idx: usize,
    path: &Path,
) -> Result<File> {
    let file = File::open(path)?;
    let id = capture_fd_identity(&file)?;
    if let Some(lock) = cached_identities.get(file_idx) {
        if let Some(expected) = lock.get() {
            if *expected != id {
                return Err(LakeDiffError::SnapshotMutated(format!(
                    "local Parquet file `{}` changed during diff (expected {:?}, found {:?})",
                    path.display(),
                    expected,
                    id
                )));
            }
        } else {
            let _ = lock.set(id);
            if let Some(expected) = lock.get()
                && *expected != id
            {
                return Err(LakeDiffError::SnapshotMutated(format!(
                    "local Parquet file `{}` changed during diff (expected {:?}, found {:?})",
                    path.display(),
                    expected,
                    id
                )));
            }
        }
    }
    Ok(file)
}

fn open_verified_local_parquet_file(
    cached_identities: &[OnceLock<LocalFileIdentity>],
    file_idx: usize,
    path: &Path,
) -> Result<File> {
    let mut file = open_verified_local_file(cached_identities, file_idx, path)?;
    let mut magic = [0_u8; 4];
    let n = file.read(&mut magic)?;
    check_parquet_magic_bytes(&magic[..n], path)?;
    file.rewind()?;
    Ok(file)
}

/// Local filesystem Parquet source supporting single files and directories of `*.parquet`.
#[derive(Debug, Clone)]
pub struct LocalParquetSource {
    uri_display: String,
    root_dir: Option<PathBuf>,
    files: Vec<PathBuf>,
    cached_footers: Arc<OnceLock<Vec<Arc<ParquetMetaData>>>>,
    cached_hydration_meta: Arc<Vec<OnceLock<ArrowReaderMetadata>>>,
    cached_file_identities: Arc<Vec<OnceLock<LocalFileIdentity>>>,
}

impl LocalParquetSource {
    /// Create a `LocalParquetSource` from a local file or directory path.
    pub fn new(uri_display: String, path: &Path) -> Result<Self> {
        let files = resolve_local_parquet_files(path)?;
        let root_dir = if path.is_dir() {
            Some(path.to_path_buf())
        } else {
            None
        };
        let cached_hydration_meta = Arc::new((0..files.len()).map(|_| OnceLock::new()).collect());
        let cached_file_identities = Arc::new((0..files.len()).map(|_| OnceLock::new()).collect());
        Ok(Self {
            uri_display,
            root_dir,
            files,
            cached_footers: Arc::new(OnceLock::new()),
            cached_hydration_meta,
            cached_file_identities,
        })
    }

    /// Create a `LocalParquetSource` over an explicit, manifest-pinned list of Parquet files.
    ///
    /// Files are de-duplicated (duplicates are an error), sorted lexicographically for a stable
    /// `file_idx` assignment, and must all exist as regular files. No directory globbing happens
    /// and no Hive partition columns are synthesized (same as passing single files).
    pub fn from_files(uri_display: String, files: &[PathBuf]) -> Result<Self> {
        if files.is_empty() {
            return Err(LakeDiffError::InvalidUri {
                uri: uri_display,
                reason: "explicit file list is empty".to_owned(),
            });
        }
        let mut sorted: Vec<PathBuf> = Vec::with_capacity(files.len());
        for f in files {
            let meta = std::fs::metadata(f).map_err(|e| LakeDiffError::InvalidUri {
                uri: f.display().to_string(),
                reason: format!("listed file is missing or unreadable: {e}"),
            })?;
            if !meta.is_file() {
                return Err(LakeDiffError::InvalidUri {
                    uri: f.display().to_string(),
                    reason: "listed path is not a regular file".to_owned(),
                });
            }
            // Canonicalize so `dir/a.parquet`, `/abs/dir/a.parquet`, and symlinks to the same
            // file are recognised as one file (duplicates are an error, never double-scanned).
            sorted.push(std::fs::canonicalize(f)?);
        }
        sorted.sort();
        if let Some(w) = sorted.windows(2).find(|w| w[0] == w[1]) {
            return Err(LakeDiffError::InvalidUri {
                uri: uri_display,
                reason: format!(
                    "explicit file list contains `{}` more than once",
                    w[0].display()
                ),
            });
        }
        let cached_hydration_meta = Arc::new((0..sorted.len()).map(|_| OnceLock::new()).collect());
        let cached_file_identities = Arc::new((0..sorted.len()).map(|_| OnceLock::new()).collect());
        Ok(Self {
            uri_display,
            root_dir: None,
            files: sorted,
            cached_footers: Arc::new(OnceLock::new()),
            cached_hydration_meta,
            cached_file_identities,
        })
    }

    fn compute_channel_cap(&self, opts: &ScanOptions) -> usize {
        if let Some(metas) = self.cached_footers.get() {
            let mut max_est_reader_bytes = 0_u64;
            let mut max_est_row_bytes = 0_usize;
            for (idx, meta) in metas.iter().enumerate() {
                if let Ok(file_idx) = u32::try_from(idx)
                    && opts.skip_file_indices.contains(&file_idx)
                {
                    continue;
                }
                let (est_reader, est_row) =
                    estimate_parquet_scan_footprint(meta, opts.projected_columns.as_deref());
                max_est_reader_bytes = max_est_reader_bytes.max(est_reader);
                max_est_row_bytes = max_est_row_bytes.max(est_row);
            }
            if max_est_reader_bytes > (opts.budget.scan_limit() as u64) / 2 {
                return 1;
            }
            return opts.budget.wide_row_channel_cap(max_est_row_bytes);
        }
        opts.budget.wide_row_channel_cap(0)
    }
}

impl LakeSource for LocalParquetSource {
    fn uri_display(&self) -> &str {
        &self.uri_display
    }

    fn local_input_paths(&self) -> Vec<PathBuf> {
        self.root_dir.iter().chain(&self.files).cloned().collect()
    }

    fn snapshot_meta(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
        let uri_display = self.uri_display.clone();
        let root_dir = self.root_dir.clone();
        let files = self.files.clone();
        let cached_footers = Arc::clone(&self.cached_footers);
        let cached_identities = Arc::clone(&self.cached_file_identities);
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                read_local_snapshot_meta(
                    uri_display,
                    root_dir.as_deref(),
                    &files,
                    &cached_footers,
                    &cached_identities,
                    true,
                )
            })
            .await
            .map_err(|e| LakeDiffError::External(format!("metadata task failed: {e}")))?
        })
    }

    fn snapshot_meta_for_diff(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
        let uri_display = self.uri_display.clone();
        let root_dir = self.root_dir.clone();
        let files = self.files.clone();
        let cached_footers = Arc::clone(&self.cached_footers);
        let cached_identities = Arc::clone(&self.cached_file_identities);
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                read_local_snapshot_meta(
                    uri_display,
                    root_dir.as_deref(),
                    &files,
                    &cached_footers,
                    &cached_identities,
                    false,
                )
            })
            .await
            .map_err(|e| LakeDiffError::External(format!("metadata task failed: {e}")))?
        })
    }

    fn open_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>> {
        let channel_cap = self.compute_channel_cap(&opts);
        let (tx, rx) = mpsc::channel(channel_cap);
        self.spawn_scan_workers(opts, LocalScanSink::Plain(tx));
        Ok(rx)
    }

    fn open_indexed_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<IndexedBatch>>> {
        let channel_cap = self.compute_channel_cap(&opts);
        let (tx, rx) = mpsc::channel(channel_cap);
        self.spawn_scan_workers(opts, LocalScanSink::Indexed(tx));
        Ok(rx)
    }

    fn hydrate_rows(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_rows_with_budget(requests, projected_columns, &MemoryBudget::default())
    }

    fn hydrate_rows_with_budget(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_local_impl(requests, projected_columns, budget, false)
    }

    fn scan_footprint(
        &self,
        projected_columns: Option<&[String]>,
    ) -> Pin<Box<dyn Future<Output = Result<TableScanFootprint>> + Send + '_>> {
        let files = self.files.clone();
        let cached_footers = self.cached_footers.get().cloned();
        let cached_identities = Arc::clone(&self.cached_file_identities);
        let proj = projected_columns.map(<[String]>::to_vec);
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                compute_local_scan_footprint(
                    &files,
                    cached_footers.as_deref(),
                    &cached_identities,
                    proj.as_deref(),
                )
            })
            .await
            .map_err(|e| LakeDiffError::External(format!("scan footprint task failed: {e}")))?
        })
    }

    fn open_hashed_scan(
        &self,
        opts: ScanOptions,
        hash_plan: Arc<CompiledHashPlan>,
    ) -> Result<mpsc::Receiver<Result<HashedBatchChunk>>> {
        let channel_cap = self.compute_channel_cap(&opts).max(1);
        let (tx, rx) = mpsc::channel(channel_cap);
        self.spawn_hashed_scan_workers(opts, hash_plan, tx);
        Ok(rx)
    }

    fn file_identity_metadata(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<FileContentIdentity>>> + Send + '_>> {
        let files = self.files.clone();
        let root_dir = self.root_dir.clone();
        let cached_identities = Arc::clone(&self.cached_file_identities);
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                collect_local_file_identities(&files, root_dir.as_deref(), &cached_identities)
            })
            .await
            .map_err(|e| LakeDiffError::External(format!("file identity task failed: {e}")))?
        })
    }

    fn row_group_chunk_hashes(
        &self,
        file_idx: u32,
        rg_indices: &[usize],
        aligned_root_cols: &[String],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<ChunkHashOutcome>>> + Send + '_>> {
        let files = self.files.clone();
        let root_dir = self.root_dir.clone();
        let cached_footers = self.cached_footers.get().cloned();
        let cached_identities = Arc::clone(&self.cached_file_identities);
        let rg_indices = rg_indices.to_vec();
        let aligned_root_cols = aligned_root_cols.to_vec();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                compute_local_row_group_chunk_hashes(
                    &files,
                    root_dir.as_deref(),
                    cached_footers.as_deref(),
                    &cached_identities,
                    file_idx,
                    &rg_indices,
                    &aligned_root_cols,
                )
            })
            .await
            .map_err(|e| LakeDiffError::External(format!("chunk hash task failed: {e}")))?
        })
    }

    fn exact_key_bounds(
        &self,
        key_column: &str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<RowGroupKeyBounds>>>> + Send + '_>> {
        let files = self.files.clone();
        let root_dir = self.root_dir.clone();
        let cached_footers = self.cached_footers.get().cloned();
        let cached_identities = Arc::clone(&self.cached_file_identities);
        let key_col = key_column.to_owned();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                compute_local_exact_key_bounds(
                    &files,
                    root_dir.as_deref(),
                    cached_footers.as_deref(),
                    &cached_identities,
                    &key_col,
                )
            })
            .await
            .map_err(|e| LakeDiffError::External(format!("exact key bounds task failed: {e}")))?
        })
    }

    fn hydrate_columns_cached(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_local_impl(requests, projected_columns, budget, true)
    }
}

impl LocalParquetSource {
    fn hydrate_local_impl(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
        one_col_cached: bool,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        let requests = requests.to_vec();
        let projected_columns = projected_columns.to_vec();
        let files = self.files.clone();
        let root_dir = self.root_dir.clone();
        let cached_hydration_meta = Arc::clone(&self.cached_hydration_meta);
        let cached_file_identities = Arc::clone(&self.cached_file_identities);
        let cached_footers = self.cached_footers.get().cloned();
        let scan_limit = budget.scan_limit();
        let budget_arc = Arc::new(MemoryBudget::new(budget.total_bytes()));
        Box::pin(async move {
            if requests.is_empty() {
                return Ok(Vec::new());
            }

            let mut grouped: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            for req in requests {
                if is_inlined_file_idx(req.file_idx) {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "hydration file_idx {:#x} carries INLINED_FILE_IDX_BIT for a Parquet source",
                        req.file_idx
                    )));
                }
                let idx = usize::try_from(req.file_idx).map_err(|_| {
                    LakeDiffError::InvalidContract("file_idx exceeds usize".to_owned())
                })?;
                if idx >= files.len() {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "hydration file_idx {} out of bounds (total files: {})",
                        req.file_idx,
                        files.len()
                    )));
                }
                grouped
                    .entry(req.file_idx)
                    .or_default()
                    .extend(req.row_offsets);
            }

            let max_concurrent = if scan_limit <= 32 * 1024 * 1024 {
                1
            } else {
                budget_arc.max_local_readers().clamp(1, 2)
            };
            let semaphore = Arc::new(Semaphore::new(max_concurrent));
            let projected = Arc::new(projected_columns);
            let is_single_file = files.len() == 1;
            let mut handles = Vec::with_capacity(grouped.len());

            for (file_idx, mut offsets) in grouped {
                offsets.sort_unstable();
                offsets.dedup();
                if offsets.is_empty() {
                    continue;
                }
                let path = files[file_idx as usize].clone();
                let root_dir = root_dir.clone();
                let sem = Arc::clone(&semaphore);
                let proj = Arc::clone(&projected);
                let b_clone = Arc::clone(&budget_arc);
                let cache_arc = Arc::clone(&cached_hydration_meta);
                let identities_arc = Arc::clone(&cached_file_identities);
                let fallback_footer = cached_footers
                    .as_ref()
                    .and_then(|v| v.get(file_idx as usize))
                    .map(Arc::clone);
                let handle = tokio::task::spawn(async move {
                    let permit = sem.acquire_owned().await.map_err(|e| {
                        LakeDiffError::External(format!("hydration semaphore closed: {e}"))
                    })?;
                    tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let cache_slot = one_col_cached.then(|| &cache_arc[file_idx as usize]);
                        if one_col_cached {
                            hydrate_single_local_file_one_col_cached(
                                file_idx,
                                &path,
                                root_dir.as_deref(),
                                is_single_file,
                                &offsets,
                                &proj,
                                &b_clone,
                                max_concurrent,
                                cache_slot,
                                fallback_footer,
                                &identities_arc,
                            )
                        } else {
                            hydrate_single_local_file(
                                file_idx,
                                &path,
                                root_dir.as_deref(),
                                is_single_file,
                                &offsets,
                                &proj,
                                &b_clone,
                                max_concurrent,
                                fallback_footer,
                                &identities_arc,
                            )
                        }
                    })
                    .await
                    .map_err(|e| LakeDiffError::External(format!("hydration task failed: {e}")))?
                });
                handles.push(handle);
            }

            let mut out = Vec::new();
            for handle in handles {
                let batches = handle.await.map_err(|e| {
                    LakeDiffError::External(format!("hydration join failed: {e}"))
                })??;
                out.extend(batches);
            }

            out.sort_by_key(|b| (b.file_idx, b.row_offsets.first().copied().unwrap_or(0)));
            Ok(out)
        })
    }
}

#[derive(Clone)]
enum LocalScanSink {
    Plain(mpsc::Sender<Result<RecordBatch>>),
    Indexed(mpsc::Sender<Result<IndexedBatch>>),
}

impl LocalScanSink {
    fn is_closed(&self) -> bool {
        match self {
            Self::Plain(tx) => tx.is_closed(),
            Self::Indexed(tx) => tx.is_closed(),
        }
    }

    fn send_batch(&self, file_idx: u32, start_offset: u32, batch: RecordBatch) -> bool {
        self.send_batch_with_origin(file_idx, RowOffsetOrigin::Contiguous(start_offset), batch)
    }

    fn send_batch_with_origin(
        &self,
        file_idx: u32,
        row_offsets: RowOffsetOrigin,
        batch: RecordBatch,
    ) -> bool {
        match self {
            Self::Plain(tx) => tx.blocking_send(Ok(batch)).is_ok(),
            Self::Indexed(tx) => tx
                .blocking_send(Ok(IndexedBatch {
                    file_idx,
                    batch,
                    row_offsets,
                }))
                .is_ok(),
        }
    }

    fn send_err_blocking(&self, err: LakeDiffError) {
        match self {
            Self::Plain(tx) => {
                let _ = tx.blocking_send(Err(err));
            }
            Self::Indexed(tx) => {
                let _ = tx.blocking_send(Err(err));
            }
        }
    }

    async fn send_err(&self, err: LakeDiffError) {
        match self {
            Self::Plain(tx) => {
                let _ = tx.send(Err(err)).await;
            }
            Self::Indexed(tx) => {
                let _ = tx.send(Err(err)).await;
            }
        }
    }
}

impl LocalParquetSource {
    fn spawn_scan_workers(&self, opts: ScanOptions, sink: LocalScanSink) {
        let files = self.files.clone();
        let total_files = files.len();
        let is_single_file = total_files == 1;
        let root_dir = self.root_dir.clone();
        let cached_footers = self.cached_footers.get().cloned();
        let cached_identities = Arc::clone(&self.cached_file_identities);
        tokio::spawn(async move {
            let mut active: Vec<(u32, PathBuf)> = Vec::with_capacity(files.len());
            for (idx, path) in files.iter().enumerate() {
                let Ok(file_idx) = u32::try_from(idx) else {
                    sink.send_err(LakeDiffError::InvalidContract(
                        "file count exceeds u32::MAX".to_owned(),
                    ))
                    .await;
                    return;
                };
                if file_idx >= INLINED_FILE_IDX_BIT {
                    sink.send_err(LakeDiffError::InvalidContract(
                        "file count exceeds INLINED_FILE_IDX_BIT limit".to_owned(),
                    ))
                    .await;
                    return;
                }
                if !opts.skip_file_indices.contains(&file_idx) {
                    active.push((file_idx, path.clone()));
                }
            }

            if active.is_empty() {
                return;
            }

            let inspect_active = active.clone();
            let proj_cols = opts.projected_columns.clone();
            let inspect_root = root_dir.clone();
            let skip_indices = opts.skip_file_indices.clone();
            let inspect_identities = Arc::clone(&cached_identities);
            type FileRgPlan = Vec<(u32, PathBuf, Vec<(usize, u32)>)>;
            let inspect_res =
                tokio::task::spawn_blocking(move || -> Result<(u64, usize, FileRgPlan)> {
                    let mut max_est_bytes = 0_u64;
                    let mut max_est_row_bytes = 0_usize;
                    let mut file_rgs = Vec::with_capacity(inspect_active.len());
                    let mut seen_projected: HashSet<String> = HashSet::new();

                    if let Some(ref cols) = proj_cols
                        && !is_single_file
                        && !skip_indices.is_empty()
                        && let Some(ref footers) = cached_footers
                    {
                        for (idx, meta) in footers.iter().enumerate() {
                            if let Ok(file_idx) = u32::try_from(idx)
                                && skip_indices.contains(&file_idx)
                            {
                                for f in meta
                                    .file_metadata()
                                    .schema_descr()
                                    .root_schema()
                                    .get_fields()
                                {
                                    if cols.iter().any(|c| c == f.name()) {
                                        seen_projected.insert(f.name().to_owned());
                                    }
                                }
                                if let Some(ref root) = inspect_root {
                                    for (k, _) in extract_hive_partitions(root, &files[idx]) {
                                        if cols.iter().any(|c| c == &k) {
                                            seen_projected.insert(k);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for (file_idx, path) in inspect_active {
                        let file = open_verified_local_parquet_file(
                            &inspect_identities,
                            file_idx as usize,
                            &path,
                        )?;
                        let meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
                            .map_err(|e| {
                                LakeDiffError::Parquet(format!("{}: {e}", path.display()))
                            })?;
                        if let Some(ref cols) = proj_cols {
                            let root_fields = meta
                                .metadata()
                                .file_metadata()
                                .schema_descr()
                                .root_schema()
                                .get_fields();
                            let hive_parts = inspect_root
                                .as_deref()
                                .map(|root| extract_hive_partitions(root, &path))
                                .unwrap_or_default();
                            for col in cols {
                                let in_file = root_fields.iter().any(|f| f.name() == col)
                                    || hive_parts.iter().any(|(k, _)| k == col);
                                if in_file {
                                    seen_projected.insert(col.clone());
                                } else if is_single_file {
                                    return Err(LakeDiffError::SchemaIncompatible(format!(
                                        "projected column `{col}` not found in {}",
                                        path.display()
                                    )));
                                }
                            }
                        }

                        let (est_bytes, est_row_bytes) =
                            estimate_parquet_scan_footprint(meta.metadata(), proj_cols.as_deref());
                        max_est_bytes = max_est_bytes.max(est_bytes);
                        max_est_row_bytes = max_est_row_bytes.max(est_row_bytes);

                        let mut rg_offsets = Vec::with_capacity(meta.metadata().num_row_groups());
                        let mut row_acc = 0_u64;
                        for (rg_idx, rg) in meta.metadata().row_groups().iter().enumerate() {
                            let start_u32 = u32::try_from(row_acc).map_err(|_| {
                                LakeDiffError::InvalidContract(
                                    "file row offset exceeds u32::MAX".to_owned(),
                                )
                            })?;
                            rg_offsets.push((rg_idx, start_u32));
                            row_acc = row_acc.saturating_add(row_group_rows(rg, path.display())?);
                        }
                        file_rgs.push((file_idx, path, rg_offsets));
                    }

                    if let Some(ref cols) = proj_cols
                        && !is_single_file
                        && (skip_indices.is_empty() || cached_footers.is_some())
                    {
                        for col in cols {
                            if !seen_projected.contains(col) {
                                return Err(LakeDiffError::SchemaIncompatible(format!(
                                    "projected column `{col}` not found in any parquet file"
                                )));
                            }
                        }
                    }

                    Ok((max_est_bytes, max_est_row_bytes, file_rgs))
                })
                .await;

            let (max_est_reader_bytes, max_est_row_bytes, file_rgs) = match inspect_res {
                Ok(Ok(res)) => res,
                Ok(Err(err)) => {
                    sink.send_err(err).await;
                    return;
                }
                Err(err) => {
                    sink.send_err(LakeDiffError::External(format!(
                        "local footer inspection failed: {err}"
                    )))
                    .await;
                    return;
                }
            };

            let effective_readers = compute_local_reader_cap(&opts.budget, max_est_reader_bytes);
            let total_rgs: usize = file_rgs.iter().map(|(_, _, rgs)| rgs.len()).sum();
            let use_rg_morsels = active.len() < effective_readers
                && total_rgs > active.len()
                && max_est_reader_bytes <= (opts.budget.scan_limit() as u64) / 2
                && max_est_row_bytes < 4096;

            let semaphore = Arc::new(Semaphore::new(effective_readers));
            let mut handles = Vec::new();

            if use_rg_morsels {
                for (file_idx, path, rg_offsets) in file_rgs {
                    for (rg_idx, rg_start_offset) in rg_offsets {
                        let Ok(permit) = semaphore.clone().acquire_owned().await else {
                            break;
                        };
                        if sink.is_closed() {
                            break;
                        }
                        let sink_clone = sink.clone();
                        let opts_clone = opts.clone();
                        let path_clone = path.clone();
                        let root_clone = root_dir.clone();
                        let identities_clone = Arc::clone(&cached_identities);
                        let handle = tokio::task::spawn_blocking(move || {
                            let _permit = permit;
                            if let Err(err) = scan_single_local_file(
                                file_idx,
                                &path_clone,
                                Some((rg_idx, rg_start_offset)),
                                root_clone.as_deref(),
                                is_single_file,
                                &opts_clone,
                                effective_readers,
                                &sink_clone,
                                &identities_clone,
                            ) {
                                sink_clone.send_err_blocking(err);
                            }
                        });
                        handles.push(handle);
                    }
                }
            } else {
                for (file_idx, path) in active {
                    let Ok(permit) = semaphore.clone().acquire_owned().await else {
                        break;
                    };
                    if sink.is_closed() {
                        break;
                    }
                    let sink_clone = sink.clone();
                    let opts_clone = opts.clone();
                    let root_clone = root_dir.clone();
                    let identities_clone = Arc::clone(&cached_identities);
                    let handle = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        if let Err(err) = scan_single_local_file(
                            file_idx,
                            &path,
                            None,
                            root_clone.as_deref(),
                            is_single_file,
                            &opts_clone,
                            effective_readers,
                            &sink_clone,
                            &identities_clone,
                        ) {
                            sink_clone.send_err_blocking(err);
                        }
                    });
                    handles.push(handle);
                }
            }

            for handle in handles {
                if let Err(err) = handle.await {
                    sink.send_err(LakeDiffError::External(format!(
                        "local scan worker failed: {err}"
                    )))
                    .await;
                    break;
                }
            }
        });
    }

    fn spawn_hashed_scan_workers(
        &self,
        opts: ScanOptions,
        hash_plan: Arc<CompiledHashPlan>,
        tx: mpsc::Sender<Result<HashedBatchChunk>>,
    ) {
        let files = self.files.clone();
        let total_files = files.len();
        let is_single_file = total_files == 1;
        let root_dir = self.root_dir.clone();
        let cached_footers = self.cached_footers.get().cloned();
        let cached_identities = Arc::clone(&self.cached_file_identities);
        tokio::spawn(async move {
            let active = match collect_active_files(&files, &opts.skip_file_indices) {
                Ok(a) => a,
                Err(err) => {
                    let _ = tx.send(Err(err)).await;
                    return;
                }
            };
            if active.is_empty() {
                return;
            }

            let inspect_active = active.clone();
            let proj_cols = opts.projected_columns.clone();
            let inspect_root = root_dir.clone();
            let skip_indices = opts.skip_file_indices.clone();
            let skip_row_groups = opts.skip_row_groups.clone();
            let inspect_footers = cached_footers.clone();
            let inspect_files = files.clone();
            let inspect_identities = Arc::clone(&cached_identities);

            let inspect_res = tokio::task::spawn_blocking(move || {
                inspect_hashed_scan_plan(
                    &inspect_files,
                    &inspect_active,
                    inspect_root.as_deref(),
                    is_single_file,
                    proj_cols.as_deref(),
                    &skip_indices,
                    &skip_row_groups,
                    inspect_footers.as_deref(),
                    &inspect_identities,
                )
            })
            .await;

            let (fp, file_plans) = match inspect_res {
                Ok(Ok(res)) => res,
                Ok(Err(err)) => {
                    let _ = tx.send(Err(err)).await;
                    return;
                }
                Err(err) => {
                    let _ = tx
                        .send(Err(LakeDiffError::External(format!(
                            "local hashed-scan inspection failed: {err}"
                        ))))
                        .await;
                    return;
                }
            };

            let use_path_b = should_use_one_col_path(fp, &opts);
            let mut effective_readers = compute_reader_cap(
                &opts.budget,
                fp.max_rg_proj_data_bytes,
                fp.max_col_proj_bytes,
                if use_path_b {
                    usize::MAX
                } else {
                    fp.est_row_bytes
                },
                opts.scan_budget_bytes,
                opts.max_concurrent_readers,
                opts.reader_concurrency_divisor,
            );
            if fp.est_row_bytes >= 4096 {
                effective_readers = 1;
            }

            // At <= 128 MiB, at most 2 concurrent readers. Four readers churning Arrow/Parquet
            // buffers across cores fragment the system allocator under CPU load (vmmap: 52 MiB live
            // vs 113 MiB dirty), pushing peak RSS past the limit; 2 readers cut 10M x 15 peak RSS by
            // ~28 MiB at ~+25% wall time. Budgets above 128 MiB keep full reader parallelism.
            let total_active_rgs: usize = file_plans.iter().map(|p| p.active_rgs.len()).sum();
            if opts.budget.total_bytes() <= 128 * 1024 * 1024 {
                effective_readers = effective_readers.min(2);
            }
            let eff_scan_limit =
                opts.scan_budget_bytes
                    .unwrap_or_else(|| opts.budget.scan_limit()) as u64;
            let working_set_bytes = path_a_streaming_working_set(
                fp.max_rg_proj_data_bytes,
                fp.max_col_proj_bytes,
                fp.est_row_bytes,
            );
            let use_rg_morsels = !use_path_b
                && active.len() < effective_readers
                && total_active_rgs >= effective_readers
                && working_set_bytes <= eff_scan_limit / 2
                && fp.est_row_bytes < 4096;

            let semaphore = Arc::new(Semaphore::new(effective_readers));
            let mut handles = Vec::new();

            if use_rg_morsels {
                for plan in file_plans {
                    for (rg_idx, rg_start_offset, rg_rows) in plan.active_rgs {
                        if rg_rows == 0 {
                            continue;
                        }
                        let Ok(permit) = semaphore.clone().acquire_owned().await else {
                            break;
                        };
                        if tx.is_closed() {
                            break;
                        }
                        let tx_clone = tx.clone();
                        let opts_clone = opts.clone();
                        let hash_clone = Arc::clone(&hash_plan);
                        let path_clone = plan.path.clone();
                        let root_clone = root_dir.clone();
                        let identities_clone = Arc::clone(&cached_identities);
                        let handle = tokio::task::spawn_blocking(move || {
                            let _permit = permit;
                            if let Err(err) = hash_local_file_path_a(
                                plan.file_idx,
                                &path_clone,
                                Some((rg_idx, rg_start_offset)),
                                root_clone.as_deref(),
                                is_single_file,
                                &opts_clone,
                                &hash_clone,
                                effective_readers,
                                &tx_clone,
                                &identities_clone,
                            ) {
                                let _ = tx_clone.blocking_send(Err(err));
                            }
                        });
                        handles.push(handle);
                    }
                }
            } else {
                for plan in file_plans {
                    let Ok(permit) = semaphore.clone().acquire_owned().await else {
                        break;
                    };
                    if tx.is_closed() {
                        break;
                    }
                    let tx_clone = tx.clone();
                    let opts_clone = opts.clone();
                    let hash_clone = Arc::clone(&hash_plan);
                    let root_clone = root_dir.clone();
                    let identities_clone = Arc::clone(&cached_identities);
                    let handle = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let res = if use_path_b {
                            hash_local_file_path_b(
                                plan.file_idx,
                                &plan.path,
                                root_clone.as_deref(),
                                is_single_file,
                                &opts_clone,
                                &hash_clone,
                                effective_readers,
                                &tx_clone,
                                &identities_clone,
                            )
                        } else {
                            hash_local_file_path_a(
                                plan.file_idx,
                                &plan.path,
                                None,
                                root_clone.as_deref(),
                                is_single_file,
                                &opts_clone,
                                &hash_clone,
                                effective_readers,
                                &tx_clone,
                                &identities_clone,
                            )
                        };
                        if let Err(err) = res {
                            let _ = tx_clone.blocking_send(Err(err));
                        }
                    });
                    handles.push(handle);
                }
            }

            for handle in handles {
                if let Err(err) = handle.await {
                    let _ = tx
                        .send(Err(LakeDiffError::External(format!(
                            "local hashed scan worker failed: {err}"
                        ))))
                        .await;
                    break;
                }
            }
        });
    }
}

struct HashedFilePlan {
    file_idx: u32,
    path: PathBuf,
    active_rgs: Vec<(usize, u32, usize)>,
}

fn collect_active_files(
    files: &[PathBuf],
    skip_file_indices: &HashSet<u32>,
) -> Result<Vec<(u32, PathBuf)>> {
    let mut active = Vec::with_capacity(files.len());
    for (idx, path) in files.iter().enumerate() {
        let file_idx = u32::try_from(idx).map_err(|_| {
            LakeDiffError::InvalidContract("file count exceeds u32::MAX".to_owned())
        })?;
        if file_idx >= INLINED_FILE_IDX_BIT {
            return Err(LakeDiffError::InvalidContract(
                "file count exceeds INLINED_FILE_IDX_BIT limit".to_owned(),
            ));
        }
        if !skip_file_indices.contains(&file_idx) {
            active.push((file_idx, path.clone()));
        }
    }
    Ok(active)
}

fn accumulate_meta_footprint(
    meta: &ParquetMetaData,
    projected_columns: Option<&[String]>,
    skip_rgs: Option<&HashSet<usize>>,
    max_rg_proj_data_bytes: &mut u64,
    max_col_proj_bytes: &mut u64,
    max_est_row_bytes: &mut usize,
) {
    let leaf_cols = meta.file_metadata().schema_descr().columns();
    let mut total_rows = 0_u64;
    let mut total_proj_uncompressed = 0_u64;
    let mut total_uncompressed = 0_u64;

    for (rg_idx, rg) in meta.row_groups().iter().enumerate() {
        if skip_rgs.is_some_and(|s| s.contains(&rg_idx)) {
            continue;
        }
        let rg_rows = row_group_rows_hint(rg);
        total_rows = total_rows.saturating_add(rg_rows);
        total_uncompressed =
            total_uncompressed.saturating_add(u64::try_from(rg.total_byte_size()).unwrap_or(0));

        let mut rg_proj_uncompressed = 0_u64;
        let mut rg_proj_compressed = 0_u64;
        let mut root_col_bytes: Vec<(&str, u64)> = Vec::new();

        for (col_idx, col_chunk) in rg.columns().iter().enumerate() {
            let root_name = leaf_cols
                .get(col_idx)
                .and_then(|c| c.path().parts().first())
                .map(String::as_str);
            let include = match projected_columns {
                None => true,
                Some(cols) => root_name.is_some_and(|r| cols.iter().any(|p| p == r)),
            };
            if include {
                let u = u64::try_from(col_chunk.uncompressed_size()).unwrap_or(0);
                let c = u64::try_from(col_chunk.compressed_size()).unwrap_or(0);
                rg_proj_uncompressed = rg_proj_uncompressed.saturating_add(u);
                rg_proj_compressed = rg_proj_compressed.saturating_add(c);
                if let Some(rn) = root_name {
                    if let Some((_, acc)) = root_col_bytes.iter_mut().find(|(k, _)| *k == rn) {
                        *acc = acc.saturating_add(u);
                    } else {
                        root_col_bytes.push((rn, u));
                    }
                }
            }
        }

        total_proj_uncompressed = total_proj_uncompressed.saturating_add(rg_proj_uncompressed);
        *max_rg_proj_data_bytes =
            (*max_rg_proj_data_bytes).max(rg_proj_uncompressed.saturating_add(rg_proj_compressed));
        for (_, col_bytes) in root_col_bytes {
            *max_col_proj_bytes = (*max_col_proj_bytes).max(col_bytes);
        }
    }

    let row_bytes_total = if projected_columns.is_some() || total_proj_uncompressed > 0 {
        total_proj_uncompressed
    } else {
        total_uncompressed
    };
    let file_est_row_bytes = usize::try_from(row_bytes_total / total_rows.max(1))
        .unwrap_or(64)
        .max(16);
    *max_est_row_bytes = (*max_est_row_bytes).max(file_est_row_bytes);
}

fn load_or_cached_parquet_meta(
    cached_identities: &[OnceLock<LocalFileIdentity>],
    file_idx: usize,
    path: &Path,
    cached_meta: Option<&Arc<ParquetMetaData>>,
) -> Result<Arc<ParquetMetaData>> {
    if let Some(meta) = cached_meta {
        return Ok(Arc::clone(meta));
    }
    let file = open_verified_local_parquet_file(cached_identities, file_idx, path)?;
    let arrow_meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;
    Ok(Arc::clone(arrow_meta.metadata()))
}

fn compute_local_scan_footprint(
    files: &[PathBuf],
    cached_footers: Option<&[Arc<ParquetMetaData>]>,
    cached_identities: &[OnceLock<LocalFileIdentity>],
    projected_columns: Option<&[String]>,
) -> Result<TableScanFootprint> {
    let mut max_rg_proj_data_bytes = 0_u64;
    let mut max_col_proj_bytes = 0_u64;
    let mut est_row_bytes = 0_usize;

    for (idx, path) in files.iter().enumerate() {
        let cached = cached_footers.and_then(|f| f.get(idx));
        let meta = load_or_cached_parquet_meta(cached_identities, idx, path, cached)?;
        accumulate_meta_footprint(
            &meta,
            projected_columns,
            None,
            &mut max_rg_proj_data_bytes,
            &mut max_col_proj_bytes,
            &mut est_row_bytes,
        );
    }

    Ok(TableScanFootprint {
        est_row_bytes,
        max_rg_proj_data_bytes,
        max_col_proj_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
fn inspect_hashed_scan_plan(
    files: &[PathBuf],
    active: &[(u32, PathBuf)],
    root_dir: Option<&Path>,
    is_single_file: bool,
    proj_cols: Option<&[String]>,
    skip_indices: &HashSet<u32>,
    skip_row_groups: &BTreeMap<u32, HashSet<usize>>,
    cached_footers: Option<&[Arc<ParquetMetaData>]>,
    cached_identities: &[OnceLock<LocalFileIdentity>],
) -> Result<(TableScanFootprint, Vec<HashedFilePlan>)> {
    let mut seen_projected: HashSet<String> = HashSet::new();

    if let Some(cols) = proj_cols
        && !is_single_file
        && !skip_indices.is_empty()
        && let Some(footers) = cached_footers
    {
        for (idx, meta) in footers.iter().enumerate() {
            if let Ok(file_idx) = u32::try_from(idx)
                && skip_indices.contains(&file_idx)
            {
                for f in meta
                    .file_metadata()
                    .schema_descr()
                    .root_schema()
                    .get_fields()
                {
                    if cols.iter().any(|c| c == f.name()) {
                        seen_projected.insert(f.name().to_owned());
                    }
                }
                if let Some(root) = root_dir {
                    for (k, _) in extract_hive_partitions(root, &files[idx]) {
                        if cols.iter().any(|c| c == &k) {
                            seen_projected.insert(k);
                        }
                    }
                }
            }
        }
    }

    let mut max_rg_proj_data_bytes = 0_u64;
    let mut max_col_proj_bytes = 0_u64;
    let mut est_row_bytes = 0_usize;
    let mut file_plans = Vec::with_capacity(active.len());

    for (file_idx, path) in active {
        let cached = cached_footers.and_then(|f| f.get(*file_idx as usize));
        let meta =
            load_or_cached_parquet_meta(cached_identities, *file_idx as usize, path, cached)?;

        if let Some(cols) = proj_cols {
            let root_fields = meta
                .file_metadata()
                .schema_descr()
                .root_schema()
                .get_fields();
            let hive_parts = root_dir
                .map(|root| extract_hive_partitions(root, path))
                .unwrap_or_default();
            for col in cols {
                let in_file = root_fields.iter().any(|f| f.name() == col)
                    || hive_parts.iter().any(|(k, _)| k == col);
                if in_file {
                    seen_projected.insert(col.clone());
                } else if is_single_file {
                    return Err(LakeDiffError::SchemaIncompatible(format!(
                        "projected column `{col}` not found in {}",
                        path.display()
                    )));
                }
            }
        }

        let skip_rgs = skip_row_groups.get(file_idx);
        accumulate_meta_footprint(
            &meta,
            proj_cols,
            skip_rgs,
            &mut max_rg_proj_data_bytes,
            &mut max_col_proj_bytes,
            &mut est_row_bytes,
        );

        let mut active_rgs = Vec::with_capacity(meta.num_row_groups());
        let mut row_acc = 0_u64;
        for (rg_idx, rg) in meta.row_groups().iter().enumerate() {
            let rg_rows_u64 = row_group_rows(rg, path.display())?;
            let start_u32 = u32::try_from(row_acc).map_err(|_| {
                LakeDiffError::InvalidContract("file row offset exceeds u32::MAX".to_owned())
            })?;
            row_acc = row_acc.saturating_add(rg_rows_u64);
            if skip_rgs.is_some_and(|s| s.contains(&rg_idx)) {
                continue;
            }
            let rg_rows = usize::try_from(rg_rows_u64).map_err(|_| {
                LakeDiffError::InvalidContract("row group row count exceeds usize::MAX".to_owned())
            })?;
            active_rgs.push((rg_idx, start_u32, rg_rows));
        }
        file_plans.push(HashedFilePlan {
            file_idx: *file_idx,
            path: path.clone(),
            active_rgs,
        });
    }

    if let Some(cols) = proj_cols
        && !is_single_file
        && (skip_indices.is_empty() || cached_footers.is_some())
    {
        for col in cols {
            if !seen_projected.contains(col) {
                return Err(LakeDiffError::SchemaIncompatible(format!(
                    "projected column `{col}` not found in any parquet file"
                )));
            }
        }
    }

    Ok((
        TableScanFootprint {
            est_row_bytes,
            max_rg_proj_data_bytes,
            max_col_proj_bytes,
        },
        file_plans,
    ))
}

struct LocalRgOffsetCursor {
    explicit_offsets: Option<Vec<u32>>,
    explicit_cursor: usize,
    cur_offset: u32,
}

impl LocalRgOffsetCursor {
    fn new(rg_start_offset: u32, explicit_offsets: Option<Vec<u32>>) -> Self {
        Self {
            explicit_offsets,
            explicit_cursor: 0,
            cur_offset: rg_start_offset,
        }
    }

    fn next_origin(&mut self, num_rows: usize) -> Result<RowOffsetOrigin> {
        if let Some(offsets) = &self.explicit_offsets {
            let end = self.explicit_cursor.checked_add(num_rows).ok_or_else(|| {
                LakeDiffError::InvalidContract("explicit row offset cursor overflow".to_owned())
            })?;
            let slice = offsets.get(self.explicit_cursor..end).ok_or_else(|| {
                LakeDiffError::InvalidContract(
                    "explicit row offsets shorter than decoded batch rows".to_owned(),
                )
            })?;
            self.explicit_cursor = end;
            Ok(RowOffsetOrigin::Explicit(slice.to_vec()))
        } else {
            let batch_rows = u32::try_from(num_rows).map_err(|_| {
                LakeDiffError::InvalidContract("batch row count exceeds u32::MAX".to_owned())
            })?;
            let next_offset = self.cur_offset.checked_add(batch_rows).ok_or_else(|| {
                LakeDiffError::InvalidContract("file row offset exceeds u32::MAX".to_owned())
            })?;
            let origin = RowOffsetOrigin::Contiguous(self.cur_offset);
            self.cur_offset = next_offset;
            Ok(origin)
        }
    }
}

struct LocalRgSource<'a> {
    file: &'a File,
    path: &'a Path,
    arrow_meta: &'a ArrowReaderMetadata,
    projection: &'a ProjectionMask,
}

struct LocalRgSpan<'a> {
    rg_idx: usize,
    rg_start_offset: u32,
    batch_size: usize,
    skip_row_ranges: Option<&'a [Range<u64>]>,
}

fn open_local_rg_reader(
    src: &LocalRgSource<'_>,
    span: &LocalRgSpan<'_>,
) -> Result<Option<(ParquetRecordBatchReader, LocalRgOffsetCursor)>> {
    let rg_rows = usize::try_from(row_group_rows(
        src.arrow_meta.metadata().row_group(span.rg_idx),
        src.path.display(),
    )?)
    .map_err(|_| LakeDiffError::InvalidContract("row group row count exceeds usize".to_owned()))?;
    let (selection, explicit_offsets) = match span.skip_row_ranges {
        Some(skipped) if !skipped.is_empty() => {
            build_kept_row_selection_and_offsets(rg_rows, span.rg_start_offset, skipped)?
        }
        _ => (None, Vec::new()),
    };
    let explicit_offsets = if selection.is_some() {
        if explicit_offsets.is_empty() {
            return Ok(None);
        }
        Some(explicit_offsets)
    } else {
        None
    };

    let mut builder = ParquetRecordBatchReaderBuilder::new_with_metadata(
        BufferedChunkFile::try_clone_file(src.file)?,
        src.arrow_meta.clone(),
    )
    .with_projection(src.projection.clone())
    .with_row_groups(vec![span.rg_idx])
    .with_batch_size(span.batch_size.max(1));
    if let Some(sel) = selection {
        builder = builder.with_row_selection(sel);
    }
    let reader = builder
        .build()
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", src.path.display())))?;
    Ok(Some((
        reader,
        LocalRgOffsetCursor::new(span.rg_start_offset, explicit_offsets),
    )))
}

#[allow(clippy::too_many_arguments)]
fn hash_local_rg_multi_col(
    file_idx: u32,
    file: &File,
    path: &Path,
    arrow_meta: &ArrowReaderMetadata,
    projection: &ProjectionMask,
    hive_to_inject: &[(String, Option<String>)],
    rg_idx: usize,
    rg_start_offset: u32,
    batch_size: usize,
    skip_row_ranges: Option<&[Range<u64>]>,
    hash_plan: &CompiledHashPlan,
    acc: &mut ColumnMajorAccumulator,
    observer: &mut Option<Box<dyn WorkerBatchObserver>>,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<bool> {
    if tx.is_closed() {
        return Ok(true);
    }
    let Some((reader, mut cursor)) = open_local_rg_reader(
        &LocalRgSource {
            file,
            path,
            arrow_meta,
            projection,
        },
        &LocalRgSpan {
            rg_idx,
            rg_start_offset,
            batch_size,
            skip_row_ranges,
        },
    )?
    else {
        return Ok(false);
    };

    for batch_res in reader {
        if tx.is_closed() {
            return Ok(true);
        }
        let batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        if batch.num_rows() == 0 {
            continue;
        }
        let batch = inject_hive_columns(batch, hive_to_inject)?;
        if let Some(obs) = observer.as_deref_mut() {
            obs.observe_batch(&batch);
        }
        let origin = cursor.next_origin(batch.num_rows())?;
        let mut records = Vec::with_capacity(batch.num_rows());
        acc.hash_batch_into_records(hash_plan, &batch, file_idx, &origin, &mut records)?;
        let canon = acc.take_canonicalized_float_count();
        if tx
            .blocking_send(Ok(HashedBatchChunk {
                records,
                canonicalized_float_count: canon,
            }))
            .is_err()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn hash_local_file_path_a(
    file_idx: u32,
    path: &Path,
    rg_morsel: Option<(usize, u32)>,
    root_dir: Option<&Path>,
    is_single_file: bool,
    opts: &ScanOptions,
    hash_plan: &CompiledHashPlan,
    effective_readers: usize,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
    cached_identities: &[OnceLock<LocalFileIdentity>],
) -> Result<()> {
    if tx.is_closed() {
        return Ok(());
    }
    let file = open_verified_local_parquet_file(cached_identities, file_idx as usize, path)?;

    let hive_parts = root_dir
        .map(|root| extract_hive_partitions(root, path))
        .unwrap_or_default();

    let prelim_meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;
    let (phys_projected, hive_to_inject) = split_physical_and_hive_columns(
        opts.projected_columns.as_deref(),
        &hive_parts,
        prelim_meta.metadata().file_metadata().schema_descr(),
    );

    let arrow_meta = apply_local_reader_schema_hint(
        &file,
        path,
        prelim_meta,
        &opts.page_index_columns,
        phys_projected.as_deref(),
    )?;

    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let projection =
        build_projection_mask_with_strict(schema_descr, phys_projected.as_deref(), is_single_file)?;
    let (_, est_row_bytes) =
        estimate_parquet_scan_footprint(arrow_meta.metadata(), phys_projected.as_deref());
    let batch_size =
        opts.budget
            .scan_batch_size(est_row_bytes, effective_readers, opts.scan_budget_bytes);

    let mut acc = ColumnMajorAccumulator::default();
    let mut observer = opts.batch_observer.as_ref().map(|f| f.new_worker());

    let file_skip_ranges = opts.skip_row_ranges.get(&file_idx);
    if let Some((rg_idx, rg_start_offset)) = rg_morsel {
        let rg_skip = file_skip_ranges
            .and_then(|m| m.get(&rg_idx))
            .map(Vec::as_slice);
        let _ = hash_local_rg_multi_col(
            file_idx,
            &file,
            path,
            &arrow_meta,
            &projection,
            &hive_to_inject,
            rg_idx,
            rg_start_offset,
            batch_size,
            rg_skip,
            hash_plan,
            &mut acc,
            &mut observer,
            tx,
        )?;
    } else if opts
        .skip_row_groups
        .get(&file_idx)
        .is_some_and(|s| !s.is_empty())
        || file_skip_ranges.is_some_and(|m| !m.is_empty())
    {
        let skip_rgs = opts.skip_row_groups.get(&file_idx);
        let mut row_acc = 0_u64;
        for (rg_idx, rg) in arrow_meta.metadata().row_groups().iter().enumerate() {
            let rg_rows = row_group_rows(rg, path.display())?;
            let start_u32 = u32::try_from(row_acc).map_err(|_| {
                LakeDiffError::InvalidContract("file row offset exceeds u32::MAX".to_owned())
            })?;
            row_acc = row_acc.saturating_add(rg_rows);
            if skip_rgs.is_some_and(|s| s.contains(&rg_idx)) || rg_rows == 0 {
                continue;
            }
            let rg_skip = file_skip_ranges
                .and_then(|m| m.get(&rg_idx))
                .map(Vec::as_slice);
            if hash_local_rg_multi_col(
                file_idx,
                &file,
                path,
                &arrow_meta,
                &projection,
                &hive_to_inject,
                rg_idx,
                start_u32,
                batch_size,
                rg_skip,
                hash_plan,
                &mut acc,
                &mut observer,
                tx,
            )? {
                break;
            }
        }
    } else {
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
            BufferedChunkFile::from_file(file)?,
            arrow_meta,
        )
        .with_projection(projection)
        .with_batch_size(batch_size)
        .build()
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;

        let mut cur_offset = 0_u32;
        for batch_res in reader {
            if tx.is_closed() {
                break;
            }
            let batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            if batch.num_rows() == 0 {
                continue;
            }
            let batch = inject_hive_columns(batch, &hive_to_inject)?;
            if let Some(obs) = observer.as_deref_mut() {
                obs.observe_batch(&batch);
            }
            let batch_rows = u32::try_from(batch.num_rows()).map_err(|_| {
                LakeDiffError::InvalidContract("batch row count exceeds u32::MAX".to_owned())
            })?;
            let next_offset = cur_offset.checked_add(batch_rows).ok_or_else(|| {
                LakeDiffError::InvalidContract("file row offset exceeds u32::MAX".to_owned())
            })?;
            let mut records = Vec::with_capacity(batch.num_rows());
            acc.hash_batch_into_records(
                hash_plan,
                &batch,
                file_idx,
                &RowOffsetOrigin::Contiguous(cur_offset),
                &mut records,
            )?;
            let canon = acc.take_canonicalized_float_count();
            if tx
                .blocking_send(Ok(HashedBatchChunk {
                    records,
                    canonicalized_float_count: canon,
                }))
                .is_err()
            {
                break;
            }
            cur_offset = next_offset;
        }
    }

    if let Some(obs) = observer {
        obs.finish();
    }
    Ok(())
}

fn collect_plan_physical_columns(
    hash_plan: &CompiledHashPlan,
    schema_descr: &SchemaDescriptor,
) -> Vec<String> {
    let root_fields = schema_descr.root_schema().get_fields();
    let mut cols = Vec::new();
    for col in hash_plan
        .key_columns
        .iter()
        .chain(hash_plan.value_columns.iter())
    {
        if let CompiledColumnSource::Column { source_name, .. } = &col.source
            && root_fields.iter().any(|f| f.name() == source_name)
            && !cols.contains(source_name)
        {
            cols.push(source_name.clone());
        }
    }
    cols
}

fn est_col_row_bytes_in_rg(
    meta: &ParquetMetaData,
    rg_idx: usize,
    root_name: &str,
    rg_rows: usize,
) -> usize {
    let leaf_cols = meta.file_metadata().schema_descr().columns();
    let rg = meta.row_group(rg_idx);
    let mut col_uncompressed = 0_u64;
    for (col_idx, col_chunk) in rg.columns().iter().enumerate() {
        let is_col = leaf_cols
            .get(col_idx)
            .and_then(|c| c.path().parts().first())
            .is_some_and(|r| r == root_name);
        if is_col {
            col_uncompressed = col_uncompressed
                .saturating_add(u64::try_from(col_chunk.uncompressed_size()).unwrap_or(0));
        }
    }
    usize::try_from(col_uncompressed / (rg_rows.max(1) as u64))
        .unwrap_or(64)
        .max(16)
}

#[allow(clippy::too_many_arguments)]
fn fold_path_b_columns(
    cols: &[CompiledHashColumn],
    target: &mut [u128],
    file: &File,
    path: &Path,
    arrow_meta: &ArrowReaderMetadata,
    hive_parts: &[(String, Option<String>)],
    rg_idx: usize,
    rg_rows: usize,
    win_start: usize,
    opts: &ScanOptions,
    effective_readers: usize,
    acc: &mut ColumnMajorAccumulator,
    default_canon_count: &mut u64,
    observer: &mut Option<Box<dyn WorkerBatchObserver>>,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<bool> {
    let cur_w = target.len();
    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let root_fields = schema_descr.root_schema().get_fields();
    let use_selection = win_start > 0 || cur_w < rg_rows;

    for col in cols {
        if tx.is_closed() {
            return Ok(true);
        }
        match &col.source {
            CompiledColumnSource::Default(scalar) => {
                ColumnMajorAccumulator::fold_default_into(
                    target,
                    scalar,
                    col.col_ordinal_seed,
                    default_canon_count,
                );
            }
            CompiledColumnSource::Column {
                source_name,
                missing_fallback,
            } => {
                if let Some(root_idx) = root_fields.iter().position(|f| f.name() == source_name) {
                    let est_col_bytes = est_col_row_bytes_in_rg(
                        arrow_meta.metadata(),
                        rg_idx,
                        source_name,
                        rg_rows,
                    );
                    let batch_size = opts
                        .budget
                        .scan_batch_size(est_col_bytes, effective_readers, opts.scan_budget_bytes)
                        .min(cur_w)
                        .max(1);
                    let mask = ProjectionMask::roots(schema_descr, [root_idx]);
                    let mut builder = ParquetRecordBatchReaderBuilder::new_with_metadata(
                        BufferedChunkFile::try_clone_file(file)?,
                        arrow_meta.clone(),
                    )
                    .with_projection(mask)
                    .with_row_groups(vec![rg_idx])
                    .with_batch_size(batch_size);
                    if use_selection {
                        let sel = RowSelection::from_consecutive_ranges(
                            std::iter::once(win_start..win_start + cur_w),
                            rg_rows,
                        );
                        builder = builder.with_row_selection(sel);
                    }
                    let reader = builder
                        .build()
                        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;

                    let mut cursor = 0_usize;
                    for batch_res in reader {
                        if tx.is_closed() {
                            return Ok(true);
                        }
                        let batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                        let n = batch.num_rows();
                        if n == 0 {
                            continue;
                        }
                        let end = cursor.checked_add(n).ok_or_else(|| {
                            LakeDiffError::Parquet("Path B column row count overflow".to_owned())
                        })?;
                        let Some(dst) = target.get_mut(cursor..end) else {
                            return Err(LakeDiffError::Parquet(format!(
                                "Path B column `{source_name}` yielded {end} rows, exceeding window {cur_w}"
                            )));
                        };
                        acc.fold_array_into(dst, batch.column(0).as_ref(), col.col_ordinal_seed)?;
                        if let Some(obs) = observer.as_deref_mut() {
                            obs.observe_column(source_name, batch.column(0).as_ref());
                        }
                        cursor = end;
                    }
                    if cursor != cur_w {
                        return Err(LakeDiffError::Parquet(format!(
                            "Path B column `{source_name}` yielded {cursor} rows, expected {cur_w}"
                        )));
                    }
                } else if let Some((_, hive_val)) =
                    hive_parts.iter().find(|(k, _)| k == source_name)
                {
                    let scalar = match hive_val {
                        Some(s) => DefaultScalar::String(s.clone()),
                        None => DefaultScalar::Null,
                    };
                    ColumnMajorAccumulator::fold_default_into(
                        target,
                        &scalar,
                        col.col_ordinal_seed,
                        default_canon_count,
                    );
                } else if let Some(scalar) = missing_fallback {
                    ColumnMajorAccumulator::fold_default_into(
                        target,
                        scalar,
                        col.col_ordinal_seed,
                        default_canon_count,
                    );
                } else {
                    return Err(LakeDiffError::SchemaIncompatible(format!(
                        "expected column `{source_name}` (canonical `{}`) missing from {}",
                        col.canonical_name,
                        path.display()
                    )));
                }
            }
        }
    }

    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn emit_path_b_window_chunks(
    file_idx: u32,
    rg_start_offset: u32,
    win_start: usize,
    pk_hashes: &[u128],
    val_acc: &[u128],
    window_canon_delta: &mut u64,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<bool> {
    let cur_w = pk_hashes.len();
    for chunk_start in (0..cur_w).step_by(PATH_B_EMIT_CHUNK_ROWS) {
        if tx.is_closed() {
            return Ok(true);
        }
        let chunk_end = (chunk_start + PATH_B_EMIT_CHUNK_ROWS).min(cur_w);
        let mut records = Vec::with_capacity(chunk_end - chunk_start);
        for i in chunk_start..chunk_end {
            let local_u32 = u32::try_from(win_start + i).map_err(|_| {
                LakeDiffError::InvalidContract("file row offset exceeds u32::MAX".to_owned())
            })?;
            let row_offset = rg_start_offset.checked_add(local_u32).ok_or_else(|| {
                LakeDiffError::InvalidContract("file row offset exceeds u32::MAX".to_owned())
            })?;
            records.push(InFlightRecord {
                pk_hash: pk_hashes[i],
                val_hash: fold_u128_to_u64(val_acc[i]),
                loc: RowLoc {
                    file_idx,
                    row_offset,
                },
            });
        }
        let canon = std::mem::take(window_canon_delta);
        if tx
            .blocking_send(Ok(HashedBatchChunk {
                records,
                canonicalized_float_count: canon,
            }))
            .is_err()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn hash_local_file_path_b(
    file_idx: u32,
    path: &Path,
    root_dir: Option<&Path>,
    is_single_file: bool,
    opts: &ScanOptions,
    hash_plan: &CompiledHashPlan,
    effective_readers: usize,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
    cached_identities: &[OnceLock<LocalFileIdentity>],
) -> Result<()> {
    if tx.is_closed() {
        return Ok(());
    }
    let file = open_verified_local_parquet_file(cached_identities, file_idx as usize, path)?;
    let hive_parts = root_dir
        .map(|root| extract_hive_partitions(root, path))
        .unwrap_or_default();

    let prelim_meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;
    let prelim_descr = prelim_meta.metadata().file_metadata().schema_descr();
    let phys_cols = collect_plan_physical_columns(hash_plan, prelim_descr);

    let mut max_rg_rows = 0_usize;
    for rg in prelim_meta.metadata().row_groups() {
        let rows = row_group_rows(rg, path.display())?;
        max_rg_rows = max_rg_rows.max(usize::try_from(rows).unwrap_or(usize::MAX));
    }
    let need_page_index =
        opts.max_window_rows.is_some() || max_rg_rows > opts.budget.path_b_floor_rows();
    let page_index_cols = if need_page_index {
        phys_cols.as_slice()
    } else {
        &[]
    };

    let arrow_meta = apply_local_reader_schema_hint(
        &file,
        path,
        prelim_meta,
        page_index_cols,
        Some(&phys_cols),
    )?;

    let (fallback_phys, hive_to_inject) = split_physical_and_hive_columns(
        opts.projected_columns.as_deref(),
        &hive_parts,
        arrow_meta.metadata().file_metadata().schema_descr(),
    );
    let fallback_projection = build_projection_mask_with_strict(
        arrow_meta.metadata().file_metadata().schema_descr(),
        fallback_phys.as_deref(),
        is_single_file,
    )?;

    let skip_rgs = opts.skip_row_groups.get(&file_idx);
    let mut acc = ColumnMajorAccumulator::default();
    let mut default_canon_count = 0_u64;
    let mut observer = opts.batch_observer.as_ref().map(|f| f.new_worker());

    let mut row_acc = 0_u64;
    let num_rgs = arrow_meta.metadata().num_row_groups();
    for rg_idx in 0..num_rgs {
        let rg_rows_u64 = row_group_rows(arrow_meta.metadata().row_group(rg_idx), path.display())?;
        let rg_start_u32 = u32::try_from(row_acc).map_err(|_| {
            LakeDiffError::InvalidContract("file row offset exceeds u32::MAX".to_owned())
        })?;
        row_acc = row_acc.saturating_add(rg_rows_u64);

        let rg_rows = usize::try_from(rg_rows_u64).map_err(|_| {
            LakeDiffError::InvalidContract("row group row count exceeds usize::MAX".to_owned())
        })?;
        if skip_rgs.is_some_and(|s| s.contains(&rg_idx)) || rg_rows == 0 {
            continue;
        }
        if tx.is_closed() {
            break;
        }

        match reserve_path_b_window(rg_rows, opts) {
            PathBWindowPlan::FallbackBoundedMultiCol { batch_size } => {
                if hash_local_rg_multi_col(
                    file_idx,
                    &file,
                    path,
                    &arrow_meta,
                    &fallback_projection,
                    &hive_to_inject,
                    rg_idx,
                    rg_start_u32,
                    batch_size,
                    None,
                    hash_plan,
                    &mut acc,
                    &mut observer,
                    tx,
                )? {
                    break;
                }
            }
            PathBWindowPlan::Windowed { window_rows, guard } => {
                let w = window_rows.max(1);
                let alloc_w = rg_rows.min(w);
                let mut pk_hashes = vec![ROW_INIT_SEED; alloc_w];
                let mut val_acc = vec![ROW_INIT_SEED; alloc_w];
                let mut cancelled = false;
                for win_start in (0..rg_rows).step_by(w) {
                    let cur_w = (rg_rows - win_start).min(w);
                    if win_start > 0 {
                        pk_hashes[..cur_w].fill(ROW_INIT_SEED);
                        val_acc[..cur_w].fill(ROW_INIT_SEED);
                    }

                    if let Some(obs) = observer.as_deref_mut() {
                        obs.observe_row_count(cur_w);
                    }

                    if fold_path_b_columns(
                        &hash_plan.key_columns,
                        &mut pk_hashes[..cur_w],
                        &file,
                        path,
                        &arrow_meta,
                        &hive_parts,
                        rg_idx,
                        rg_rows,
                        win_start,
                        opts,
                        effective_readers,
                        &mut acc,
                        &mut default_canon_count,
                        &mut observer,
                        tx,
                    )? {
                        cancelled = true;
                        break;
                    }

                    if fold_path_b_columns(
                        &hash_plan.value_columns,
                        &mut val_acc[..cur_w],
                        &file,
                        path,
                        &arrow_meta,
                        &hive_parts,
                        rg_idx,
                        rg_rows,
                        win_start,
                        opts,
                        effective_readers,
                        &mut acc,
                        &mut default_canon_count,
                        &mut observer,
                        tx,
                    )? {
                        cancelled = true;
                        break;
                    }

                    let mut window_canon_delta = acc
                        .take_canonicalized_float_count()
                        .saturating_add(std::mem::take(&mut default_canon_count));
                    if emit_path_b_window_chunks(
                        file_idx,
                        rg_start_u32,
                        win_start,
                        &pk_hashes[..cur_w],
                        &val_acc[..cur_w],
                        &mut window_canon_delta,
                        tx,
                    )? {
                        cancelled = true;
                        break;
                    }
                }
                drop(pk_hashes);
                drop(val_acc);
                drop(guard);
                if cancelled {
                    break;
                }
            }
        }
    }

    if let Some(obs) = observer {
        obs.finish();
    }
    Ok(())
}

fn collect_local_file_identities(
    files: &[PathBuf],
    root_dir: Option<&Path>,
    cached_identities: &[OnceLock<LocalFileIdentity>],
) -> Result<Vec<FileContentIdentity>> {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;

    let mut out = Vec::with_capacity(files.len());
    for (idx, path) in files.iter().enumerate() {
        let file_idx = u32::try_from(idx).map_err(|_| {
            LakeDiffError::InvalidContract("file count exceeds u32::MAX".to_owned())
        })?;
        let file = open_verified_local_file(cached_identities, idx, path)?;
        let meta = file.metadata()?;
        let file_size_bytes = Some(meta.len());
        #[cfg(unix)]
        let (local_dev_ino, mtime_ns) = (
            Some((meta.dev(), meta.ino())),
            Some(
                i128::from(meta.mtime())
                    .saturating_mul(1_000_000_000)
                    .saturating_add(i128::from(meta.mtime_nsec())),
            ),
        );
        #[cfg(not(unix))]
        let (local_dev_ino, mtime_ns) = (None, None);

        let hive_partitions = root_dir
            .map(|root| extract_hive_partitions(root, path))
            .unwrap_or_default();

        out.push(FileContentIdentity {
            file_idx,
            path: path.display().to_string(),
            file_size_bytes,
            store_kind: None,
            e_tag: None,
            is_strong_md5_etag: false,
            version: None,
            local_dev_ino,
            mtime_ns,
            hive_partitions,
        });
    }
    Ok(out)
}

fn compute_local_exact_key_bounds(
    files: &[PathBuf],
    root_dir: Option<&Path>,
    cached_footers: Option<&[Arc<ParquetMetaData>]>,
    cached_identities: &[OnceLock<LocalFileIdentity>],
    key_column: &str,
) -> Result<Vec<Vec<RowGroupKeyBounds>>> {
    let mut out = Vec::with_capacity(files.len());
    for (idx, path) in files.iter().enumerate() {
        let arrow_meta = if let Some(meta) = cached_footers.and_then(|f| f.get(idx)) {
            ArrowReaderMetadata::try_new(Arc::clone(meta), ArrowReaderOptions::new())
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?
        } else {
            let file = open_verified_local_parquet_file(cached_identities, idx, path)?;
            ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?
        };

        let pq_meta = arrow_meta.metadata();
        let schema_descr = pq_meta.file_metadata().schema_descr();
        let root_fields = schema_descr.root_schema().get_fields();
        let is_physical = root_fields.iter().any(|f| f.name() == key_column)
            || schema_descr
                .columns()
                .iter()
                .any(|c| c.path().parts().join(".") == key_column);

        if is_physical {
            out.push(extract_exact_key_bounds_from_metadata(
                pq_meta,
                arrow_meta.schema(),
                key_column,
                path.display(),
            )?);
            continue;
        }

        let hive_val = root_dir
            .map(|root| extract_hive_partitions(root, path))
            .and_then(|parts| {
                parts
                    .into_iter()
                    .find(|(k, _)| k == key_column)
                    .map(|(_, v)| v)
            });

        if let Some(val_opt) = hive_val {
            let mut bounds = Vec::with_capacity(pq_meta.num_row_groups());
            for (rg_idx, rg) in pq_meta.row_groups().iter().enumerate() {
                let rg_rows = row_group_rows(rg, path.display())?;
                let (null_count, distinct_count, is_sorted_asc, interval) = match &val_opt {
                    Some(s) => {
                        let b = s.as_bytes().to_vec();
                        (
                            Some(0),
                            Some(u64::from(rg_rows > 0)),
                            true,
                            Some(ExactKeyInterval::Bytes(b.clone(), b)),
                        )
                    }
                    None => (Some(rg_rows), Some(0), false, None),
                };
                bounds.push(RowGroupKeyBounds {
                    rg_idx,
                    num_rows: rg_rows,
                    null_count,
                    distinct_count,
                    is_sorted_asc,
                    status: StatsStatus::Exact,
                    interval,
                });
            }
            out.push(bounds);
        } else {
            out.push(extract_exact_key_bounds_from_metadata(
                pq_meta,
                arrow_meta.schema(),
                key_column,
                path.display(),
            )?);
        }
    }
    Ok(out)
}

fn compute_local_row_group_chunk_hashes(
    files: &[PathBuf],
    root_dir: Option<&Path>,
    cached_footers: Option<&[Arc<ParquetMetaData>]>,
    cached_identities: &[OnceLock<LocalFileIdentity>],
    file_idx: u32,
    rg_indices: &[usize],
    aligned_root_cols: &[String],
) -> Result<Vec<ChunkHashOutcome>> {
    let idx = usize::try_from(file_idx)
        .map_err(|_| LakeDiffError::InvalidContract("file_idx exceeds usize".to_owned()))?;
    let path = files.get(idx).ok_or_else(|| {
        LakeDiffError::InvalidContract(format!(
            "chunk hash file_idx {file_idx} out of bounds (total files: {})",
            files.len()
        ))
    })?;
    if rg_indices.is_empty() {
        return Ok(Vec::new());
    }

    let mut file = open_verified_local_parquet_file(cached_identities, idx, path)?;
    let file_size = file.metadata()?.len();
    let parquet_meta = if let Some(meta) = cached_footers.and_then(|f| f.get(idx)) {
        Arc::clone(meta)
    } else {
        let arrow_meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;
        Arc::clone(arrow_meta.metadata())
    };

    let schema_descr = parquet_meta.file_metadata().schema_descr();
    let leaf_cols = schema_descr.columns();
    let hive_parts = root_dir
        .map(|root| extract_hive_partitions(root, path))
        .unwrap_or_default();

    let mut leaf_indices = Vec::new();
    let mut missing_phys_col: Option<String> = None;
    for root_col in aligned_root_cols {
        let matched_start = leaf_indices.len();
        for (col_idx, leaf) in leaf_cols.iter().enumerate() {
            if leaf.path().parts().first().map(String::as_str) == Some(root_col.as_str()) {
                leaf_indices.push(col_idx);
            }
        }
        if leaf_indices.len() == matched_start && !hive_parts.iter().any(|(k, _)| k == root_col) {
            missing_phys_col = Some(root_col.clone());
            break;
        }
    }

    let mut out = Vec::with_capacity(rg_indices.len());
    let mut buf = vec![0_u8; CHUNK_HASH_READ_BUF_BYTES];

    for &rg_idx in rg_indices {
        if let Some(ref missing) = missing_phys_col {
            out.push(ChunkHashOutcome::NotPrunable {
                rg_idx,
                reason: format!("aligned column `{missing}` absent from {}", path.display()),
            });
            continue;
        }
        if rg_idx >= parquet_meta.num_row_groups() {
            out.push(ChunkHashOutcome::NotPrunable {
                rg_idx,
                reason: format!(
                    "row group {rg_idx} out of bounds (total: {})",
                    parquet_meta.num_row_groups()
                ),
            });
            continue;
        }

        let rg = parquet_meta.row_group(rg_idx);
        let num_rows = row_group_rows(rg, path.display())?;
        let mut ranges: Vec<Range<u64>> = Vec::with_capacity(leaf_indices.len());
        let mut leaves: Vec<LeafChunkDescriptor> = Vec::with_capacity(leaf_indices.len());
        let mut quirk_reason: Option<String> = None;

        for &col_idx in &leaf_indices {
            let col_chunk = rg.column(col_idx);
            let leaf = &leaf_cols[col_idx];
            match safe_column_chunk_byte_range(col_chunk, file_size) {
                Ok(byte_range) => {
                    let compressed_size = byte_range.end - byte_range.start;
                    ranges.push(byte_range.clone());
                    leaves.push(LeafChunkDescriptor {
                        physical_type: format!("{:?}", leaf.physical_type()),
                        logical_type: format!(
                            "{:?}/{:?}",
                            leaf.logical_type_ref(),
                            leaf.converted_type()
                        ),
                        compression: format!("{:?}", col_chunk.compression()),
                        encodings_bits: col_chunk.encodings_mask().as_i32() as u32,
                        byte_range,
                        compressed_size,
                    });
                }
                Err(reason) => {
                    quirk_reason = Some(reason.to_owned());
                    break;
                }
            }
        }

        if let Some(reason) = quirk_reason {
            out.push(ChunkHashOutcome::NotPrunable { rg_idx, reason });
            continue;
        }
        if let Err(reason) = verify_non_overlapping_ranges(&ranges) {
            out.push(ChunkHashOutcome::NotPrunable {
                rg_idx,
                reason: reason.to_owned(),
            });
            continue;
        }

        let mut hasher = Xxh3_128::new();
        hasher.write(&num_rows.to_le_bytes());
        hasher.write(&(leaves.len() as u64).to_le_bytes());
        for leaf in &leaves {
            hasher.write(&(leaf.physical_type.len() as u64).to_le_bytes());
            hasher.write(leaf.physical_type.as_bytes());
            hasher.write(&(leaf.logical_type.len() as u64).to_le_bytes());
            hasher.write(leaf.logical_type.as_bytes());
            hasher.write(&(leaf.compression.len() as u64).to_le_bytes());
            hasher.write(leaf.compression.as_bytes());
            hasher.write(&leaf.encodings_bits.to_le_bytes());
            hasher.write(&leaf.compressed_size.to_le_bytes());

            file.seek(SeekFrom::Start(leaf.byte_range.start))?;
            let mut remaining = leaf.compressed_size;
            while remaining > 0 {
                let to_read = usize::try_from(remaining)
                    .unwrap_or(buf.len())
                    .min(buf.len());
                file.read_exact(&mut buf[..to_read])?;
                hasher.write(&buf[..to_read]);
                remaining -= to_read as u64;
            }
        }

        out.push(ChunkHashOutcome::Hashed {
            rg_idx,
            descriptor: RowGroupChunkDescriptor {
                rg_idx,
                num_rows,
                leaves,
            },
            xxh3_128: hasher.finish_128(),
        });
    }

    Ok(out)
}

pub(crate) fn check_parquet_magic_bytes(magic: &[u8], path: &Path) -> Result<()> {
    if magic.len() >= 4 && magic[..4] == PARQUET_ENCRYPTED_MAGIC {
        return Err(LakeDiffError::EncryptedParquet {
            path: path.to_path_buf(),
        });
    }
    Ok(())
}

fn check_local_parquet_magic(path: &Path) -> Result<()> {
    let mut file = File::open(path)?;
    let mut magic = [0_u8; 4];
    let n = file.read(&mut magic)?;
    check_parquet_magic_bytes(&magic[..n], path)
}

fn read_local_snapshot_meta(
    uri: String,
    root_dir: Option<&Path>,
    files: &[PathBuf],
    cached_footers: &OnceLock<Vec<Arc<ParquetMetaData>>>,
    cached_identities: &[OnceLock<LocalFileIdentity>],
    include_col_stats: bool,
) -> Result<TableSnapshotMeta> {
    let mut file_metas = Vec::with_capacity(files.len());
    let mut schemas_with_rows: Vec<(SchemaRef, u64)> = Vec::with_capacity(files.len());
    let mut parquet_metas = Vec::with_capacity(files.len());
    let mut total_rows: u64 = 0;
    let mut total_uncompressed_bytes: u64 = 0;
    let mut max_rg_uncompressed_bytes: u64 = 0;
    let mut file_kv_metadata: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut max_estimated_page_bytes: u64 = 0;
    let mut max_estimated_page_column: Option<String> = None;
    let mut hive_col_names: Vec<String> = Vec::new();
    let mut hive_seen: HashSet<String> = HashSet::new();

    for (idx, path) in files.iter().enumerate() {
        let file = open_verified_local_parquet_file(cached_identities, idx, path)?;
        let file_size = file.metadata().ok().map(|m| m.len());
        let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
        let arrow_meta = ArrowReaderMetadata::load(&file, options)
            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;

        collect_file_kv_metadata(arrow_meta.metadata(), &mut file_kv_metadata);
        let annotated_schema = annotate_variant_logical_types(
            arrow_meta.schema(),
            arrow_meta.metadata().file_metadata().schema_descr(),
        );
        let file_meta = if include_col_stats {
            extract_file_meta(
                path.display().to_string(),
                file_size,
                arrow_meta.metadata(),
                &annotated_schema,
            )?
        } else {
            crate::traits::extract_file_meta_for_diff(
                path.display().to_string(),
                file_size,
                arrow_meta.metadata(),
                &annotated_schema,
            )?
        };
        if file_meta.max_estimated_page_bytes > max_estimated_page_bytes {
            max_estimated_page_bytes = file_meta.max_estimated_page_bytes;
            max_estimated_page_column.clone_from(&file_meta.max_estimated_page_column);
        }
        schemas_with_rows.push((annotated_schema, file_meta.num_rows));
        parquet_metas.push(Arc::new(strip_page_index(arrow_meta.metadata())));

        if let Some(root) = root_dir {
            for (k, _) in extract_hive_partitions(root, path) {
                if hive_seen.insert(k.clone()) {
                    hive_col_names.push(k);
                }
            }
        }
        for rg in &file_meta.row_groups {
            max_rg_uncompressed_bytes = max_rg_uncompressed_bytes.max(rg.total_byte_size);
            total_uncompressed_bytes = total_uncompressed_bytes.saturating_add(rg.total_byte_size);
        }
        total_rows = total_rows.saturating_add(file_meta.num_rows);
        file_metas.push(file_meta);
    }

    let _ = cached_footers.set(parquet_metas);

    let mut merged_schema = merge_directory_schemas_with_counts(&schemas_with_rows)?;
    if !hive_col_names.is_empty() {
        let mut fields: Vec<Field> = merged_schema
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        for col_name in hive_col_names {
            if merged_schema.field_with_name(&col_name).is_err() {
                fields.push(Field::new(col_name, DataType::Utf8, true));
            }
        }
        merged_schema = Arc::new(Schema::new(fields));
    }

    let est_row_bytes = total_uncompressed_bytes
        .checked_div(total_rows)
        .map_or(0, |avg| usize::try_from(avg).unwrap_or(64).max(16));

    let schema_fields = merged_schema
        .fields()
        .iter()
        .map(|f| (f.name().clone(), format!("{:?}", f.data_type())))
        .collect();

    Ok(TableSnapshotMeta {
        uri,
        schema_fields,
        arrow_schema: Some(merged_schema),
        total_rows,
        total_files: file_metas.len(),
        files: file_metas,
        max_rg_uncompressed_bytes,
        est_row_bytes,
        file_kv_metadata,
        max_estimated_page_bytes,
        max_estimated_page_column,
    })
}

type HivePartitions = Vec<(String, Option<String>)>;

fn split_physical_and_hive_columns(
    projected_columns: Option<&[String]>,
    hive_parts: &[(String, Option<String>)],
    schema_descr: &parquet::schema::types::SchemaDescriptor,
) -> (Option<Vec<String>>, HivePartitions) {
    let root_fields = schema_descr.root_schema().get_fields();
    let is_physical = |name: &str| root_fields.iter().any(|f| f.name() == name);

    match projected_columns {
        None => {
            let to_inject: Vec<(String, Option<String>)> = hive_parts
                .iter()
                .filter(|(k, _)| !is_physical(k))
                .cloned()
                .collect();
            (None, to_inject)
        }
        Some(cols) => {
            let mut phys = Vec::with_capacity(cols.len());
            let mut to_inject = Vec::new();
            for col in cols {
                if !is_physical(col)
                    && let Some((_, val)) = hive_parts.iter().find(|(k, _)| k == col)
                {
                    if !to_inject.iter().any(|(k, _): &(String, _)| k == col) {
                        to_inject.push((col.clone(), val.clone()));
                    }
                    continue;
                }
                phys.push(col.clone());
            }
            (Some(phys), to_inject)
        }
    }
}

fn inject_hive_columns(
    batch: RecordBatch,
    hive_cols: &[(String, Option<String>)],
) -> Result<RecordBatch> {
    if hive_cols.is_empty() {
        return Ok(batch);
    }
    let num_rows = batch.num_rows();
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    let mut columns: Vec<ArrayRef> = batch.columns().to_vec();

    for (name, val) in hive_cols {
        if batch.schema().field_with_name(name).is_ok() {
            continue;
        }
        let arr: StringArray = std::iter::repeat_n(val.as_deref(), num_rows).collect();
        fields.push(Field::new(name, DataType::Utf8, true));
        columns.push(Arc::new(arr));
    }

    let new_schema = Arc::new(Schema::new_with_metadata(
        fields,
        batch.schema().metadata().clone(),
    ));
    RecordBatch::try_new_with_options(
        new_schema,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(num_rows)),
    )
    .map_err(|e| LakeDiffError::Parquet(format!("failed to inject hive partition columns: {e}")))
}

fn apply_local_reader_schema_hint(
    file: &File,
    path: &Path,
    prelim_meta: ArrowReaderMetadata,
    page_index_columns: &[String],
    phys_projected: Option<&[String]>,
) -> Result<ArrowReaderMetadata> {
    let base_meta = if page_index_columns.is_empty() {
        prelim_meta
    } else {
        let mask = build_page_index_mask(
            prelim_meta.metadata().file_metadata().schema_descr(),
            page_index_columns,
        );
        drop(prelim_meta);
        let page_opts = ArrowReaderOptions::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .with_page_index_mask(mask);
        ArrowReaderMetadata::load(file, page_opts)
            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?
    };

    let schema_hint =
        build_arrow_reader_schema_hint(base_meta.metadata(), base_meta.schema(), phys_projected);
    if let Some(hint) = schema_hint
        && let Ok(hinted_meta) = ArrowReaderMetadata::try_new(
            Arc::clone(base_meta.metadata()),
            ArrowReaderOptions::new().with_schema(hint),
        )
    {
        return Ok(hinted_meta);
    }

    Ok(base_meta)
}

#[allow(clippy::too_many_arguments)]
fn scan_single_local_file(
    file_idx: u32,
    path: &Path,
    rg_morsel: Option<(usize, u32)>,
    root_dir: Option<&Path>,
    is_single_file: bool,
    opts: &ScanOptions,
    max_readers: usize,
    sink: &LocalScanSink,
    cached_identities: &[OnceLock<LocalFileIdentity>],
) -> Result<()> {
    let file = open_verified_local_parquet_file(cached_identities, file_idx as usize, path)?;

    let hive_parts = root_dir
        .map(|root| extract_hive_partitions(root, path))
        .unwrap_or_default();

    let prelim_meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;
    let (phys_projected, hive_to_inject) = split_physical_and_hive_columns(
        opts.projected_columns.as_deref(),
        &hive_parts,
        prelim_meta.metadata().file_metadata().schema_descr(),
    );

    let arrow_meta = apply_local_reader_schema_hint(
        &file,
        path,
        prelim_meta,
        &opts.page_index_columns,
        phys_projected.as_deref(),
    )?;

    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let projection =
        build_projection_mask_with_strict(schema_descr, phys_projected.as_deref(), is_single_file)?;

    let (_, est_row_bytes) =
        estimate_parquet_scan_footprint(arrow_meta.metadata(), phys_projected.as_deref());
    let batch_size = opts.budget.adaptive_batch_size(est_row_bytes, max_readers);

    let src = LocalRgSource {
        file: &file,
        path,
        arrow_meta: &arrow_meta,
        projection: &projection,
    };
    let file_skip_ranges = opts.skip_row_ranges.get(&file_idx);
    if let Some((rg_idx, rg_start_offset)) = rg_morsel {
        let rg_skip = file_skip_ranges
            .and_then(|m| m.get(&rg_idx))
            .map(Vec::as_slice);
        let _ = scan_local_rg_with_skips(
            file_idx,
            &src,
            &hive_to_inject,
            &LocalRgSpan {
                rg_idx,
                rg_start_offset,
                batch_size,
                skip_row_ranges: rg_skip,
            },
            sink,
        )?;
    } else if file_skip_ranges.is_some_and(|m| !m.is_empty()) {
        let mut row_acc = 0_u64;
        for (rg_idx, rg) in arrow_meta.metadata().row_groups().iter().enumerate() {
            let rg_rows = row_group_rows(rg, path.display())?;
            let start_u32 = u32::try_from(row_acc).map_err(|_| {
                LakeDiffError::InvalidContract("file row offset exceeds u32::MAX".to_owned())
            })?;
            row_acc = row_acc.saturating_add(rg_rows);
            if rg_rows == 0 {
                continue;
            }
            let rg_skip = file_skip_ranges
                .and_then(|m| m.get(&rg_idx))
                .map(Vec::as_slice);
            if !scan_local_rg_with_skips(
                file_idx,
                &src,
                &hive_to_inject,
                &LocalRgSpan {
                    rg_idx,
                    rg_start_offset: start_u32,
                    batch_size,
                    skip_row_ranges: rg_skip,
                },
                sink,
            )? {
                break;
            }
        }
    } else {
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
            BufferedChunkFile::from_file(file)?,
            arrow_meta,
        )
        .with_projection(projection)
        .with_batch_size(batch_size)
        .build()
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;

        let mut cur_offset = 0_u32;
        for batch_result in reader {
            let batch = batch_result.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            let batch = inject_hive_columns(batch, &hive_to_inject)?;
            let batch_rows = u32::try_from(batch.num_rows()).map_err(|_| {
                LakeDiffError::InvalidContract("batch row count exceeds u32::MAX".to_owned())
            })?;
            let next_offset = cur_offset.checked_add(batch_rows).ok_or_else(|| {
                LakeDiffError::InvalidContract("file row offset exceeds u32::MAX".to_owned())
            })?;
            if !sink.send_batch(file_idx, cur_offset, batch) {
                break;
            }
            cur_offset = next_offset;
        }
    }

    Ok(())
}

/// Per-row-group byte-exact page-skip plan.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RowGroupPageSkip {
    pub rg_idx: usize,
    pub skipped_row_ranges: Vec<Range<u64>>,
}

/// File-pair byte-exact page-level skip plan.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PageSkipPlan {
    pub summary: PageSkipSummary,
    pub row_groups: Vec<RowGroupPageSkip>,
}

impl PageSkipPlan {
    fn fallback(reason: impl Into<String>) -> Self {
        Self {
            summary: PageSkipSummary {
                spans_skipped: 0,
                rows_skipped: 0,
                fallback_reason: Some(reason.into()),
            },
            row_groups: Vec::new(),
        }
    }

    /// Convert per-row-group skipped spans into a map suitable for `ScanOptions::skip_row_ranges`.
    #[must_use]
    pub fn to_skip_row_ranges(&self) -> BTreeMap<usize, Vec<Range<u64>>> {
        self.row_groups
            .iter()
            .filter(|rg| !rg.skipped_row_ranges.is_empty())
            .map(|rg| (rg.rg_idx, rg.skipped_row_ranges.clone()))
            .collect()
    }
}

/// Check a local row-group column's built-in Parquet `Sbbf` Bloom filter for `value_bytes`.
///
/// Returns `Ok(None)` if the column chunk has no Bloom filter.
pub fn check_local_rg_bloom_filter(
    path: &Path,
    meta: &ParquetMetaData,
    rg_idx: usize,
    col_idx: usize,
    value_bytes: &[u8],
) -> Result<Option<bool>> {
    if rg_idx >= meta.num_row_groups() {
        return Err(LakeDiffError::InvalidContract(format!(
            "row group index {rg_idx} out of bounds (num_row_groups: {})",
            meta.num_row_groups()
        )));
    }
    let rg = meta.row_group(rg_idx);
    if col_idx >= rg.num_columns() {
        return Err(LakeDiffError::InvalidContract(format!(
            "column index {col_idx} out of bounds (num_columns: {})",
            rg.num_columns()
        )));
    }
    let file = File::open(path)?;
    let arrow_meta =
        ArrowReaderMetadata::try_new(Arc::new(meta.clone()), ArrowReaderOptions::new())
            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(
        BufferedChunkFile::from_file(file)?,
        arrow_meta,
    );
    let bloom = builder
        .get_row_group_column_bloom_filter(rg_idx, col_idx)
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;
    Ok(bloom.map(|sbbf| sbbf.check(value_bytes)))
}

fn build_kept_row_selection_and_offsets(
    rg_rows: usize,
    rg_start_offset: u32,
    skipped_ranges: &[Range<u64>],
) -> Result<(Option<RowSelection>, Vec<u32>)> {
    if skipped_ranges.is_empty() || rg_rows == 0 {
        return Ok((None, Vec::new()));
    }
    let mut normalized: Vec<Range<usize>> = Vec::with_capacity(skipped_ranges.len());
    for r in skipped_ranges {
        let s = usize::try_from(r.start).unwrap_or(rg_rows).min(rg_rows);
        let e = usize::try_from(r.end).unwrap_or(rg_rows).min(rg_rows);
        if s >= e {
            continue;
        }
        if let Some(last) = normalized.last_mut()
            && s <= last.end
        {
            last.end = last.end.max(e);
        } else {
            normalized.push(s..e);
        }
    }
    if normalized.is_empty() {
        return Ok((None, Vec::new()));
    }

    let mut kept_ranges: Vec<Range<usize>> = Vec::new();
    let mut cursor = 0_usize;
    for skip in &normalized {
        if cursor < skip.start {
            kept_ranges.push(cursor..skip.start);
        }
        cursor = cursor.max(skip.end);
    }
    if cursor < rg_rows {
        kept_ranges.push(cursor..rg_rows);
    }

    let kept_total: usize = kept_ranges.iter().map(|r| r.end - r.start).sum();
    let mut offsets = Vec::with_capacity(kept_total);
    for r in &kept_ranges {
        for row in r.clone() {
            let row_u32 = u32::try_from(row).map_err(|_| {
                LakeDiffError::InvalidContract("row index exceeds u32::MAX".to_owned())
            })?;
            let off = rg_start_offset.checked_add(row_u32).ok_or_else(|| {
                LakeDiffError::InvalidContract("file row offset exceeds u32::MAX".to_owned())
            })?;
            offsets.push(off);
        }
    }
    let selection = RowSelection::from_consecutive_ranges(kept_ranges.into_iter(), rg_rows);
    Ok((Some(selection), offsets))
}

fn scan_local_rg_with_skips(
    file_idx: u32,
    src: &LocalRgSource<'_>,
    hive_to_inject: &[(String, Option<String>)],
    span: &LocalRgSpan<'_>,
    sink: &LocalScanSink,
) -> Result<bool> {
    let Some((reader, mut cursor)) = open_local_rg_reader(src, span)? else {
        return Ok(true);
    };

    for batch_result in reader {
        let batch = batch_result.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        if batch.num_rows() == 0 {
            continue;
        }
        let batch = inject_hive_columns(batch, hive_to_inject)?;
        let origin = cursor.next_origin(batch.num_rows())?;
        if !sink.send_batch_with_origin(file_idx, origin, batch) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn memcmp_file_ranges(
    left: &mut File,
    left_range: Range<u64>,
    right: &mut File,
    right_range: Range<u64>,
) -> Result<bool> {
    let left_len = left_range.end.saturating_sub(left_range.start);
    let right_len = right_range.end.saturating_sub(right_range.start);
    if left_len != right_len {
        return Ok(false);
    }
    if left_len == 0 {
        return Ok(true);
    }
    left.seek(SeekFrom::Start(left_range.start))?;
    right.seek(SeekFrom::Start(right_range.start))?;
    let mut left_buf = vec![0_u8; CHUNK_HASH_READ_BUF_BYTES];
    let mut right_buf = vec![0_u8; CHUNK_HASH_READ_BUF_BYTES];
    let mut remaining = left_len;
    while remaining > 0 {
        let chunk = usize::try_from(remaining.min(CHUNK_HASH_READ_BUF_BYTES as u64))
            .unwrap_or(CHUNK_HASH_READ_BUF_BYTES);
        left.read_exact(&mut left_buf[..chunk])?;
        right.read_exact(&mut right_buf[..chunk])?;
        if left_buf[..chunk] != right_buf[..chunk] {
            return Ok(false);
        }
        remaining -= chunk as u64;
    }
    Ok(true)
}

fn validate_offset_index(
    oi: &parquet::file::page_index::offset_index::OffsetIndexMetaData,
    chunk_range: &Range<u64>,
    rg_num_rows: u64,
) -> std::result::Result<(), &'static str> {
    let locs = oi.page_locations();
    if locs.is_empty() {
        return Err("empty_offset_index");
    }
    if locs[0].first_row_index != 0 {
        return Err("offset_index_first_row_nonzero");
    }
    let first_offset = u64::try_from(locs[0].offset).map_err(|_| "negative_page_offset")?;
    if first_offset < chunk_range.start {
        return Err("page_offset_before_chunk_start");
    }
    let mut prev_first_row = -1_i64;
    for (i, loc) in locs.iter().enumerate() {
        if loc.first_row_index <= prev_first_row {
            return Err("offset_index_non_increasing_row_index");
        }
        let first_row_u64 =
            u64::try_from(loc.first_row_index).map_err(|_| "negative_first_row_index")?;
        if first_row_u64 >= rg_num_rows {
            return Err("offset_index_row_index_oob");
        }
        prev_first_row = loc.first_row_index;

        let page_start = u64::try_from(loc.offset).map_err(|_| "negative_page_offset")?;
        let page_len =
            u64::try_from(loc.compressed_page_size).map_err(|_| "non_positive_page_size")?;
        if page_len == 0 {
            return Err("zero_compressed_page_size");
        }
        let page_end = page_start
            .checked_add(page_len)
            .ok_or("page_offset_overflow")?;
        if let Some(next_loc) = locs.get(i + 1) {
            let next_start = u64::try_from(next_loc.offset).map_err(|_| "negative_page_offset")?;
            if page_end != next_start {
                return Err("non_contiguous_page_offsets");
            }
        } else if page_end != chunk_range.end {
            return Err("last_page_not_at_chunk_end");
        }
    }
    Ok(())
}

fn coalesce_sorted_ranges(ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    let mut out: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
    for r in ranges {
        if r.start >= r.end {
            continue;
        }
        if let Some(last) = out.last_mut()
            && r.start <= last.end
        {
            last.end = last.end.max(r.end);
        } else {
            out.push(r);
        }
    }
    out
}

fn intersect_sorted_ranges(a: &[Range<u64>], b: &[Range<u64>]) -> Vec<Range<u64>> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < a.len() && j < b.len() {
        let start = a[i].start.max(b[j].start);
        let end = a[i].end.min(b[j].end);
        if start < end {
            out.push(start..end);
        }
        if a[i].end < b[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    coalesce_sorted_ranges(out)
}

/// Plan byte-exact page-level skips across a pair of local plain Parquet files.
///
/// Enforces a conservative allowlist:
/// 1. Both files are local plain Parquet (no `PARE` magic, no `file_path`).
/// 2. `schema_ok` is true (Gate 0 exact schema match).
/// 3. Every compared column is a top-level primitive leaf (`path.len() == 1`, `max_rep_level == 0`,
///    `max_def_level <= 1`), equal physical/logical/converted type, `type_length`, repetition,
///    codec, and NOT `LogicalType::Variant`.
/// 4. `OffsetIndex` is present on both sides and self-consistent (`first_row_index[0] == 0`,
///    strictly increasing `< num_rows`, contiguous offsets ending at chunk end, passing
///    `safe_column_chunk_byte_range` and `verify_non_overlapping_ranges`).
/// 5. Dictionary bytes `[chunk_start, locations[0].offset)` have equal length and are
///    byte-identical via 64 KiB `memcmp`.
/// 6. Aligned data page pairs have equal row-group index, `first_row_index`, row count,
///    `compressed_page_size`, and byte-identical raw bytes (header + payload) via 64 KiB `memcmp`.
/// 7. Skipped span = row range covered by whole identical page pairs in every compared column.
/// 8. `full_scan_observer` disables page skipping with an explicit `fallback_reason`.
pub fn plan_local_page_skips(
    left_path: &Path,
    right_path: &Path,
    left_meta: &ParquetMetaData,
    right_meta: &ParquetMetaData,
    aligned_leaf_col_pairs: &[(usize, usize)],
    schema_ok: bool,
    full_scan_observer: bool,
) -> PageSkipPlan {
    if full_scan_observer {
        return PageSkipPlan::fallback("full_scan_observer_active");
    }
    if !schema_ok {
        return PageSkipPlan::fallback("schema_not_exact");
    }
    if aligned_leaf_col_pairs.is_empty() {
        return PageSkipPlan::fallback("no_aligned_columns");
    }
    if check_local_parquet_magic(left_path).is_err()
        || check_local_parquet_magic(right_path).is_err()
    {
        return PageSkipPlan::fallback("encrypted_or_unreadable_parquet");
    }
    let (Ok(mut left_file), Ok(mut right_file)) = (File::open(left_path), File::open(right_path))
    else {
        return PageSkipPlan::fallback("failed_to_open_local_files");
    };
    let (Ok(left_file_meta), Ok(right_file_meta)) = (left_file.metadata(), right_file.metadata())
    else {
        return PageSkipPlan::fallback("failed_to_stat_local_files");
    };
    let left_file_size = left_file_meta.len();
    let right_file_size = right_file_meta.len();

    let num_rgs = left_meta.num_row_groups();
    if num_rgs != right_meta.num_row_groups() {
        return PageSkipPlan::fallback("row_group_count_mismatch");
    }

    let left_schema = left_meta.file_metadata().schema_descr();
    let right_schema = right_meta.file_metadata().schema_descr();
    for &(l_col_idx, r_col_idx) in aligned_leaf_col_pairs {
        if l_col_idx >= left_schema.num_columns() || r_col_idx >= right_schema.num_columns() {
            return PageSkipPlan::fallback("column_index_out_of_bounds");
        }
        let l_col = left_schema.column(l_col_idx);
        let r_col = right_schema.column(r_col_idx);
        if l_col.path().parts().len() != 1
            || r_col.path().parts().len() != 1
            || l_col.max_rep_level() != 0
            || r_col.max_rep_level() != 0
            || l_col.max_def_level() > 1
            || r_col.max_def_level() > 1
        {
            return PageSkipPlan::fallback("non_flat_or_nested_column");
        }
        if l_col.physical_type() != r_col.physical_type()
            || l_col.logical_type_ref() != r_col.logical_type_ref()
            || l_col.converted_type() != r_col.converted_type()
            || l_col.type_length() != r_col.type_length()
            || l_col.self_type().get_basic_info().repetition()
                != r_col.self_type().get_basic_info().repetition()
        {
            return PageSkipPlan::fallback("column_type_metadata_mismatch");
        }
        if matches!(
            l_col.logical_type_ref(),
            Some(parquet::basic::LogicalType::Variant(_))
        ) || matches!(
            r_col.logical_type_ref(),
            Some(parquet::basic::LogicalType::Variant(_))
        ) {
            return PageSkipPlan::fallback("variant_column_excluded");
        }
    }

    let mut plan = PageSkipPlan::default();
    let mut first_rg_fallback: Option<&'static str> = None;

    for rg_idx in 0..num_rgs {
        let l_rg = left_meta.row_group(rg_idx);
        let r_rg = right_meta.row_group(rg_idx);
        let Ok(l_rows) = row_group_rows(l_rg, left_path.display()) else {
            first_rg_fallback.get_or_insert("negative_row_group_rows");
            continue;
        };
        let Ok(r_rows) = row_group_rows(r_rg, right_path.display()) else {
            first_rg_fallback.get_or_insert("negative_row_group_rows");
            continue;
        };
        if l_rows != r_rows || l_rows == 0 {
            if l_rows != r_rows {
                first_rg_fallback.get_or_insert("row_group_row_count_mismatch");
            }
            continue;
        }

        let l_pi = left_meta.page_index_for_row_group(rg_idx);
        let r_pi = right_meta.page_index_for_row_group(rg_idx);

        let mut left_ranges = Vec::with_capacity(aligned_leaf_col_pairs.len());
        let mut right_ranges = Vec::with_capacity(aligned_leaf_col_pairs.len());
        let mut col_checks_ok = true;

        for &(l_col_idx, r_col_idx) in aligned_leaf_col_pairs {
            if l_col_idx >= l_rg.num_columns() || r_col_idx >= r_rg.num_columns() {
                first_rg_fallback.get_or_insert("column_chunk_index_oob");
                col_checks_ok = false;
                break;
            }
            let l_chunk = l_rg.column(l_col_idx);
            let r_chunk = r_rg.column(r_col_idx);
            if l_chunk.file_path().is_some() || r_chunk.file_path().is_some() {
                first_rg_fallback.get_or_insert("external_column_chunk_file_path");
                col_checks_ok = false;
                break;
            }
            if l_chunk.compression() != r_chunk.compression() {
                first_rg_fallback.get_or_insert("compression_codec_mismatch");
                col_checks_ok = false;
                break;
            }
            let Ok(l_range) = safe_column_chunk_byte_range(l_chunk, left_file_size) else {
                first_rg_fallback.get_or_insert("invalid_left_column_chunk_range");
                col_checks_ok = false;
                break;
            };
            let Ok(r_range) = safe_column_chunk_byte_range(r_chunk, right_file_size) else {
                first_rg_fallback.get_or_insert("invalid_right_column_chunk_range");
                col_checks_ok = false;
                break;
            };
            left_ranges.push(l_range);
            right_ranges.push(r_range);
        }

        if !col_checks_ok {
            continue;
        }
        if verify_non_overlapping_ranges(&left_ranges).is_err()
            || verify_non_overlapping_ranges(&right_ranges).is_err()
        {
            first_rg_fallback.get_or_insert("overlapping_column_chunk_ranges");
            continue;
        }

        let mut rg_intersection: Option<Vec<Range<u64>>> = None;
        for (pair_idx, &(l_col_idx, r_col_idx)) in aligned_leaf_col_pairs.iter().enumerate() {
            let Some(l_oi) = l_pi.offset_index(l_col_idx) else {
                first_rg_fallback.get_or_insert("missing_left_offset_index");
                rg_intersection = Some(Vec::new());
                break;
            };
            let Some(r_oi) = r_pi.offset_index(r_col_idx) else {
                first_rg_fallback.get_or_insert("missing_right_offset_index");
                rg_intersection = Some(Vec::new());
                break;
            };
            let l_chunk_range = &left_ranges[pair_idx];
            let r_chunk_range = &right_ranges[pair_idx];
            if let Err(reason) = validate_offset_index(l_oi, l_chunk_range, l_rows) {
                first_rg_fallback.get_or_insert(reason);
                rg_intersection = Some(Vec::new());
                break;
            }
            if let Err(reason) = validate_offset_index(r_oi, r_chunk_range, r_rows) {
                first_rg_fallback.get_or_insert(reason);
                rg_intersection = Some(Vec::new());
                break;
            }

            let l_locs = l_oi.page_locations();
            let r_locs = r_oi.page_locations();
            let l_first_page_off = u64::try_from(l_locs[0].offset).unwrap_or(0);
            let r_first_page_off = u64::try_from(r_locs[0].offset).unwrap_or(0);
            let l_dict_range = l_chunk_range.start..l_first_page_off;
            let r_dict_range = r_chunk_range.start..r_first_page_off;
            let Ok(dict_eq) =
                memcmp_file_ranges(&mut left_file, l_dict_range, &mut right_file, r_dict_range)
            else {
                first_rg_fallback.get_or_insert("dictionary_memcmp_io_error");
                rg_intersection = Some(Vec::new());
                break;
            };
            if !dict_eq {
                rg_intersection = Some(Vec::new());
                break;
            }

            let mut col_identical = Vec::new();
            let aligned_pages = l_locs.len().min(r_locs.len());
            for p_idx in 0..aligned_pages {
                let l_loc = &l_locs[p_idx];
                let r_loc = &r_locs[p_idx];
                if l_loc.first_row_index != r_loc.first_row_index
                    || l_loc.compressed_page_size != r_loc.compressed_page_size
                {
                    continue;
                }
                let l_first_row = u64::try_from(l_loc.first_row_index).unwrap_or(0);
                let l_next_row = l_locs
                    .get(p_idx + 1)
                    .and_then(|n| u64::try_from(n.first_row_index).ok())
                    .unwrap_or(l_rows);
                let r_next_row = r_locs
                    .get(p_idx + 1)
                    .and_then(|n| u64::try_from(n.first_row_index).ok())
                    .unwrap_or(r_rows);
                if l_next_row != r_next_row || l_first_row >= l_next_row {
                    continue;
                }
                let l_page_start = u64::try_from(l_loc.offset).unwrap_or(0);
                let r_page_start = u64::try_from(r_loc.offset).unwrap_or(0);
                let page_len = u64::try_from(l_loc.compressed_page_size).unwrap_or(0);
                let l_page_range = l_page_start..l_page_start.saturating_add(page_len);
                let r_page_range = r_page_start..r_page_start.saturating_add(page_len);
                if matches!(
                    memcmp_file_ranges(&mut left_file, l_page_range, &mut right_file, r_page_range),
                    Ok(true)
                ) {
                    col_identical.push(l_first_row..l_next_row);
                }
            }
            let col_identical = coalesce_sorted_ranges(col_identical);
            rg_intersection = Some(match rg_intersection {
                None => col_identical,
                Some(prev) => intersect_sorted_ranges(&prev, &col_identical),
            });
            if rg_intersection.as_ref().is_some_and(Vec::is_empty) {
                break;
            }
        }

        if let Some(skipped) = rg_intersection
            && !skipped.is_empty()
        {
            plan.summary.spans_skipped += skipped.len();
            plan.summary.rows_skipped += skipped.iter().map(|r| r.end - r.start).sum::<u64>();
            plan.row_groups.push(RowGroupPageSkip {
                rg_idx,
                skipped_row_ranges: skipped,
            });
        }
    }

    if plan.summary.rows_skipped == 0
        && let Some(reason) = first_rg_fallback
    {
        plan.summary.fallback_reason = Some(reason.to_owned());
    }
    plan
}

fn load_local_hydration_meta(
    file: &File,
    path: &Path,
    hive_parts: &[(String, Option<String>)],
    projected_columns: &[String],
    is_single_file: bool,
    cache_slot: Option<&OnceLock<ArrowReaderMetadata>>,
    cached_footer: Option<Arc<ParquetMetaData>>,
) -> Result<(ArrowReaderMetadata, Vec<String>, HivePartitions)> {
    let load_with_footer =
        |footer: Option<Arc<ParquetMetaData>>| -> Result<(ArrowReaderMetadata, PageIndexPolicy)> {
            if let Some(pq_meta) = footer
                && pq_meta.num_row_groups() > 64
            {
                let policy = PageIndexPolicy::Skip;
                let loaded = ArrowReaderMetadata::try_new(
                    pq_meta,
                    ArrowReaderOptions::new().with_page_index_policy(policy),
                )
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;
                return Ok((loaded, policy));
            }
            let policy = PageIndexPolicy::Optional;
            let opts = ArrowReaderOptions::new().with_page_index_policy(policy);
            let loaded = ArrowReaderMetadata::load(file, opts)
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;
            Ok((loaded, policy))
        };

    let (base_meta, index_policy) = if let Some(slot) = cache_slot {
        if let Some(cached) = slot.get() {
            let policy = if cached.metadata().num_row_groups() > 64 {
                PageIndexPolicy::Skip
            } else {
                PageIndexPolicy::Optional
            };
            (cached.clone(), policy)
        } else {
            let (loaded, policy) = load_with_footer(cached_footer)?;
            let _ = slot.set(loaded.clone());
            (slot.get().cloned().unwrap_or(loaded), policy)
        }
    } else {
        load_with_footer(cached_footer)?
    };

    let base_descr = base_meta.metadata().file_metadata().schema_descr();
    let (phys_projected_opt, hive_to_inject) =
        split_physical_and_hive_columns(Some(projected_columns), hive_parts, base_descr);
    let phys_projected = phys_projected_opt.unwrap_or_default();
    let _ = build_projection_mask_with_strict(base_descr, Some(&phys_projected), is_single_file)?;

    let arrow_meta = if phys_projected.is_empty() {
        base_meta
    } else if let Some(hint) = build_hydration_schema_hint(
        base_meta.metadata(),
        base_meta.schema(),
        Some(&phys_projected),
    ) && let Ok(hinted_meta) = ArrowReaderMetadata::try_new(
        Arc::clone(base_meta.metadata()),
        ArrowReaderOptions::new()
            .with_page_index_policy(index_policy)
            .with_schema(hint),
    ) {
        hinted_meta
    } else {
        base_meta
    };

    Ok((arrow_meta, phys_projected, hive_to_inject))
}

fn hydration_max_batch(
    budget: &MemoryBudget,
    est_row_bytes: usize,
    max_concurrent: usize,
) -> usize {
    let adaptive = budget.adaptive_batch_size(est_row_bytes, max_concurrent);
    if est_row_bytes >= 4096 {
        adaptive.min(16)
    } else {
        adaptive.min(1024)
    }
}

#[allow(clippy::too_many_arguments)]
fn hydrate_with_meta(
    file_idx: u32,
    file: File,
    path: &Path,
    arrow_meta: ArrowReaderMetadata,
    phys_projected: &[String],
    hive_to_inject: &[(String, Option<String>)],
    sorted_deduped_offsets: &[u32],
    is_single_file: bool,
    budget: &MemoryBudget,
    max_concurrent: usize,
) -> Result<Vec<HydratedBatch>> {
    let Some(plan) = build_row_group_selection(
        arrow_meta.metadata(),
        sorted_deduped_offsets,
        path.display(),
    )?
    else {
        return Ok(Vec::new());
    };

    if phys_projected.is_empty() {
        let empty_batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            Vec::new(),
            &RecordBatchOptions::new().with_row_count(Some(plan.valid_offsets.len())),
        )
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        let batch = inject_hive_columns(empty_batch, hive_to_inject)?;
        return Ok(vec![HydratedBatch {
            file_idx,
            row_offsets: plan.valid_offsets,
            batch,
        }]);
    }

    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let projection =
        build_projection_mask_with_strict(schema_descr, Some(phys_projected), is_single_file)?;
    let (_, est_row_bytes) =
        estimate_parquet_scan_footprint(arrow_meta.metadata(), Some(phys_projected));
    let max_batch = hydration_max_batch(budget, est_row_bytes, max_concurrent);
    let batch_size = plan.valid_offsets.len().clamp(1, max_batch);

    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
        BufferedChunkFile::from_file(file)?,
        arrow_meta,
    )
    .with_projection(projection)
    .with_row_groups(plan.selected_row_groups)
    .with_row_selection(plan.selection)
    .with_batch_size(batch_size)
    .build()
    .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;

    let mut out = Vec::new();
    let mut cursor = 0_usize;
    for batch_result in reader {
        let batch = batch_result.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        let batch = inject_hive_columns(batch, hive_to_inject)?;
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        let end = cursor.checked_add(n).ok_or_else(|| {
            LakeDiffError::Parquet("hydrated row count overflowed expected selection".to_owned())
        })?;
        if end > plan.valid_offsets.len() {
            return Err(LakeDiffError::Parquet(format!(
                "hydrated batch yielded {} rows, exceeding selected {}",
                end,
                plan.valid_offsets.len()
            )));
        }
        out.push(HydratedBatch {
            file_idx,
            row_offsets: plan.valid_offsets[cursor..end].to_vec(),
            batch,
        });
        cursor = end;
    }

    if cursor != plan.valid_offsets.len() {
        return Err(LakeDiffError::Parquet(format!(
            "hydrated {cursor} rows, expected {}",
            plan.valid_offsets.len()
        )));
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn hydrate_single_local_file(
    file_idx: u32,
    path: &Path,
    root_dir: Option<&Path>,
    is_single_file: bool,
    sorted_deduped_offsets: &[u32],
    projected_columns: &[String],
    budget: &MemoryBudget,
    max_concurrent: usize,
    cached_footer: Option<Arc<ParquetMetaData>>,
    cached_identities: &[OnceLock<LocalFileIdentity>],
) -> Result<Vec<HydratedBatch>> {
    let file = open_verified_local_parquet_file(cached_identities, file_idx as usize, path)?;

    let hive_parts = root_dir
        .map(|root| extract_hive_partitions(root, path))
        .unwrap_or_default();

    let (arrow_meta, phys_projected, hive_to_inject) = load_local_hydration_meta(
        &file,
        path,
        &hive_parts,
        projected_columns,
        is_single_file,
        None,
        cached_footer,
    )?;

    hydrate_with_meta(
        file_idx,
        file,
        path,
        arrow_meta,
        &phys_projected,
        &hive_to_inject,
        sorted_deduped_offsets,
        is_single_file,
        budget,
        max_concurrent,
    )
}

fn build_rg_row_selection(local_offsets: &[usize], rg_rows: usize) -> RowSelection {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for &off in local_offsets {
        if let Some(last) = ranges.last_mut()
            && last.end == off
        {
            last.end += 1;
        } else {
            ranges.push(off..off + 1);
        }
    }
    RowSelection::from_consecutive_ranges(ranges.into_iter(), rg_rows)
}

fn read_single_col_chunk(
    file: &File,
    path: &Path,
    arrow_meta: &ArrowReaderMetadata,
    root_idx: usize,
    rg_idx: usize,
    selection: RowSelection,
    expected_rows: usize,
) -> Result<Option<(Field, ArrayRef)>> {
    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let mask = ProjectionMask::roots(schema_descr, [root_idx]);
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
        BufferedChunkFile::try_clone_file(file)?,
        arrow_meta.clone(),
    )
    .with_projection(mask)
    .with_row_groups(vec![rg_idx])
    .with_row_selection(selection)
    .with_batch_size(expected_rows.max(1))
    .build()
    .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;

    let mut extracted: Option<(Field, ArrayRef)> = None;
    for batch_res in reader {
        let batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        if n != expected_rows || extracted.is_some() {
            return Ok(None);
        }
        extracted = Some((
            batch.schema().field(0).as_ref().clone(),
            Arc::clone(batch.column(0)),
        ));
    }

    if extracted.is_none() && expected_rows > 0 {
        return Err(LakeDiffError::Parquet(format!(
            "hydrated 0 rows for column index {root_idx} in {}, expected {expected_rows}",
            path.display()
        )));
    }
    Ok(extracted)
}

#[allow(clippy::too_many_arguments)]
fn hydrate_chunk_one_col_sequential(
    file_idx: u32,
    file: &File,
    path: &Path,
    arrow_meta: &ArrowReaderMetadata,
    present_root_indices: &[usize],
    hive_to_inject: &[(String, Option<String>)],
    rg_idx: usize,
    rg_rows: usize,
    chunk_file_offsets: &[u32],
    chunk_local_offsets: &[usize],
) -> Result<Option<HydratedBatch>> {
    let chunk_len = chunk_file_offsets.len();
    let sel = build_rg_row_selection(chunk_local_offsets, rg_rows);
    let mut fields = Vec::with_capacity(present_root_indices.len());
    let mut cols = Vec::with_capacity(present_root_indices.len());

    for &root_idx in present_root_indices {
        let Some((field, col)) = read_single_col_chunk(
            file,
            path,
            arrow_meta,
            root_idx,
            rg_idx,
            sel.clone(),
            chunk_len,
        )?
        else {
            return Ok(None);
        };
        fields.push(field);
        cols.push(col);
    }

    let batch = RecordBatch::try_new_with_options(
        Arc::new(Schema::new(fields)),
        cols,
        &RecordBatchOptions::new().with_row_count(Some(chunk_len)),
    )
    .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    let batch = inject_hive_columns(batch, hive_to_inject)?;
    Ok(Some(HydratedBatch {
        file_idx,
        row_offsets: chunk_file_offsets.to_vec(),
        batch,
    }))
}

#[allow(clippy::too_many_arguments)]
fn hydrate_single_col_chunk_streaming(
    file_idx: u32,
    file: &File,
    path: &Path,
    arrow_meta: &ArrowReaderMetadata,
    root_idx: usize,
    hive_to_inject: &[(String, Option<String>)],
    rg_idx: usize,
    rg_rows: usize,
    chunk_file_offsets: &[u32],
    chunk_local_offsets: &[usize],
    batch_size: usize,
    out: &mut Vec<HydratedBatch>,
) -> Result<()> {
    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let mask = ProjectionMask::roots(schema_descr, [root_idx]);
    let sel = build_rg_row_selection(chunk_local_offsets, rg_rows);
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
        BufferedChunkFile::try_clone_file(file)?,
        arrow_meta.clone(),
    )
    .with_projection(mask)
    .with_row_groups(vec![rg_idx])
    .with_row_selection(sel)
    .with_batch_size(batch_size.max(1))
    .build()
    .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", path.display())))?;

    let mut offset = 0_usize;
    for batch_res in reader {
        let batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        let next_offset = offset.checked_add(n).ok_or_else(|| {
            LakeDiffError::Parquet("hydrated row count overflowed expected selection".to_owned())
        })?;
        if next_offset > chunk_file_offsets.len() {
            return Err(LakeDiffError::Parquet(format!(
                "hydrated batch yielded {} rows, exceeding selected {}",
                next_offset,
                chunk_file_offsets.len()
            )));
        }
        let batch = inject_hive_columns(batch, hive_to_inject)?;
        out.push(HydratedBatch {
            file_idx,
            row_offsets: chunk_file_offsets[offset..next_offset].to_vec(),
            batch,
        });
        offset = next_offset;
    }

    if offset != chunk_file_offsets.len() {
        return Err(LakeDiffError::Parquet(format!(
            "hydrated {offset} rows, expected {}",
            chunk_file_offsets.len()
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn hydrate_single_local_file_one_col_cached(
    file_idx: u32,
    path: &Path,
    root_dir: Option<&Path>,
    is_single_file: bool,
    sorted_deduped_offsets: &[u32],
    projected_columns: &[String],
    budget: &MemoryBudget,
    max_concurrent: usize,
    cache_slot: Option<&OnceLock<ArrowReaderMetadata>>,
    cached_footer: Option<Arc<ParquetMetaData>>,
    cached_identities: &[OnceLock<LocalFileIdentity>],
) -> Result<Vec<HydratedBatch>> {
    let file = open_verified_local_parquet_file(cached_identities, file_idx as usize, path)?;

    let hive_parts = root_dir
        .map(|root| extract_hive_partitions(root, path))
        .unwrap_or_default();

    let (arrow_meta, phys_projected, hive_to_inject) = load_local_hydration_meta(
        &file,
        path,
        &hive_parts,
        projected_columns,
        is_single_file,
        cache_slot,
        cached_footer,
    )?;

    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let root_fields = schema_descr.root_schema().get_fields();
    let mut present_root_indices: Vec<usize> = phys_projected
        .iter()
        .filter_map(|col| root_fields.iter().position(|f| f.name() == col))
        .collect();
    present_root_indices.sort_unstable();
    present_root_indices.dedup();

    let mut rg_slices = Vec::new();
    let mut cursor = 0_usize;
    let mut rg_start_row = 0_u64;
    for (rg_idx, rg) in arrow_meta.metadata().row_groups().iter().enumerate() {
        let rg_rows_u64 = row_group_rows(rg, path.display())?;
        let rg_rows = usize::try_from(rg_rows_u64).unwrap_or(usize::MAX);
        let rg_end_row = rg_start_row.saturating_add(rg_rows_u64);

        while cursor < sorted_deduped_offsets.len()
            && u64::from(sorted_deduped_offsets[cursor]) < rg_start_row
        {
            cursor += 1;
        }
        let mut rg_file_offsets = Vec::new();
        let mut rg_local_offsets = Vec::new();
        while cursor < sorted_deduped_offsets.len()
            && u64::from(sorted_deduped_offsets[cursor]) < rg_end_row
        {
            let file_off = sorted_deduped_offsets[cursor];
            let local_off = usize::try_from(u64::from(file_off) - rg_start_row).unwrap_or(0);
            rg_file_offsets.push(file_off);
            rg_local_offsets.push(local_off);
            cursor += 1;
        }
        if !rg_file_offsets.is_empty() {
            rg_slices.push((rg_idx, rg_rows, rg_file_offsets, rg_local_offsets));
        }
        rg_start_row = rg_end_row;
        if cursor >= sorted_deduped_offsets.len() {
            break;
        }
    }

    if rg_slices.is_empty() {
        return Ok(Vec::new());
    }

    if present_root_indices.is_empty() {
        let valid_offsets: Vec<u32> = rg_slices
            .into_iter()
            .flat_map(|(_, _, offs, _)| offs)
            .collect();
        let empty_batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            Vec::new(),
            &RecordBatchOptions::new().with_row_count(Some(valid_offsets.len())),
        )
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        let batch = inject_hive_columns(empty_batch, &hive_to_inject)?;
        return Ok(vec![HydratedBatch {
            file_idx,
            row_offsets: valid_offsets,
            batch,
        }]);
    }

    let (_, est_row_bytes) =
        estimate_parquet_scan_footprint(arrow_meta.metadata(), Some(&phys_projected));
    if est_row_bytes < 4096 && present_root_indices.len() > 1 {
        return hydrate_with_meta(
            file_idx,
            file,
            path,
            arrow_meta,
            &phys_projected,
            &hive_to_inject,
            sorted_deduped_offsets,
            is_single_file,
            budget,
            max_concurrent,
        );
    }
    let chunk_cap = hydration_max_batch(budget, est_row_bytes, max_concurrent).max(1);

    let mut out = Vec::new();
    for (rg_idx, rg_rows, rg_file_offsets, rg_local_offsets) in rg_slices {
        if present_root_indices.len() == 1 {
            // One reader per row group, yielding chunk_cap-row batches: a reader per chunk
            // re-decompressed the column chunk from row 0 every chunk_cap selected rows.
            hydrate_single_col_chunk_streaming(
                file_idx,
                &file,
                path,
                &arrow_meta,
                present_root_indices[0],
                &hive_to_inject,
                rg_idx,
                rg_rows,
                &rg_file_offsets,
                &rg_local_offsets,
                chunk_cap,
                &mut out,
            )?;
            continue;
        }
        for start in (0..rg_file_offsets.len()).step_by(chunk_cap) {
            let end = (start + chunk_cap).min(rg_file_offsets.len());
            let chunk_file_offs = &rg_file_offsets[start..end];
            let chunk_local_offs = &rg_local_offsets[start..end];

            if let Some(hb) = hydrate_chunk_one_col_sequential(
                file_idx,
                &file,
                path,
                &arrow_meta,
                &present_root_indices,
                &hive_to_inject,
                rg_idx,
                rg_rows,
                chunk_file_offs,
                chunk_local_offs,
            )? {
                out.push(hb);
            } else {
                // Page split encountered: fall back to 1-row sequential reads (zero arrow-select).
                for (&single_file_off, &single_local_off) in
                    chunk_file_offs.iter().zip(chunk_local_offs.iter())
                {
                    let hb = hydrate_chunk_one_col_sequential(
                        file_idx,
                        &file,
                        path,
                        &arrow_meta,
                        &present_root_indices,
                        &hive_to_inject,
                        rg_idx,
                        rg_rows,
                        std::slice::from_ref(&single_file_off),
                        std::slice::from_ref(&single_local_off),
                    )?
                    .ok_or_else(|| {
                        LakeDiffError::Parquet(format!(
                            "1-row hydration fallback split unexpectedly in {}",
                            path.display()
                        ))
                    })?;
                    out.push(hb);
                }
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;
    use arrow_array::{Int64Array, StringArray};
    use arrow_schema::{DataType, Field};
    use parquet::arrow::ArrowWriter;

    #[test]
    fn local_reader_cap_scales_with_footprint_and_budget() {
        // 128 MiB -> scan_limit = 32 MiB
        let b128 = MemoryBudget::new(128 * 1024 * 1024);
        assert_eq!(compute_local_reader_cap(&b128, 0), b128.max_local_readers());
        assert_eq!(compute_local_reader_cap(&b128, 21 * 1024 * 1024), 1);
        assert_eq!(
            compute_local_reader_cap(&b128, 4 * 1024 * 1024),
            b128.max_local_readers()
        );

        // 512 MiB -> scan_limit = 128 MiB
        let b512 = MemoryBudget::new(512 * 1024 * 1024);
        assert_eq!(
            compute_local_reader_cap(&b512, 21 * 1024 * 1024),
            b512.max_local_readers().min(6)
        );
        assert_eq!(
            compute_local_reader_cap(&b512, 16 * 1024 * 1024),
            b512.max_local_readers()
        );
    }

    #[tokio::test]
    async fn local_hydrate_rows_with_budget_chunks_batches() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunked.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        let n = 2_500_usize;
        let ids: Vec<i64> = (0..n as i64).collect();
        let vals: Vec<String> = (0..n).map(|i| format!("row_{i:04}")).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(vals)),
            ],
        )
        .unwrap();
        let file = File::create(&path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let src = LocalParquetSource::new(path.display().to_string(), &path).unwrap();
        let offsets: Vec<u32> = (0..n as u32).collect();
        let budget = MemoryBudget::default();
        let hydrated = src
            .hydrate_rows_with_budget(
                &[HydrationRequest {
                    file_idx: 0,
                    row_offsets: offsets.clone(),
                }],
                &["id".to_owned(), "val".to_owned()],
                &budget,
            )
            .await
            .unwrap();

        assert!(hydrated.len() >= 3);
        let mut got_offsets = Vec::new();
        for hb in &hydrated {
            assert!(hb.batch.num_rows() <= 1024);
            got_offsets.extend_from_slice(&hb.row_offsets);
        }
        assert_eq!(got_offsets, offsets);
    }

    #[tokio::test]
    async fn local_hive_partition_and_multi_rg_scan() {
        let dir = tempfile::tempdir().unwrap();
        let part_dir = dir.path().join("region=us%2Deast");
        std::fs::create_dir_all(&part_dir).unwrap();
        let path = part_dir.join("multi_rg.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        let props = parquet::file::properties::WriterProperties::builder()
            .set_max_row_group_row_count(Some(50))
            .build();
        let file = File::create(&path).unwrap();
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
        for chunk in 0..4 {
            let start = chunk * 50;
            let ids: Vec<i64> = (start..start + 50).collect();
            let vals: Vec<String> = ids.iter().map(|i| format!("v_{i}")).collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(vals)),
                ],
            )
            .unwrap();
            writer.write(&batch).unwrap();
        }
        writer.close().unwrap();

        let src = LocalParquetSource::new(dir.path().display().to_string(), dir.path()).unwrap();
        let snap = src.snapshot_meta().await.unwrap();
        assert_eq!(snap.total_rows, 200);
        assert!(snap.est_row_bytes >= 16);
        let arrow_schema = snap.arrow_schema.as_ref().unwrap();
        assert!(arrow_schema.field_with_name("region").is_ok());

        let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.projected_columns = Some(vec!["id".to_owned(), "region".to_owned()]);
        let mut rx = src.open_indexed_scan(opts).unwrap();
        let mut total = 0_usize;
        let mut seen_offsets = HashSet::new();
        while let Some(item) = rx.recv().await {
            let ib = item.unwrap();
            let reg_col = ib
                .batch
                .column_by_name("region")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for row in 0..ib.batch.num_rows() {
                assert_eq!(reg_col.value(row), "us-east");
                seen_offsets.insert(ib.row_offsets.row_offset(row));
            }
            total += ib.batch.num_rows();
        }
        assert_eq!(total, 200);
        assert_eq!(seen_offsets.len(), 200);
    }

    #[tokio::test]
    async fn heterogeneous_two_file_directory_merges_and_projects_tolerantly() {
        use arrow_array::{BooleanArray, Float64Array, Int32Array, LargeStringArray};

        let dir = tempfile::tempdir().unwrap();

        // 0-row file with mismatched types should be skipped as tie-breaker when non-empty files exist.
        let p_empty = dir.path().join("part-00.parquet");
        let empty_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, true),
            Field::new("bogus", DataType::Binary, true),
        ]));
        let empty_batch = RecordBatch::new_empty(Arc::clone(&empty_schema));
        let mut w0 =
            ArrowWriter::try_new(File::create(&p_empty).unwrap(), empty_schema, None).unwrap();
        w0.write(&empty_batch).unwrap();
        w0.close().unwrap();

        // File 1: (id: Int32, name: Utf8, left_only: Boolean)
        let p1 = dir.path().join("part-01.parquet");
        let s1 = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, false),
            Field::new("left_only", DataType::Boolean, false),
        ]));
        let b1 = RecordBatch::try_new(
            Arc::clone(&s1),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["a", "b"])),
                Arc::new(BooleanArray::from(vec![true, false])),
            ],
        )
        .unwrap();
        let mut w1 = ArrowWriter::try_new(File::create(&p1).unwrap(), s1, None).unwrap();
        w1.write(&b1).unwrap();
        w1.close().unwrap();

        // File 2: (id: Int64, name: LargeUtf8, right_only: Float64)
        let p2 = dir.path().join("part-02.parquet");
        let s2 = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::LargeUtf8, false),
            Field::new("right_only", DataType::Float64, false),
        ]));
        let b2 = RecordBatch::try_new(
            Arc::clone(&s2),
            vec![
                Arc::new(Int64Array::from(vec![3])),
                Arc::new(LargeStringArray::from(vec!["c"])),
                Arc::new(Float64Array::from(vec![4.5])),
            ],
        )
        .unwrap();
        let mut w2 = ArrowWriter::try_new(File::create(&p2).unwrap(), s2, None).unwrap();
        w2.write(&b2).unwrap();
        w2.close().unwrap();

        let src = LocalParquetSource::new(dir.path().display().to_string(), dir.path()).unwrap();
        let snap = src.snapshot_meta().await.unwrap();
        let merged = snap.arrow_schema.as_ref().unwrap();
        assert_eq!(merged.fields().len(), 4);
        assert_eq!(
            merged.field_with_name("id").unwrap().data_type(),
            &DataType::Int64
        );
        assert_eq!(
            merged.field_with_name("name").unwrap().data_type(),
            &DataType::Utf8
        );
        assert!(merged.field_with_name("left_only").unwrap().is_nullable());
        assert!(merged.field_with_name("right_only").unwrap().is_nullable());
        assert!(merged.field_with_name("bogus").is_err());

        // Multi-file tolerant projection: right_only exists in part-02 but not part-01 -> succeeds.
        let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.projected_columns = Some(vec!["id".to_owned(), "right_only".to_owned()]);
        let mut rx = src.open_scan(opts).unwrap();
        let mut rows = 0_usize;
        while let Some(res) = rx.recv().await {
            let batch = res.unwrap();
            assert!(batch.column_by_name("id").is_some());
            rows += batch.num_rows();
        }
        assert_eq!(rows, 3);

        // Column absent from all files -> SchemaIncompatible error.
        let mut bad_opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        bad_opts.projected_columns = Some(vec!["id".to_owned(), "missing_everywhere".to_owned()]);
        let mut bad_rx = src.open_scan(bad_opts).unwrap();
        let err = bad_rx.recv().await.unwrap().unwrap_err();
        assert!(matches!(err, LakeDiffError::SchemaIncompatible(_)));

        // Single-file missing column -> SchemaIncompatible error.
        let single_src = LocalParquetSource::new(p1.display().to_string(), &p1).unwrap();
        let mut single_opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        single_opts.projected_columns = Some(vec!["right_only".to_owned()]);
        let mut single_rx = single_src.open_scan(single_opts).unwrap();
        let single_err = single_rx.recv().await.unwrap().unwrap_err();
        assert!(matches!(single_err, LakeDiffError::SchemaIncompatible(_)));
    }

    #[tokio::test]
    async fn int96_parquet_file_coerces_to_timestamp_microsecond() {
        use arrow_array::TimestampMicrosecondArray;
        use arrow_schema::TimeUnit;
        use parquet::data_type::{Int96, Int96Type};
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy_int96.parquet");

        let message_type = "message m { REQUIRED INT96 ts; }";
        let pq_schema = Arc::new(parse_message_type(message_type).unwrap());
        let file = File::create(&path).unwrap();
        let mut writer = SerializedFileWriter::new(file, pq_schema, Default::default()).unwrap();
        let mut rg_writer = writer.next_row_group().unwrap();
        let mut col_writer = rg_writer.next_column().unwrap().unwrap();

        // Julian day 2440588 is 1970-01-01. Add 400 * 365 days (~year 2370), which overflows i64 ns.
        let days_after_epoch: i64 = 400 * 365;
        let julian_day = u32::try_from(2_440_588_i64 + days_after_epoch).unwrap();
        let mut v = Int96::new();
        v.set_data(0, 0, julian_day);
        col_writer
            .typed::<Int96Type>()
            .write_batch(&[v], None, None)
            .unwrap();
        col_writer.close().unwrap();
        rg_writer.close().unwrap();
        writer.close().unwrap();

        let src = LocalParquetSource::new(path.display().to_string(), &path).unwrap();
        let mut rx = src
            .open_scan(ScanOptions::with_budget(Arc::new(MemoryBudget::default())))
            .unwrap();
        let batch = rx.recv().await.unwrap().unwrap();
        assert!(rx.recv().await.is_none());

        assert_eq!(
            batch.schema().field(0).data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, None)
        );
        let ts_arr = batch
            .column(0)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .unwrap();
        assert_eq!(ts_arr.value(0), days_after_epoch * 86_400_000_000);
    }

    #[tokio::test]
    async fn local_file_identity_exact_key_bounds_and_stripped_footer_cache() {
        let dir = tempfile::tempdir().unwrap();
        let d_east = dir.path().join("region=us%2Deast");
        let d_null = dir.path().join("region=__HIVE_DEFAULT_PARTITION__");
        std::fs::create_dir_all(&d_east).unwrap();
        std::fs::create_dir_all(&d_null).unwrap();

        let p0 = d_east.join("part-0.parquet");
        let p1 = d_null.join("part-1.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        let write_file = |p: &Path, ids: Vec<i64>, vals: Vec<&str>| {
            let b = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(vals)),
                ],
            )
            .unwrap();
            let mut w =
                ArrowWriter::try_new(File::create(p).unwrap(), Arc::clone(&schema), None).unwrap();
            w.write(&b).unwrap();
            w.close().unwrap();
        };
        write_file(&p0, vec![10, 20], vec!["a", "b"]);
        write_file(&p1, vec![30, 40], vec!["c", "d"]);

        let src = LocalParquetSource::new(dir.path().display().to_string(), dir.path()).unwrap();
        let snap = src.snapshot_meta().await.unwrap();
        assert_eq!(snap.total_files, 2);

        // Verify cached_footers stripped PageIndex.
        let cached = src.cached_footers.get().unwrap();
        assert!(cached[0].page_index().is_none());

        // 1. file_identity_metadata (note: `resolve_local_parquet_files` sorts paths lexicographically)
        let idents = src.file_identity_metadata().await.unwrap();
        assert_eq!(idents.len(), 2);
        let idx_east = idents
            .iter()
            .position(|i| i.path.contains("part-0.parquet"))
            .unwrap();
        let idx_null = idents
            .iter()
            .position(|i| i.path.contains("part-1.parquet"))
            .unwrap();
        assert_eq!(
            idents[idx_east].file_size_bytes,
            Some(std::fs::metadata(&p0).unwrap().len())
        );
        assert_eq!(
            idents[idx_east].hive_partitions,
            vec![("region".to_owned(), Some("us-east".to_owned()))]
        );
        assert_eq!(
            idents[idx_null].hive_partitions,
            vec![("region".to_owned(), None)]
        );
        #[cfg(unix)]
        {
            assert!(idents[idx_east].local_dev_ino.is_some());
            assert!(idents[idx_east].mtime_ns.is_some());
        }
        #[cfg(not(unix))]
        {
            assert!(idents[idx_east].local_dev_ino.is_none());
            assert!(idents[idx_east].mtime_ns.is_none());
        }

        // 2. exact_key_bounds (physical + Hive + __HIVE_DEFAULT_PARTITION__)
        let id_bounds = src.exact_key_bounds("id").await.unwrap();
        assert_eq!(id_bounds.len(), 2);
        assert_eq!(id_bounds[idx_east][0].status, StatsStatus::Exact);
        assert_eq!(
            id_bounds[idx_east][0].interval,
            Some(ExactKeyInterval::Int(10, 20))
        );
        assert_eq!(
            id_bounds[idx_null][0].interval,
            Some(ExactKeyInterval::Int(30, 40))
        );

        let reg_bounds = src.exact_key_bounds("region").await.unwrap();
        assert_eq!(reg_bounds.len(), 2);
        assert_eq!(reg_bounds[idx_east][0].status, StatsStatus::Exact);
        assert_eq!(reg_bounds[idx_east][0].null_count, Some(0));
        assert_eq!(
            reg_bounds[idx_east][0].interval,
            Some(ExactKeyInterval::Bytes(
                b"us-east".to_vec(),
                b"us-east".to_vec()
            ))
        );
        assert_eq!(reg_bounds[idx_null][0].null_count, Some(2));
        assert_eq!(reg_bounds[idx_null][0].interval, None);
    }

    #[tokio::test]
    async fn local_open_hashed_scan_path_a_and_path_b_parity_with_skip_zero_rg_and_float_deltas() {
        use crate::traits::ScanPathOverride;
        use arrow_array::Float64Array;

        let dir = tempfile::tempdir().unwrap();
        let d0 = dir.path().join("region=eu");
        let d1 = dir.path().join("region=__HIVE_DEFAULT_PARTITION__");
        std::fs::create_dir_all(&d0).unwrap();
        std::fs::create_dir_all(&d1).unwrap();

        let p0 = d0.join("part-0.parquet");
        let p1 = d1.join("part-1.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, false),
            Field::new("note", DataType::Utf8, false),
        ]));

        // p0 has 4 RGs: RG0 (12 rows, 1 canonical float), RG1 (0 rows), RG2 (10 rows, skipped), RG3 (8 rows, 2 canonical floats)
        let props = parquet::file::properties::WriterProperties::builder()
            .set_max_row_group_row_count(Some(100))
            .build();
        let mut w0 =
            ArrowWriter::try_new(File::create(&p0).unwrap(), Arc::clone(&schema), Some(props))
                .unwrap();
        let write_rg = |w: &mut ArrowWriter<File>, ids: Vec<i64>, scores: Vec<f64>| {
            let notes: Vec<String> = ids.iter().map(|i| format!("n_{i}")).collect();
            let b = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Float64Array::from(scores)),
                    Arc::new(StringArray::from(notes)),
                ],
            )
            .unwrap();
            w.write(&b).unwrap();
            w.flush().unwrap();
        };
        write_rg(
            &mut w0,
            (0..12).collect(),
            vec![
                -0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0,
            ],
        );
        // 0-row RG1
        write_rg(&mut w0, Vec::new(), Vec::new());
        // RG2 (will be skipped by skip_row_groups)
        write_rg(&mut w0, (12..22).collect(), vec![-0.0; 10]);
        // RG3 (active after 0-row and skipped RG)
        write_rg(
            &mut w0,
            (22..30).collect(),
            vec![f64::NAN, -0.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
        );
        w0.close().unwrap();

        // p1 has 1 RG of 5 rows with 1 canonical float
        let mut w1 =
            ArrowWriter::try_new(File::create(&p1).unwrap(), Arc::clone(&schema), None).unwrap();
        write_rg(
            &mut w1,
            (100..105).collect(),
            vec![1.0, -0.0, 2.0, 3.0, 4.0],
        );
        w1.close().unwrap();

        let src = LocalParquetSource::new(dir.path().display().to_string(), dir.path()).unwrap();
        let snap = src.snapshot_meta().await.unwrap();
        let p0_idx = u32::try_from(
            snap.files
                .iter()
                .position(|f| f.path.ends_with("part-0.parquet"))
                .unwrap(),
        )
        .unwrap();
        let fp = src.scan_footprint(None).await.unwrap();
        assert!(fp.est_row_bytes >= 16);
        assert!(fp.max_rg_proj_data_bytes > 0);
        assert!(fp.max_col_proj_bytes > 0);

        let p0_rgs = snap.files[p0_idx as usize].num_row_groups;
        let skipped_rg = p0_rgs - 2; // skip the 10-row RG before the final 8-row RG

        let plan = Arc::new(CompiledHashPlan::for_snapshot(
            &["id".to_owned()],
            &["score".to_owned(), "note".to_owned(), "region".to_owned()],
        ));

        let run_mode = |force_path: ScanPathOverride, max_win: Option<usize>| {
            let src = src.clone();
            let plan = Arc::clone(&plan);
            async move {
                let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
                opts.projected_columns = Some(vec![
                    "id".to_owned(),
                    "score".to_owned(),
                    "note".to_owned(),
                    "region".to_owned(),
                ]);
                opts.skip_row_groups
                    .entry(p0_idx)
                    .or_default()
                    .insert(skipped_rg);
                opts.force_path = force_path;
                opts.max_window_rows = max_win;

                let mut rx = src.open_hashed_scan(opts, plan).unwrap();
                let mut all_records = Vec::new();
                let mut total_canon = 0_u64;
                while let Some(item) = rx.recv().await {
                    let chunk = item.unwrap();
                    total_canon += chunk.canonicalized_float_count;
                    all_records.extend(chunk.records);
                }
                all_records.sort_by_key(|r| (r.loc.file_idx, r.loc.row_offset));
                (all_records, total_canon)
            }
        };

        let (rec_a, canon_a) = run_mode(ScanPathOverride::ForceNormal, None).await;
        let (rec_b, canon_b) = run_mode(ScanPathOverride::ForceOneCol, Some(5)).await;

        assert_eq!(rec_a.len(), 25); // 12 + 8 + 5
        assert_eq!(rec_a, rec_b);
        // 1 (RG0) + 2 (RG3) + 1 (p1) = 4; skipped RG's 10 -0.0s were skipped!
        assert_eq!(canon_a, 4);
        assert_eq!(canon_b, 4);
        // Verify row offsets accumulated across 0-row/skipped RGs:
        let p0_offsets: Vec<u32> = rec_b
            .iter()
            .filter(|r| r.loc.file_idx == p0_idx)
            .map(|r| r.loc.row_offset)
            .collect();
        let mut expected_p0: Vec<u32> = (0..12).collect();
        expected_p0.extend(22..30);
        assert_eq!(p0_offsets, expected_p0);
    }

    #[tokio::test]
    async fn local_row_group_chunk_hashes_deterministic_and_quirks_not_prunable() {
        let dir = tempfile::tempdir().unwrap();
        let p_a = dir.path().join("a.parquet");
        let p_b = dir.path().join("b.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["x", "y", "z"])),
            ],
        )
        .unwrap();
        let mut w = ArrowWriter::try_new(File::create(&p_a).unwrap(), schema, None).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
        std::fs::copy(&p_a, &p_b).unwrap();

        let src_a = LocalParquetSource::new(p_a.display().to_string(), &p_a).unwrap();
        let src_b = LocalParquetSource::new(p_b.display().to_string(), &p_b).unwrap();
        let cols = vec!["id".to_owned(), "val".to_owned()];

        let out_a = src_a.row_group_chunk_hashes(0, &[0], &cols).await.unwrap();
        let out_b = src_b.row_group_chunk_hashes(0, &[0], &cols).await.unwrap();
        assert_eq!(out_a.len(), 1);
        match (&out_a[0], &out_b[0]) {
            (
                ChunkHashOutcome::Hashed {
                    descriptor: d_a,
                    xxh3_128: h_a,
                    ..
                },
                ChunkHashOutcome::Hashed {
                    descriptor: d_b,
                    xxh3_128: h_b,
                    ..
                },
            ) => {
                assert_eq!(d_a, d_b);
                assert_eq!(h_a, h_b);
                assert_eq!(d_a.leaves.len(), 2);
            }
            other => panic!("expected Hashed outcomes, got {other:?}"),
        }

        // Out-of-bounds RG and missing aligned column return NotPrunable without aborting.
        let oob = src_a.row_group_chunk_hashes(0, &[99], &cols).await.unwrap();
        assert!(matches!(
            oob[0],
            ChunkHashOutcome::NotPrunable { rg_idx: 99, .. }
        ));
        let missing = src_a
            .row_group_chunk_hashes(0, &[0], &["id".to_owned(), "absent".to_owned()])
            .await
            .unwrap();
        assert!(matches!(
            missing[0],
            ChunkHashOutcome::NotPrunable { rg_idx: 0, .. }
        ));

        // Corrupt/quirky column chunk metadata (dict_offset = 0) yields NotPrunable cleanly.
        use parquet::file::metadata::{ColumnChunkMetaData, FileMetaData, RowGroupMetaData};
        use parquet::schema::types::{ColumnDescriptor, ColumnPath, Type as ParquetType};
        let f_id = Arc::new(
            ParquetType::primitive_type_builder("id", parquet::basic::Type::INT64)
                .with_repetition(parquet::basic::Repetition::REQUIRED)
                .build()
                .unwrap(),
        );
        let pq_root = Arc::new(
            ParquetType::group_type_builder("m")
                .with_fields(vec![Arc::clone(&f_id)])
                .build()
                .unwrap(),
        );
        let descr = Arc::new(SchemaDescriptor::new(pq_root));
        let quirky_col = ColumnChunkMetaData::builder(Arc::new(ColumnDescriptor::new(
            f_id,
            0,
            0,
            ColumnPath::from("id"),
        )))
        .set_dictionary_page_offset(Some(0))
        .set_data_page_offset(4)
        .set_total_compressed_size(16)
        .build()
        .unwrap();
        let rg = RowGroupMetaData::builder(descr.clone())
            .set_num_rows(3)
            .set_column_metadata(vec![quirky_col])
            .build()
            .unwrap();
        let quirky_meta = Arc::new(ParquetMetaData::new(
            FileMetaData::new(1, 3, None, None, descr, None),
            vec![rg],
        ));
        let _ = src_a.cached_footers.set(vec![quirky_meta]);
        let quirky_out = src_a
            .row_group_chunk_hashes(0, &[0], &["id".to_owned()])
            .await
            .unwrap();
        assert!(matches!(
            quirky_out[0],
            ChunkHashOutcome::NotPrunable { rg_idx: 0, .. }
        ));
    }

    #[tokio::test]
    async fn local_hydrate_columns_cached_parity_wide_page_split() {
        use arrow_array::{Array, BinaryArray};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wide_multi_page.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("blob", DataType::Utf8, false),
            Field::new("raw", DataType::Binary, false),
        ]));
        let n = 40_usize;
        let ids: Vec<i64> = (0..n as i64).collect();
        let blobs: Vec<String> = (0..n)
            .map(|i| format!("row_{i:02}_") + &"x".repeat(5_000))
            .collect();
        let raws: Vec<Vec<u8>> = (0..n)
            .map(|i| vec![(i as u8).wrapping_mul(7); 256])
            .collect();
        let raw_refs: Vec<&[u8]> = raws.iter().map(Vec::as_slice).collect();

        // Force tiny data pages so multi-row chunks hit page boundaries and exercise 1-row fallback.
        let props = parquet::file::properties::WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_size_limit(8_192)
            .set_data_page_row_count_limit(3)
            .build();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(blobs.clone())),
                Arc::new(arrow_array::BinaryArray::from(raw_refs)),
            ],
        )
        .unwrap();
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let src = LocalParquetSource::new(path.display().to_string(), &path).unwrap();
        let reqs = vec![HydrationRequest {
            file_idx: 0,
            row_offsets: vec![0, 1, 2, 3, 4, 5, 10, 11, 25, 38, 39],
        }];
        let cols = vec!["id".to_owned(), "blob".to_owned(), "raw".to_owned()];
        let budget = MemoryBudget::default();

        let std_hydrated = src
            .hydrate_rows_with_budget(&reqs, &cols, &budget)
            .await
            .unwrap();
        let cached_hydrated = src
            .hydrate_columns_cached(&reqs, &cols, &budget)
            .await
            .unwrap();
        // Second call exercises OnceLock hydration metadata cache.
        let cached_hydrated_2 = src
            .hydrate_columns_cached(&reqs, &cols, &budget)
            .await
            .unwrap();
        assert!(src.cached_hydration_meta[0].get().is_some());

        let flatten = |batches: &[HydratedBatch]| -> Vec<(u32, i64, String, Vec<u8>)> {
            let mut rows = Vec::new();
            for hb in batches {
                assert!(hb.batch.num_rows() <= 16);
                let id_arr = hb
                    .batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let blob_arr = hb
                    .batch
                    .column_by_name("blob")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                let raw_arr = hb
                    .batch
                    .column_by_name("raw")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<BinaryArray>()
                    .unwrap();
                for (i, &row_off) in hb.row_offsets.iter().enumerate().take(hb.batch.num_rows()) {
                    rows.push((
                        row_off,
                        id_arr.value(i),
                        blob_arr.value(i).to_owned(),
                        raw_arr.value(i).to_vec(),
                    ));
                }
            }
            rows
        };

        let f_std = flatten(&std_hydrated);
        let f_cached = flatten(&cached_hydrated);
        let f_cached_2 = flatten(&cached_hydrated_2);
        assert_eq!(f_std.len(), 11);
        assert_eq!(f_std, f_cached);
        assert_eq!(f_cached, f_cached_2);

        // Single-column hydration across multi-page wide column streams batches directly without 1-row retries.
        let one_col = vec!["blob".to_owned()];
        let one_col_cached = src
            .hydrate_columns_cached(&reqs, &one_col, &budget)
            .await
            .unwrap();
        assert!(!one_col_cached.is_empty());
        assert!(
            one_col_cached.len() < 11,
            "expected multi-row page-batched streaming, got {} batches",
            one_col_cached.len()
        );
        let one_col_rows: Vec<(u32, String)> = one_col_cached
            .iter()
            .flat_map(|hb| {
                let arr = hb
                    .batch
                    .column_by_name("blob")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                hb.row_offsets
                    .iter()
                    .enumerate()
                    .map(|(i, &off)| (off, arr.value(i).to_owned()))
                    .collect::<Vec<_>>()
            })
            .collect();
        let expected_blobs: Vec<(u32, String)> = f_std
            .iter()
            .map(|(off, _, b, _)| (*off, b.clone()))
            .collect();
        assert_eq!(one_col_rows, expected_blobs);
    }

    #[tokio::test]
    async fn local_path_b_skips_zero_row_rg_handles_state_exhaustion_and_cancellation() {
        use lakediff_core::StateBudgetGuard;
        use parquet::data_type::Int64Type;
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;

        use crate::traits::ScanPathOverride;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("with_zero_rg.parquet");
        let pq_schema = Arc::new(parse_message_type("message m { REQUIRED INT64 id; }").unwrap());
        let mut writer =
            SerializedFileWriter::new(File::create(&path).unwrap(), pq_schema, Default::default())
                .unwrap();

        // RG0: 3 rows
        {
            let mut rg = writer.next_row_group().unwrap();
            let mut col = rg.next_column().unwrap().unwrap();
            col.typed::<Int64Type>()
                .write_batch(&[10, 20, 30], None, None)
                .unwrap();
            col.close().unwrap();
            rg.close().unwrap();
        }
        // RG1: genuine 0-row RG
        {
            let mut rg = writer.next_row_group().unwrap();
            let col = rg.next_column().unwrap().unwrap();
            col.close().unwrap();
            rg.close().unwrap();
        }
        // RG2: 2 rows
        {
            let mut rg = writer.next_row_group().unwrap();
            let mut col = rg.next_column().unwrap().unwrap();
            col.typed::<Int64Type>()
                .write_batch(&[40, 50], None, None)
                .unwrap();
            col.close().unwrap();
            rg.close().unwrap();
        }
        writer.close().unwrap();

        let src = LocalParquetSource::new(path.display().to_string(), &path).unwrap();
        let snap = src.snapshot_meta().await.unwrap();
        assert_eq!(snap.files[0].num_row_groups, 3);
        assert_eq!(snap.files[0].row_groups[1].num_rows, 0);

        let budget = Arc::new(MemoryBudget::new(1024 * 1024));
        let mut blocker = StateBudgetGuard::new(Arc::clone(&budget));
        assert!(blocker.try_reserve(budget.state_limit()));

        let plan = Arc::new(CompiledHashPlan::for_snapshot(&["id".to_owned()], &[]));
        let mut opts = ScanOptions::with_budget(Arc::clone(&budget));
        opts.force_path = ScanPathOverride::ForceOneCol;
        let mut rx = src.open_hashed_scan(opts, Arc::clone(&plan)).unwrap();
        let mut offsets = Vec::new();
        while let Some(item) = rx.recv().await {
            let chunk = item.unwrap();
            assert_eq!(chunk.canonicalized_float_count, 0);
            offsets.extend(chunk.records.iter().map(|r| r.loc.row_offset));
        }
        offsets.sort_unstable();
        assert_eq!(offsets, vec![0, 1, 2, 3, 4]);
        drop(blocker);

        // Verify Path B early cancellation when receiver drops.
        let mut cancel_opts = ScanOptions::with_budget(budget);
        cancel_opts.force_path = ScanPathOverride::ForceOneCol;
        cancel_opts.max_window_rows = Some(1);
        let rx_cancel = src.open_hashed_scan(cancel_opts, plan).unwrap();
        drop(rx_cancel);
    }

    #[tokio::test]
    async fn local_snapshot_meta_populates_kv_metadata_and_max_page_bytes() {
        use parquet::file::metadata::KeyValue;
        use parquet::file::properties::WriterProperties;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kv_and_pages.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("note", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![1, 2, 3])),
                Arc::new(arrow_array::StringArray::from(vec![
                    "short",
                    "a slightly longer string payload",
                    "another payload",
                ])),
            ],
        )
        .unwrap();

        let props = WriterProperties::builder()
            .set_key_value_metadata(Some(vec![
                KeyValue::new("custom.source".to_owned(), Some("unit_test".to_owned())),
                KeyValue::new("pandas".to_owned(), Some("{\"index\":[]}".to_owned())),
            ]))
            .build();
        let file = File::create(&path).unwrap();
        let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let src = LocalParquetSource::new(path.display().to_string(), &path).unwrap();
        let snap = src.snapshot_meta().await.unwrap();
        assert_eq!(
            snap.file_kv_metadata.get("custom.source"),
            Some(&vec!["unit_test".to_owned()])
        );
        assert!(snap.file_kv_metadata.contains_key("pandas"));
        assert!(snap.max_estimated_page_bytes > 0);
        assert_eq!(snap.max_estimated_page_column.as_deref(), Some("note"));
        assert_eq!(
            snap.files[0].max_estimated_page_bytes,
            snap.max_estimated_page_bytes
        );
    }

    fn write_multipage_dict_parquet(path: &Path, ids: &[i64], vals: &[&str], bloom_on_id: bool) {
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        let mut builder = parquet::file::properties::WriterProperties::builder()
            .set_statistics_enabled(parquet::file::properties::EnabledStatistics::Page)
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(5)
            .set_dictionary_enabled(true);
        if bloom_on_id {
            builder = builder.set_column_bloom_filter_enabled("id".into(), true);
        }
        let props = builder.build();
        let file = File::create(path).unwrap();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::Int64Array::from(ids.to_vec())),
                Arc::new(arrow_array::StringArray::from(vals.to_vec())),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    fn load_meta_with_page_index(path: &Path) -> Arc<ParquetMetaData> {
        let file = File::open(path).unwrap();
        let opts = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Required);
        ArrowReaderMetadata::load(&file, opts)
            .unwrap()
            .metadata()
            .clone()
    }

    #[test]
    fn page_skip_identical_and_rejects_one_byte_mutations() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("left.parquet");
        let right_path = dir.path().join("right.parquet");

        let ids: Vec<i64> = (0..30).collect();
        let vals_owned: Vec<String> = (0..30).map(|i| format!("dict_v_{}", i % 3)).collect();
        let vals: Vec<&str> = vals_owned.iter().map(String::as_str).collect();
        write_multipage_dict_parquet(&left_path, &ids, &vals, false);
        std::fs::copy(&left_path, &right_path).unwrap();

        let left_meta = load_meta_with_page_index(&left_path);
        let right_meta = load_meta_with_page_index(&right_path);
        let pairs = [(0_usize, 0_usize), (1_usize, 1_usize)];

        let plan = plan_local_page_skips(
            &left_path,
            &right_path,
            &left_meta,
            &right_meta,
            &pairs,
            true,
            false,
        );
        assert_eq!(plan.summary.rows_skipped, 30);
        assert!(plan.summary.spans_skipped >= 1);
        assert_eq!(plan.summary.fallback_reason, None);

        let obs_plan = plan_local_page_skips(
            &left_path,
            &right_path,
            &left_meta,
            &right_meta,
            &pairs,
            true,
            true,
        );
        assert_eq!(obs_plan.summary.rows_skipped, 0);
        assert!(obs_plan.summary.fallback_reason.is_some());

        let orig_bytes = std::fs::read(&right_path).unwrap();
        let rg_pi = right_meta.page_index_for_row_group(0);
        let val_oi = rg_pi.offset_index(1).unwrap();
        assert!(val_oi.page_locations().len() >= 3);
        let mid_loc = &val_oi.page_locations()[1];
        let payload_byte_idx = usize::try_from(mid_loc.offset).unwrap()
            + usize::try_from(mid_loc.compressed_page_size).unwrap()
            - 1;
        let mut mutated_payload = orig_bytes.clone();
        mutated_payload[payload_byte_idx] ^= 0x01;
        std::fs::write(&right_path, &mutated_payload).unwrap();
        let plan_payload_mut = plan_local_page_skips(
            &left_path,
            &right_path,
            &left_meta,
            &right_meta,
            &pairs,
            true,
            false,
        );
        assert!(plan_payload_mut.summary.rows_skipped < 30);
        assert_eq!(plan_payload_mut.summary.rows_skipped, 20);

        let mut mutated_hdr = orig_bytes.clone();
        let hdr_byte_idx = usize::try_from(mid_loc.offset).unwrap();
        mutated_hdr[hdr_byte_idx] ^= 0x01;
        std::fs::write(&right_path, &mutated_hdr).unwrap();
        let plan_hdr_mut = plan_local_page_skips(
            &left_path,
            &right_path,
            &left_meta,
            &right_meta,
            &pairs,
            true,
            false,
        );
        assert_eq!(plan_hdr_mut.summary.rows_skipped, 20);

        let val_chunk = right_meta.row_group(0).column(1);
        let val_chunk_range =
            safe_column_chunk_byte_range(val_chunk, orig_bytes.len() as u64).unwrap();
        let first_page_off = u64::try_from(val_oi.page_locations()[0].offset).unwrap();
        assert!(val_chunk_range.start < first_page_off);
        let mut mutated_dict = orig_bytes;
        let dict_byte_idx = usize::try_from(val_chunk_range.start).unwrap();
        mutated_dict[dict_byte_idx] ^= 0x01;
        std::fs::write(&right_path, &mutated_dict).unwrap();
        let plan_dict_mut = plan_local_page_skips(
            &left_path,
            &right_path,
            &left_meta,
            &right_meta,
            &pairs,
            true,
            false,
        );
        assert_eq!(plan_dict_mut.summary.rows_skipped, 0);
    }

    #[tokio::test]
    async fn page_skip_row_offset_origin_explicit_preserves_exact_row_locs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("offsets.parquet");
        let ids: Vec<i64> = (100..130).collect();
        let vals_owned: Vec<String> = (0..30).map(|i| format!("v_{i}")).collect();
        let vals: Vec<&str> = vals_owned.iter().map(String::as_str).collect();
        write_multipage_dict_parquet(&path, &ids, &vals, false);

        let src = LocalParquetSource::new(path.display().to_string(), &path).unwrap();
        let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.skip_row_ranges
            .entry(0)
            .or_default()
            .insert(0, vec![std::ops::Range { start: 10, end: 20 }]);

        let mut rx = src.open_indexed_scan(opts).unwrap();
        let mut observed: Vec<(u32, i64)> = Vec::new();
        while let Some(item) = rx.recv().await {
            let ib = item.unwrap();
            assert!(matches!(ib.row_offsets, RowOffsetOrigin::Explicit(_)));
            let id_col = ib
                .batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
                .unwrap();
            for i in 0..ib.batch.num_rows() {
                observed.push((ib.row_offsets.row_offset(i), id_col.value(i)));
            }
        }
        let expected: Vec<(u32, i64)> = (0_u32..10)
            .chain(20_u32..30)
            .map(|off| (off, 100 + i64::from(off)))
            .collect();
        assert_eq!(observed, expected);
    }

    #[test]
    fn bloom_filter_helper_detects_present_and_absent_values() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bloom.parquet");
        let ids: Vec<i64> = vec![10, 20, 30, 42, 99];
        let vals = vec!["a", "b", "c", "d", "e"];
        write_multipage_dict_parquet(&path, &ids, &vals, true);

        let meta = load_meta_with_page_index(&path);
        assert_eq!(
            check_local_rg_bloom_filter(&path, &meta, 0, 0, &42_i64.to_le_bytes()).unwrap(),
            Some(true)
        );
        assert_eq!(
            check_local_rg_bloom_filter(&path, &meta, 0, 0, &123_456_i64.to_le_bytes()).unwrap(),
            Some(false)
        );
        assert_eq!(
            check_local_rg_bloom_filter(&path, &meta, 0, 1, b"a").unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn native_parquet_variant_scan_annotates_and_hashes_identically() {
        use lakediff_core::{
            canonical::is_variant_field,
            hasher::CompiledHashPlan,
            schema::{SchemaAlignOptions, align_schemas},
        };
        use parquet::basic::{LogicalType, Repetition, VariantType};
        use parquet::data_type::ByteArray;
        use parquet::file::properties::WriterProperties;
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::types::Type;

        fn write_native_variant_file(path: &Path, ids: &[i64], metas: &[&[u8]], vals: &[&[u8]]) {
            let pq_schema = Arc::new(
                Type::group_type_builder("schema")
                    .with_fields(vec![
                        Arc::new(
                            Type::primitive_type_builder("id", parquet::basic::Type::INT64)
                                .with_repetition(Repetition::REQUIRED)
                                .build()
                                .unwrap(),
                        ),
                        Arc::new(
                            Type::group_type_builder("doc")
                                .with_repetition(Repetition::OPTIONAL)
                                .with_logical_type(Some(LogicalType::Variant(VariantType {
                                    specification_version: None,
                                })))
                                .with_fields(vec![
                                    Arc::new(
                                        Type::primitive_type_builder(
                                            "metadata",
                                            parquet::basic::Type::BYTE_ARRAY,
                                        )
                                        .with_repetition(Repetition::REQUIRED)
                                        .build()
                                        .unwrap(),
                                    ),
                                    Arc::new(
                                        Type::primitive_type_builder(
                                            "value",
                                            parquet::basic::Type::BYTE_ARRAY,
                                        )
                                        .with_repetition(Repetition::OPTIONAL)
                                        .build()
                                        .unwrap(),
                                    ),
                                ])
                                .build()
                                .unwrap(),
                        ),
                    ])
                    .build()
                    .unwrap(),
            );
            let file = std::fs::File::create(path).unwrap();
            let props = Arc::new(WriterProperties::builder().build());
            let mut writer = SerializedFileWriter::new(file, pq_schema, props).unwrap();
            let mut rg = writer.next_row_group().unwrap();

            {
                let mut col = rg.next_column().unwrap().unwrap();
                col.typed::<parquet::data_type::Int64Type>()
                    .write_batch(ids, None, None)
                    .unwrap();
                col.close().unwrap();
            }
            {
                let mut col = rg.next_column().unwrap().unwrap();
                let def_levels = vec![1i16; ids.len()];
                let ba: Vec<ByteArray> = metas.iter().map(|m| ByteArray::from(*m)).collect();
                col.typed::<parquet::data_type::ByteArrayType>()
                    .write_batch(&ba, Some(&def_levels), None)
                    .unwrap();
                col.close().unwrap();
            }
            {
                let mut col = rg.next_column().unwrap().unwrap();
                let def_levels = vec![2i16; ids.len()];
                let ba: Vec<ByteArray> = vals.iter().map(|v| ByteArray::from(*v)).collect();
                col.typed::<parquet::data_type::ByteArrayType>()
                    .write_batch(&ba, Some(&def_levels), None)
                    .unwrap();
                col.close().unwrap();
            }

            rg.close().unwrap();
            writer.close().unwrap();
        }

        // Metadata dict: ["a", "b"]
        let meta: Vec<u8> = vec![0x01, 2, 0, 1, 2, b'a', b'b'];
        // Object {"a": 1, "b": 2} vs {"b": 2, "a": 1}
        let val_ab: Vec<u8> = vec![
            0x02, // object: 1-byte num_elements, 1-byte field_id, 1-byte offset
            2,    // 2 fields
            0,
            1, // field ids: a, b
            0,
            2,
            4, // offsets
            3 << 2,
            1, // a = 1
            3 << 2,
            2, // b = 2
        ];
        let val_ba: Vec<u8> = vec![
            0x02, // object: 1-byte num_elements, 1-byte field_id, 1-byte offset
            2,    // 2 fields
            1,
            0, // field ids: b, a
            0,
            2,
            4, // offsets
            3 << 2,
            2, // b = 2
            3 << 2,
            1, // a = 1
        ];

        let dir = tempfile::tempdir().unwrap();
        let lp = dir.path().join("var_l.parquet");
        let rp = dir.path().join("var_r.parquet");
        write_native_variant_file(&lp, &[1], &[&meta], &[&val_ab]);
        write_native_variant_file(&rp, &[1], &[&meta], &[&val_ba]);

        let src_l = LocalParquetSource::new(lp.display().to_string(), &lp).unwrap();
        let src_r = LocalParquetSource::new(rp.display().to_string(), &rp).unwrap();

        let mut rx_scan = src_l
            .open_scan(ScanOptions::with_budget(Arc::new(MemoryBudget::default())))
            .unwrap();
        let batch_l = rx_scan.recv().await.unwrap().unwrap();
        let doc_field = batch_l.schema().field_with_name("doc").unwrap().clone();
        assert!(
            is_variant_field(&doc_field),
            "scanned RecordBatch must carry lakediff.logical_type=variant: {doc_field:?}"
        );

        let meta_l = src_l.snapshot_meta().await.unwrap();
        let meta_r = src_r.snapshot_meta().await.unwrap();
        let plan = align_schemas(
            meta_l.arrow_schema.as_deref().unwrap(),
            meta_r.arrow_schema.as_deref().unwrap(),
            &["id".to_owned()],
            &SchemaAlignOptions::default(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap();
        let hash_plan_l = Arc::new(CompiledHashPlan::from_alignment(&plan, true));
        let hash_plan_r = Arc::new(CompiledHashPlan::from_alignment(&plan, false));

        let mut rx_hl = src_l
            .open_hashed_scan(
                ScanOptions::with_budget(Arc::new(MemoryBudget::default())),
                hash_plan_l,
            )
            .unwrap();
        let mut rx_hr = src_r
            .open_hashed_scan(
                ScanOptions::with_budget(Arc::new(MemoryBudget::default())),
                hash_plan_r,
            )
            .unwrap();
        let chunk_l = rx_hl.recv().await.unwrap().unwrap();
        let chunk_r = rx_hr.recv().await.unwrap().unwrap();
        assert_eq!(chunk_l.records[0].val_hash, chunk_r.records[0].val_hash);
    }

    #[tokio::test]
    async fn local_snapshot_mutated_between_meta_and_scan_or_hydrate() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mutated.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        let batch_v1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["a", "b"])),
            ],
        )
        .unwrap();
        let batch_v2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![10, 20, 30])),
                Arc::new(StringArray::from(vec!["x", "y", "z"])),
            ],
        )
        .unwrap();

        let write_file = |p: &Path, batch: &RecordBatch| {
            let f = File::create(p).unwrap();
            let mut w = parquet::arrow::ArrowWriter::try_new(f, Arc::clone(&schema), None).unwrap();
            w.write(batch).unwrap();
            w.close().unwrap();
        };
        write_file(&path, &batch_v1);

        let src = LocalParquetSource::new(path.display().to_string(), &path).unwrap();
        let meta = src.snapshot_meta().await.unwrap();
        assert_eq!(meta.total_rows, 2);

        // Atomically replace the local file with a different payload (new inode + length).
        let staging = dir.path().join("mutated.parquet.tmp");
        write_file(&staging, &batch_v2);
        std::fs::rename(&staging, &path).unwrap();

        let mut rx = src
            .open_scan(ScanOptions::with_budget(Arc::new(MemoryBudget::default())))
            .unwrap();
        let scan_err = rx
            .recv()
            .await
            .expect("scan channel should yield an error")
            .expect_err("scan must fail with SnapshotMutated");
        assert!(
            matches!(scan_err, LakeDiffError::SnapshotMutated(_)),
            "expected SnapshotMutated from open_scan, got: {scan_err:?}"
        );

        let hydrate_err = src
            .hydrate_rows(
                &[HydrationRequest {
                    file_idx: 0,
                    row_offsets: vec![0],
                }],
                &["id".to_owned(), "val".to_owned()],
            )
            .await
            .expect_err("hydrate_rows must fail with SnapshotMutated");
        assert!(
            matches!(hydrate_err, LakeDiffError::SnapshotMutated(_)),
            "expected SnapshotMutated from hydrate_rows, got: {hydrate_err:?}"
        );
    }
}
