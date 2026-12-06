pub mod engine;
pub mod eval;
pub mod schema;
#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests;

use std::fs::File;
use std::future::Future;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, OnceLock};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use delta_kernel::Snapshot;
use delta_kernel::scan::state::ScanFile;
use futures::StreamExt;
use lakediff_core::{LakeDiffError, MemoryBudget, Result, StateBudgetGuard};
use object_store::ObjectStore;
use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
};
use parquet::file::metadata::PageIndexPolicy;
use roaring::RoaringTreemap;
use tokio::runtime::Handle;
use tokio::sync::{OnceCell, Semaphore, mpsc};
use url::Url;

use crate::parquet_remote::{ObjectStoreReader, build_store_from_uri};
use crate::traits::{
    ColumnStatsMeta, FileContentIdentity, FileMeta, HydratedBatch, HydrationRequest, IndexedBatch,
    LakeSource, RowGroupMeta, RowOffsetOrigin, ScanOptions, StatsStatus, StoreKind,
    TableSnapshotMeta, compute_reader_cap,
};
use crate::uri::SourceUri;

use self::engine::LakediffDeltaEngine;
use self::schema::{ColumnMappingResolver, DeltaColumnMappingMode};

const BYTES_PER_ACTIVE_FILE_META: usize = 256;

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

fn open_verified_local_delta_file(
    identity_lock: &OnceLock<LocalFileIdentity>,
    path: &Path,
) -> Result<File> {
    let file = File::open(path)?;
    let id = capture_fd_identity(&file)?;
    if let Some(expected) = identity_lock.get() {
        if *expected != id {
            return Err(LakeDiffError::SnapshotMutated(format!(
                "local Delta Parquet file `{}` changed during diff (expected {:?}, found {:?})",
                path.display(),
                expected,
                id
            )));
        }
    } else {
        let _ = identity_lock.set(id);
        if let Some(expected) = identity_lock.get()
            && *expected != id
        {
            return Err(LakeDiffError::SnapshotMutated(format!(
                "local Delta Parquet file `{}` changed during diff (expected {:?}, found {:?})",
                path.display(),
                expected,
                id
            )));
        }
    }
    Ok(file)
}

#[derive(Clone)]
struct DeltaActiveFile {
    file_idx: u32,
    relative_path: String,
    local_path: Option<PathBuf>,
    object_path: ObjectPath,
    file_size_bytes: u64,
    deleted_positions: Arc<RoaringTreemap>,
    dv_unique_id: Option<String>,
    footer_meta_cache: Arc<OnceCell<Arc<ArrowReaderMetadata>>>,
    local_identity: Arc<OnceLock<LocalFileIdentity>>,
}

/// Native `LakeSource` for Delta Lake tables backed by `delta_kernel 0.31.0`.
#[derive(Clone)]
pub struct DeltaSource {
    uri_display: String,
    store: Arc<dyn ObjectStore>,
    store_kind: Option<StoreKind>,
    is_local: bool,
    version: u64,
    resolver: ColumnMappingResolver,
    active_files: Vec<DeltaActiveFile>,
    _state_guard: Arc<StateBudgetGuard>,
}

impl DeltaSource {
    /// Open a Delta Lake table at `target` and optional `version` (`None` = latest) using the
    /// default [`MemoryBudget`].
    pub async fn open(
        uri_display: String,
        target: &SourceUri,
        version: Option<u64>,
    ) -> Result<Self> {
        let budget = Arc::new(MemoryBudget::default());
        Self::open_with_budget(uri_display, target, version, budget).await
    }

    /// Open a Delta Lake table with explicit [`MemoryBudget`] enforcement for log replay state.
    pub async fn open_with_budget(
        uri_display: String,
        target: &SourceUri,
        version: Option<u64>,
        budget: Arc<MemoryBudget>,
    ) -> Result<Self> {
        let (store, table_root, store_kind, is_local, local_root_path) =
            resolve_store_and_root(target)?;

        let handle = Handle::current();
        let store_for_blocking = Arc::clone(&store);
        let root_for_blocking = table_root.clone();
        let max_state_bytes = budget.state_limit();
        let budget_clone = Arc::clone(&budget);

        let (resolved_version, resolver, raw_files, state_guard) =
            tokio::task::spawn_blocking(move || {
                let engine = LakediffDeltaEngine::new(store_for_blocking, handle);
                let mut builder = Snapshot::builder_for(root_for_blocking.as_str());
                if let Some(v) = version {
                    builder = builder.at_version(v);
                }
                let snapshot = builder.build(&engine).map_err(map_kernel_error)?;
                let resolved_version = snapshot.version();
                let mode = match snapshot.table_properties().column_mapping_mode {
                    Some(delta_kernel::table_features::ColumnMappingMode::Name) => {
                        DeltaColumnMappingMode::Name
                    }
                    Some(delta_kernel::table_features::ColumnMappingMode::Id) => {
                        DeltaColumnMappingMode::Id
                    }
                    Some(delta_kernel::table_features::ColumnMappingMode::None) => {
                        DeltaColumnMappingMode::None
                    }
                    None => {
                        if snapshot.schema().fields().any(|f| {
                            f.get_config_value(
                                &delta_kernel::schema::ColumnMetadataKey::ColumnMappingPhysicalName,
                            )
                            .is_some()
                        }) {
                            DeltaColumnMappingMode::Name
                        } else {
                            DeltaColumnMappingMode::None
                        }
                    }
                };
                let resolver = ColumnMappingResolver::from_kernel_schema(
                    snapshot.schema().as_ref(),
                    mode,
                )
                .map_err(map_kernel_error)?;

                let scan = snapshot.scan_builder().build().map_err(map_kernel_error)?;
                let mut scan_files: Vec<ScanFile> = Vec::new();
                let mut guard = StateBudgetGuard::new(budget_clone);

                let meta_iter = scan.scan_metadata(&engine).map_err(map_kernel_error)?;
                for meta_res in meta_iter {
                    let scan_meta = meta_res.map_err(map_kernel_error)?;
                    let before_len = scan_files.len();
                    scan_files = scan_meta
                        .visit_scan_files(scan_files, collect_scan_file)
                        .map_err(map_kernel_error)?;
                    let added = scan_files.len().saturating_sub(before_len);
                    if added > 0 {
                        let needed = added.saturating_mul(BYTES_PER_ACTIVE_FILE_META);
                        if !guard.try_reserve(needed) {
                            return Err(LakeDiffError::BudgetExceeded(format!(
                                "Delta active file metadata ({} files) exceeds StatePool budget ({} bytes)",
                                scan_files.len(),
                                max_state_bytes
                            )));
                        }
                    }
                }

                let mut active = Vec::with_capacity(scan_files.len());
                for (idx, sf) in scan_files.into_iter().enumerate() {
                    let file_idx = u32::try_from(idx).map_err(|_| {
                        LakeDiffError::InvalidContract("Delta file count exceeds u32".to_owned())
                    })?;
                    let decoded_rel = crate::uri::percent_decode(&sf.path);
                    let rel_path = Path::new(&decoded_rel);
                    if rel_path.is_absolute()
                        || rel_path.components().any(|c| {
                            matches!(
                                c,
                                std::path::Component::ParentDir
                                    | std::path::Component::RootDir
                                    | std::path::Component::Prefix(_)
                            )
                        })
                    {
                        return Err(LakeDiffError::InvalidContract(format!(
                            "unsafe Delta file path `{}` (must be relative without `..` or root prefix)",
                            sf.path
                        )));
                    }

                    let (local_path, object_path) = if let Some(ref root_dir) = local_root_path {
                        let full_local = root_dir.join(rel_path);
                        let obj_str = full_local.to_string_lossy();
                        let trimmed = obj_str.trim_start_matches('/');
                        let obj_path = ObjectPath::parse(trimmed).map_err(|e| {
                            LakeDiffError::External(format!("invalid local object path: {e}"))
                        })?;
                        (Some(full_local), obj_path)
                    } else {
                        let file_url = root_for_blocking.join(&sf.path).map_err(|e| {
                            LakeDiffError::External(format!("invalid Delta file URL `{}`: {e}", sf.path))
                        })?;
                        let obj_path = self::engine::url_to_object_path(&file_url)
                            .map_err(map_kernel_error)?;
                        (None, obj_path)
                    };

                    let (deleted_positions, dv_unique_id) = if sf.dv_info.has_vector() {
                        let dv_id = serde_json::to_string(&sf.dv_info).ok();
                        let row_indexes = sf
                            .dv_info
                            .get_row_indexes(&engine, &root_for_blocking)
                            .map_err(map_kernel_error)?
                            .unwrap_or_default();
                        let mut tm = RoaringTreemap::new();
                        for pos in row_indexes {
                            tm.insert(pos);
                        }
                        (Arc::new(tm), dv_id)
                    } else {
                        (Arc::new(RoaringTreemap::new()), None)
                    };

                    let file_size_bytes = u64::try_from(sf.size).map_err(|_| {
                        LakeDiffError::Parquet(format!(
                            "negative Delta file size {} for `{}`",
                            sf.size, sf.path
                        ))
                    })?;

                    active.push(DeltaActiveFile {
                        file_idx,
                        relative_path: decoded_rel,
                        local_path,
                        object_path,
                        file_size_bytes,
                        deleted_positions,
                        dv_unique_id,
                        footer_meta_cache: Arc::new(OnceCell::new()),
                        local_identity: Arc::new(OnceLock::new()),
                    });
                }

                Ok::<_, LakeDiffError>((resolved_version, resolver, active, guard))
            })
            .await
            .map_err(|e| LakeDiffError::External(format!("Delta metadata task failed: {e}")))??;

        Ok(Self {
            uri_display,
            store,
            store_kind,
            is_local,
            version: resolved_version,
            resolver,
            active_files: raw_files,
            _state_guard: Arc::new(state_guard),
        })
    }

    /// Return the resolved Delta table version.
    #[must_use]
    pub const fn version(&self) -> u64 {
        self.version
    }

    /// Return the logical Arrow schema of the Delta table.
    #[must_use]
    pub fn logical_schema(&self) -> &SchemaRef {
        &self.resolver.logical_schema
    }

    /// Return per-file content identities keyed on `(relative_file_path, dv_unique_id)` for
    /// zero-decode `O(Δ)` file pruning.
    pub fn file_identities(&self) -> Result<Vec<FileContentIdentity>> {
        let mut out = Vec::with_capacity(self.active_files.len());
        for af in &self.active_files {
            let has_dv = !af.deleted_positions.is_empty() || af.dv_unique_id.is_some();
            let (local_dev_ino, mtime_ns) = if self.is_local && !has_dv {
                local_file_stat(af.local_path.as_deref())
            } else {
                (None, None)
            };
            out.push(FileContentIdentity {
                file_idx: af.file_idx,
                path: af.relative_path.clone(),
                file_size_bytes: Some(af.file_size_bytes),
                store_kind: self.store_kind,
                e_tag: af.dv_unique_id.clone(),
                is_strong_md5_etag: false,
                version: af.dv_unique_id.clone(),
                local_dev_ino,
                mtime_ns,
                hive_partitions: Vec::new(),
            });
        }
        Ok(out)
    }

    fn validate_projected_columns(
        &self,
        projected_columns: Option<&[String]>,
    ) -> Result<Vec<String>> {
        let Some(cols) = projected_columns else {
            return Ok(self
                .resolver
                .columns
                .iter()
                .map(|c| c.logical_name.clone())
                .collect());
        };
        for col in cols {
            if self.resolver.physical_name(col).is_none() {
                return Err(LakeDiffError::SchemaIncompatible(format!(
                    "column `{col}` not found in Delta table schema"
                )));
            }
        }
        Ok(cols.to_vec())
    }

    async fn load_footer(&self, af: &DeltaActiveFile) -> Result<Arc<ArrowReaderMetadata>> {
        let store = Arc::clone(&self.store);
        let is_local = self.is_local;
        let local_path = af.local_path.clone();
        let object_path = af.object_path.clone();

        let local_identity = Arc::clone(&af.local_identity);

        let meta_arc = af
            .footer_meta_cache
            .get_or_try_init(|| async move {
                let opts = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Skip);
                if is_local && let Some(path) = local_path {
                    tokio::task::spawn_blocking(move || {
                        let file = open_verified_local_delta_file(&local_identity, &path)?;
                        let meta = ArrowReaderMetadata::load(&file, opts)
                            .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                        Ok::<_, LakeDiffError>(Arc::new(meta))
                    })
                    .await
                    .map_err(|e| LakeDiffError::External(format!("footer task failed: {e}")))?
                } else {
                    let mut reader = ObjectStoreReader::new(store, object_path);
                    let meta = ArrowReaderMetadata::load_async(&mut reader, opts)
                        .await
                        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                    Ok(Arc::new(meta))
                }
            })
            .await?;

        Ok(Arc::clone(meta_arc))
    }
}

fn collect_scan_file(ctx: &mut Vec<ScanFile>, scan_file: ScanFile) {
    ctx.push(scan_file);
}

fn map_kernel_error(err: impl std::fmt::Display) -> LakeDiffError {
    let msg = err.to_string();
    if msg.contains("Unsupported") || msg.contains("unsupported") || msg.contains("feature") {
        LakeDiffError::Unsupported(msg)
    } else if msg.contains("No files in log segment")
        || msg.contains("MissingVersion")
        || msg.contains("not found")
    {
        LakeDiffError::InvalidContract(msg)
    } else {
        LakeDiffError::External(format!("Delta kernel error: {msg}"))
    }
}

#[allow(clippy::type_complexity)]
fn resolve_store_and_root(
    target: &SourceUri,
) -> Result<(
    Arc<dyn ObjectStore>,
    Url,
    Option<StoreKind>,
    bool,
    Option<PathBuf>,
)> {
    match target {
        SourceUri::LocalPath(path) => {
            let canonical = std::fs::canonicalize(path).map_err(|e| LakeDiffError::InvalidUri {
                uri: path.display().to_string(),
                reason: format!("Delta table directory not found: {e}"),
            })?;
            if !canonical.join("_delta_log").is_dir() {
                return Err(LakeDiffError::InvalidUri {
                    uri: path.display().to_string(),
                    reason: "directory does not contain `_delta_log`".to_owned(),
                });
            }
            let url =
                Url::from_directory_path(&canonical).map_err(|()| LakeDiffError::InvalidUri {
                    uri: canonical.display().to_string(),
                    reason: "failed to convert local path to file:// URL".to_owned(),
                })?;
            let store = Arc::new(LocalFileSystem::new()) as Arc<dyn ObjectStore>;
            Ok((store, url, None, true, Some(canonical)))
        }
        SourceUri::S3 { .. }
        | SourceUri::R2 { .. }
        | SourceUri::Gcs { .. }
        | SourceUri::Azure { .. }
        | SourceUri::Http { .. } => {
            let (store, _key, _is_http) = build_store_from_uri(target)?;
            let mut url_str = target.to_string();
            if !url_str.ends_with('/') {
                url_str.push('/');
            }
            let url = Url::parse(&url_str).map_err(|e| LakeDiffError::InvalidUri {
                uri: url_str,
                reason: format!("invalid Delta remote URL: {e}"),
            })?;
            let store_kind = match target {
                SourceUri::S3 { .. } => Some(StoreKind::S3),
                SourceUri::R2 { .. } => Some(StoreKind::R2),
                SourceUri::Gcs { .. } => Some(StoreKind::Gcs),
                SourceUri::Azure { .. } => Some(StoreKind::Azure),
                SourceUri::Http { .. } => Some(StoreKind::Http),
                _ => None,
            };
            Ok((store, url, store_kind, false, None))
        }
        SourceUri::DuckLake { .. } => Err(LakeDiffError::InvalidUri {
            uri: target.to_string(),
            reason: "DuckLake URI cannot be opened as a Delta table".to_owned(),
        }),
    }
}

#[cfg(unix)]
fn local_file_stat(path: Option<&Path>) -> (Option<(u64, u64)>, Option<i128>) {
    use std::os::unix::fs::MetadataExt;
    let Some(p) = path else {
        return (None, None);
    };
    let Ok(meta) = std::fs::metadata(p) else {
        return (None, None);
    };
    let dev_ino = Some((meta.dev(), meta.ino()));
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| i128::try_from(d.as_nanos()).unwrap_or(i128::MAX));
    (dev_ino, mtime_ns)
}

#[cfg(not(unix))]
fn local_file_stat(path: Option<&Path>) -> (Option<(u64, u64)>, Option<i128>) {
    let _ = path;
    (None, None)
}

impl LakeSource for DeltaSource {
    fn uri_display(&self) -> &str {
        &self.uri_display
    }

    fn snapshot_meta(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
        Box::pin(async move {
            let mut files_meta = Vec::with_capacity(self.active_files.len());
            let mut total_rows = 0_u64;
            let mut max_rg_uncompressed_bytes = 0_u64;
            let mut total_uncompressed = 0_u64;

            for af in &self.active_files {
                let arrow_meta = self.load_footer(af).await?;
                let pq_meta = arrow_meta.metadata();
                let mut file_active_rows = 0_u64;
                let mut rg_metas = Vec::with_capacity(pq_meta.num_row_groups());
                let mut rg_start_row = 0_u64;
                let has_dv = !af.deleted_positions.is_empty();

                for (rg_idx, rg) in pq_meta.row_groups().iter().enumerate() {
                    let raw_rows = u64::try_from(rg.num_rows()).map_err(|_| {
                        LakeDiffError::Parquet(format!(
                            "negative row group row count {} in `{}`",
                            rg.num_rows(),
                            af.relative_path
                        ))
                    })?;
                    let rg_end = rg_start_row.saturating_add(raw_rows);
                    let deleted_in_rg = if has_dv {
                        af.deleted_positions
                            .iter()
                            .filter(|&p| p >= rg_start_row && p < rg_end)
                            .count() as u64
                    } else {
                        0
                    };
                    let active_rg_rows = raw_rows.saturating_sub(deleted_in_rg);
                    file_active_rows = file_active_rows.saturating_add(active_rg_rows);

                    let total_byte_size = u64::try_from(rg.total_byte_size()).map_err(|_| {
                        LakeDiffError::Parquet(format!(
                            "negative row group byte size {} in `{}`",
                            rg.total_byte_size(),
                            af.relative_path
                        ))
                    })?;
                    let compressed_size = u64::try_from(rg.compressed_size()).map_err(|_| {
                        LakeDiffError::Parquet(format!(
                            "negative row group compressed size {} in `{}`",
                            rg.compressed_size(),
                            af.relative_path
                        ))
                    })?;
                    max_rg_uncompressed_bytes = max_rg_uncompressed_bytes.max(total_byte_size);
                    total_uncompressed = total_uncompressed.saturating_add(total_byte_size);

                    let col_metas: Vec<ColumnStatsMeta> = self
                        .resolver
                        .columns
                        .iter()
                        .map(|mc| ColumnStatsMeta {
                            name: mc.logical_name.clone(),
                            arrow_type: format!("{:?}", mc.arrow_field.data_type()),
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
                            compressed_bytes: 0,
                        })
                        .collect();

                    rg_metas.push(RowGroupMeta {
                        index: rg_idx,
                        num_rows: active_rg_rows,
                        total_byte_size,
                        compressed_size,
                        columns: col_metas,
                    });
                    rg_start_row = rg_end;
                }

                total_rows = total_rows.saturating_add(file_active_rows);
                files_meta.push(FileMeta {
                    path: af.relative_path.clone(),
                    num_rows: file_active_rows,
                    num_row_groups: rg_metas.len(),
                    file_size_bytes: Some(af.file_size_bytes),
                    row_groups: rg_metas,
                    max_estimated_page_bytes: 0,
                    max_estimated_page_column: None,
                });
            }

            let schema_fields = self
                .resolver
                .logical_schema
                .fields()
                .iter()
                .map(|f| (f.name().clone(), format!("{:?}", f.data_type())))
                .collect();
            let est_row_bytes =
                usize::try_from(total_uncompressed / total_rows.max(1)).unwrap_or(64);

            Ok(TableSnapshotMeta {
                uri: self.uri_display.clone(),
                schema_fields,
                arrow_schema: Some(Arc::clone(&self.resolver.logical_schema)),
                total_rows,
                total_files: files_meta.len(),
                files: files_meta,
                max_rg_uncompressed_bytes,
                est_row_bytes,
                ..Default::default()
            })
        })
    }

    fn open_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>> {
        let mut idx_rx = self.open_indexed_scan(opts)?;
        let (tx, rx) = mpsc::channel(4);
        tokio::spawn(async move {
            while let Some(item) = idx_rx.recv().await {
                let res = item.map(|ib| ib.batch);
                if tx.send(res).await.is_err() {
                    break;
                }
            }
        });
        Ok(rx)
    }

    fn open_indexed_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<IndexedBatch>>> {
        let requested_cols = self.validate_projected_columns(opts.projected_columns.as_deref())?;
        let (tx, rx) = mpsc::channel(8);
        let source = self.clone();

        tokio::spawn(async move {
            let cap = compute_reader_cap(
                &opts.budget,
                0,
                0,
                64,
                opts.scan_budget_bytes,
                opts.max_concurrent_readers,
                opts.reader_concurrency_divisor,
            );
            let sem = Arc::new(Semaphore::new(cap));

            for af in &source.active_files {
                if opts.skip_file_indices.contains(&af.file_idx) {
                    continue;
                }
                if tx.is_closed() {
                    break;
                }

                let Ok(_permit) = sem.acquire().await else {
                    break;
                };
                if let Err(e) =
                    scan_single_delta_file(&source, af, &requested_cols, &opts, &tx).await
                {
                    let _ = tx.send(Err(e)).await;
                    break;
                }
            }
        });

        Ok(rx)
    }

    fn hydrate_rows(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        let requests = requests.to_vec();
        let projected_columns = projected_columns.to_vec();
        Box::pin(async move {
            let cols = self.validate_projected_columns(Some(&projected_columns))?;
            let mut out = Vec::new();

            for req in requests {
                let Some(af) = self.active_files.get(req.file_idx as usize) else {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "hydration file_idx {} out of bounds",
                        req.file_idx
                    )));
                };

                let mut sorted_offsets: Vec<u32> = req
                    .row_offsets
                    .iter()
                    .copied()
                    .filter(|&off| !af.deleted_positions.contains(u64::from(off)))
                    .collect();
                sorted_offsets.sort_unstable();
                sorted_offsets.dedup();
                if sorted_offsets.is_empty() {
                    continue;
                }

                let arrow_meta = self.load_footer(af).await?;
                let pq_meta = arrow_meta.metadata();
                let schema_descr = pq_meta.file_metadata().schema_descr_ptr();
                let (mask, root_indices, target_schema) = self
                    .resolver
                    .build_parquet_projection(&schema_descr, &cols)
                    .map_err(LakeDiffError::SchemaIncompatible)?;

                let mut rg_start = 0_u64;
                for (rg_idx, rg) in pq_meta.row_groups().iter().enumerate() {
                    let rg_rows_u64 = u64::try_from(rg.num_rows()).map_err(|_| {
                        LakeDiffError::Parquet(format!(
                            "negative row group row count {} in `{}`",
                            rg.num_rows(),
                            af.relative_path
                        ))
                    })?;
                    let rg_end = rg_start.saturating_add(rg_rows_u64);
                    let local_offsets: Vec<usize> = sorted_offsets
                        .iter()
                        .copied()
                        .filter_map(|off| {
                            let off64 = u64::from(off);
                            if off64 >= rg_start && off64 < rg_end {
                                usize::try_from(off64 - rg_start).ok()
                            } else {
                                None
                            }
                        })
                        .collect();
                    if local_offsets.is_empty() {
                        rg_start = rg_end;
                        continue;
                    }

                    let rg_rows = usize::try_from(rg_rows_u64).map_err(|_| {
                        LakeDiffError::Parquet(format!(
                            "row group row count {rg_rows_u64} exceeds usize in `{}`",
                            af.relative_path
                        ))
                    })?;
                    let selection = build_keep_offsets_selection(&local_offsets, rg_rows);
                    let mut emitted_offsets = Vec::with_capacity(local_offsets.len());
                    for &l in &local_offsets {
                        let off = u32::try_from(rg_start + l as u64).map_err(|_| {
                            LakeDiffError::Parquet(format!(
                                "row offset {} exceeds u32::MAX in `{}`",
                                rg_start + l as u64,
                                af.relative_path
                            ))
                        })?;
                        emitted_offsets.push(off);
                    }

                    let batches = read_selected_rg_batches(
                        self,
                        af,
                        &arrow_meta,
                        rg_idx,
                        mask.clone(),
                        Some(selection),
                        8192,
                    )
                    .await?;

                    let mut offset_cursor = 0_usize;
                    for raw_batch in batches {
                        let n = raw_batch.num_rows();
                        if n == 0 {
                            continue;
                        }
                        let remapped = self
                            .resolver
                            .remap_batch(
                                raw_batch,
                                &schema_descr,
                                &cols,
                                &root_indices,
                                &target_schema,
                            )
                            .map_err(LakeDiffError::SchemaIncompatible)?;
                        let slice_end = (offset_cursor + n).min(emitted_offsets.len());
                        out.push(HydratedBatch {
                            file_idx: af.file_idx,
                            row_offsets: emitted_offsets[offset_cursor..slice_end].to_vec(),
                            batch: remapped,
                        });
                        offset_cursor = slice_end;
                    }

                    rg_start = rg_end;
                }
            }

            Ok(out)
        })
    }

    fn file_identity_metadata(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<FileContentIdentity>>> + Send + '_>> {
        Box::pin(async move { self.file_identities() })
    }
}

async fn scan_single_delta_file(
    source: &DeltaSource,
    af: &DeltaActiveFile,
    requested_cols: &[String],
    opts: &ScanOptions,
    tx: &mpsc::Sender<Result<IndexedBatch>>,
) -> Result<()> {
    let arrow_meta = source.load_footer(af).await?;
    let pq_meta = arrow_meta.metadata();
    let schema_descr = pq_meta.file_metadata().schema_descr_ptr();
    let (mask, root_indices, target_schema) = source
        .resolver
        .build_parquet_projection(&schema_descr, requested_cols)
        .map_err(LakeDiffError::SchemaIncompatible)?;

    let skip_rgs = opts.skip_row_groups.get(&af.file_idx);
    let skip_ranges_by_rg = opts.skip_row_ranges.get(&af.file_idx);
    let has_dv = !af.deleted_positions.is_empty();

    let mut rg_start = 0_u64;
    for (rg_idx, rg) in pq_meta.row_groups().iter().enumerate() {
        let rg_rows_u64 = u64::try_from(rg.num_rows()).map_err(|_| {
            LakeDiffError::Parquet(format!(
                "negative row group row count {} in `{}`",
                rg.num_rows(),
                af.relative_path
            ))
        })?;
        let rg_end = rg_start.saturating_add(rg_rows_u64);
        if skip_rgs.is_some_and(|s| s.contains(&rg_idx)) {
            rg_start = rg_end;
            continue;
        }

        let extra_skips = skip_ranges_by_rg.and_then(|m| m.get(&rg_idx));
        let (selection_opt, surviving_offsets) = build_rg_surviving_selection(
            &af.relative_path,
            rg_start,
            rg_rows_u64,
            has_dv.then_some(af.deleted_positions.as_ref()),
            extra_skips.map(Vec::as_slice),
        )?;

        if let Some(ref offsets) = surviving_offsets
            && offsets.is_empty()
        {
            rg_start = rg_end;
            continue;
        }

        let keep_streaming = stream_rg_indexed_batches(
            source,
            af,
            &arrow_meta,
            &schema_descr,
            requested_cols,
            &root_indices,
            &target_schema,
            rg_idx,
            rg_start,
            surviving_offsets,
            mask.clone(),
            selection_opt,
            8192,
            tx,
        )
        .await?;

        if !keep_streaming {
            return Ok(());
        }

        rg_start = rg_end;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_indexed_batch(
    resolver: &ColumnMappingResolver,
    schema_descr: &Arc<parquet::schema::types::SchemaDescriptor>,
    requested_cols: &[String],
    root_indices: &[Option<usize>],
    target_schema: &SchemaRef,
    file_idx: u32,
    relative_path: &str,
    rg_start: u64,
    surviving_offsets: Option<&[u32]>,
    cursor: &mut usize,
    raw_batch: RecordBatch,
) -> Result<Option<IndexedBatch>> {
    let n = raw_batch.num_rows();
    if n == 0 {
        return Ok(None);
    }
    let remapped = resolver
        .remap_batch(
            raw_batch,
            schema_descr,
            requested_cols,
            root_indices,
            target_schema,
        )
        .map_err(LakeDiffError::SchemaIncompatible)?;

    let row_offsets = if let Some(offsets) = surviving_offsets {
        let end = (*cursor + n).min(offsets.len());
        let slice = offsets[*cursor..end].to_vec();
        *cursor = end;
        RowOffsetOrigin::Explicit(slice)
    } else {
        let abs_start = rg_start + *cursor as u64;
        let start = u32::try_from(abs_start).map_err(|_| {
            LakeDiffError::Parquet(format!(
                "row offset {abs_start} exceeds u32::MAX in `{relative_path}`"
            ))
        })?;
        *cursor += n;
        RowOffsetOrigin::Contiguous(start)
    };

    Ok(Some(IndexedBatch {
        file_idx,
        batch: remapped,
        row_offsets,
    }))
}

#[allow(clippy::too_many_arguments)]
async fn stream_rg_indexed_batches(
    source: &DeltaSource,
    af: &DeltaActiveFile,
    arrow_meta: &Arc<ArrowReaderMetadata>,
    schema_descr: &Arc<parquet::schema::types::SchemaDescriptor>,
    requested_cols: &[String],
    root_indices: &[Option<usize>],
    target_schema: &SchemaRef,
    rg_idx: usize,
    rg_start: u64,
    surviving_offsets: Option<Vec<u32>>,
    mask: parquet::arrow::ProjectionMask,
    selection: Option<RowSelection>,
    batch_size: usize,
    tx: &mpsc::Sender<Result<IndexedBatch>>,
) -> Result<bool> {
    if source.is_local
        && let Some(ref path) = af.local_path
    {
        let path = path.clone();
        let meta = Arc::clone(arrow_meta);
        let local_identity = Arc::clone(&af.local_identity);
        let resolver = source.resolver.clone();
        let schema_descr = Arc::clone(schema_descr);
        let requested_cols = requested_cols.to_vec();
        let root_indices = root_indices.to_vec();
        let target_schema = Arc::clone(target_schema);
        let file_idx = af.file_idx;
        let relative_path = af.relative_path.clone();
        let tx = tx.clone();

        return tokio::task::spawn_blocking(move || {
            let file = open_verified_local_delta_file(&local_identity, &path)?;
            let mut builder =
                ParquetRecordBatchReaderBuilder::new_with_metadata(file, (*meta).clone())
                    .with_row_groups(vec![rg_idx])
                    .with_projection(mask)
                    .with_batch_size(batch_size);
            if let Some(sel) = selection {
                builder = builder.with_row_selection(sel);
            }
            let reader = builder
                .build()
                .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            let mut cursor = 0_usize;
            for b in reader {
                let raw_batch = b.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                let Some(indexed) = build_indexed_batch(
                    &resolver,
                    &schema_descr,
                    &requested_cols,
                    &root_indices,
                    &target_schema,
                    file_idx,
                    &relative_path,
                    rg_start,
                    surviving_offsets.as_deref(),
                    &mut cursor,
                    raw_batch,
                )?
                else {
                    continue;
                };
                if tx.blocking_send(Ok(indexed)).is_err() {
                    return Ok::<_, LakeDiffError>(false);
                }
            }
            Ok::<_, LakeDiffError>(true)
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("Parquet read task failed: {e}")))?;
    }

    let reader = ObjectStoreReader::new(Arc::clone(&source.store), af.object_path.clone());
    let mut builder =
        ParquetRecordBatchStreamBuilder::new_with_metadata(reader, (**arrow_meta).clone())
            .with_row_groups(vec![rg_idx])
            .with_projection(mask)
            .with_batch_size(batch_size);
    if let Some(sel) = selection {
        builder = builder.with_row_selection(sel);
    }
    let mut stream = builder
        .build()
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    let mut cursor = 0_usize;
    while let Some(item) = stream.next().await {
        let raw_batch = item.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        let Some(indexed) = build_indexed_batch(
            &source.resolver,
            schema_descr,
            requested_cols,
            root_indices,
            target_schema,
            af.file_idx,
            &af.relative_path,
            rg_start,
            surviving_offsets.as_deref(),
            &mut cursor,
            raw_batch,
        )?
        else {
            continue;
        };
        if tx.send(Ok(indexed)).await.is_err() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn build_rg_surviving_selection(
    relative_path: &str,
    rg_start: u64,
    rg_rows: u64,
    dv: Option<&RoaringTreemap>,
    skip_ranges: Option<&[Range<u64>]>,
) -> Result<(Option<RowSelection>, Option<Vec<u32>>)> {
    let has_skips = skip_ranges.is_some_and(|r| !r.is_empty());
    let rg_end = rg_start.saturating_add(rg_rows);
    let has_dv_in_rg = dv.is_some_and(|tm| tm.iter().any(|p| p >= rg_start && p < rg_end));

    if !has_dv_in_rg && !has_skips {
        return Ok((None, None));
    }

    let rg_rows_usize = usize::try_from(rg_rows).map_err(|_| {
        LakeDiffError::Parquet(format!(
            "row group row count {rg_rows} exceeds usize in `{relative_path}`"
        ))
    })?;
    let mut keep = vec![true; rg_rows_usize];
    if let Some(tm) = dv {
        for pos in tm.iter().filter(|&p| p >= rg_start && p < rg_end) {
            if let Ok(local) = usize::try_from(pos - rg_start)
                && local < keep.len()
            {
                keep[local] = false;
            }
        }
    }
    if let Some(ranges) = skip_ranges {
        for r in ranges {
            let s = usize::try_from(r.start.min(rg_rows)).unwrap_or(rg_rows_usize);
            let e = usize::try_from(r.end.min(rg_rows)).unwrap_or(rg_rows_usize);
            for slot in &mut keep[s..e] {
                *slot = false;
            }
        }
    }

    let mut kept_offsets = Vec::new();
    let mut kept_ranges: Vec<Range<usize>> = Vec::new();
    let mut run_start: Option<usize> = None;
    for (i, &is_kept) in keep.iter().enumerate() {
        if is_kept {
            let off = u32::try_from(rg_start + i as u64).map_err(|_| {
                LakeDiffError::Parquet(format!(
                    "row offset {} exceeds u32::MAX in `{relative_path}`",
                    rg_start + i as u64
                ))
            })?;
            kept_offsets.push(off);
            if run_start.is_none() {
                run_start = Some(i);
            }
        } else if let Some(s) = run_start.take() {
            kept_ranges.push(s..i);
        }
    }
    if let Some(s) = run_start {
        kept_ranges.push(s..rg_rows_usize);
    }

    if kept_offsets.is_empty() {
        return Ok((None, Some(Vec::new())));
    }

    let selection = RowSelection::from_consecutive_ranges(kept_ranges.into_iter(), rg_rows_usize);
    Ok((Some(selection), Some(kept_offsets)))
}

fn build_keep_offsets_selection(local_offsets: &[usize], rg_rows: usize) -> RowSelection {
    let mut ranges = Vec::new();
    let mut idx = 0;
    while idx < local_offsets.len() {
        let start = local_offsets[idx];
        let mut end = start + 1;
        while idx + 1 < local_offsets.len() && local_offsets[idx + 1] == end {
            end += 1;
            idx += 1;
        }
        ranges.push(start..end);
        idx += 1;
    }
    RowSelection::from_consecutive_ranges(ranges.into_iter(), rg_rows)
}

async fn read_selected_rg_batches(
    source: &DeltaSource,
    af: &DeltaActiveFile,
    arrow_meta: &Arc<ArrowReaderMetadata>,
    rg_idx: usize,
    mask: parquet::arrow::ProjectionMask,
    selection: Option<RowSelection>,
    batch_size: usize,
) -> Result<Vec<RecordBatch>> {
    if source.is_local
        && let Some(ref path) = af.local_path
    {
        let path = path.clone();
        let meta = Arc::clone(arrow_meta);
        let local_identity = Arc::clone(&af.local_identity);
        return tokio::task::spawn_blocking(move || {
            let file = open_verified_local_delta_file(&local_identity, &path)?;
            let mut builder =
                ParquetRecordBatchReaderBuilder::new_with_metadata(file, (*meta).clone())
                    .with_row_groups(vec![rg_idx])
                    .with_projection(mask)
                    .with_batch_size(batch_size);
            if let Some(sel) = selection {
                builder = builder.with_row_selection(sel);
            }
            let reader = builder
                .build()
                .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            let mut batches = Vec::new();
            for b in reader {
                batches.push(b.map_err(|e| LakeDiffError::Parquet(e.to_string()))?);
            }
            Ok::<_, LakeDiffError>(batches)
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("Parquet read task failed: {e}")))?;
    }

    let reader = ObjectStoreReader::new(Arc::clone(&source.store), af.object_path.clone());
    let mut builder =
        ParquetRecordBatchStreamBuilder::new_with_metadata(reader, (**arrow_meta).clone())
            .with_row_groups(vec![rg_idx])
            .with_projection(mask)
            .with_batch_size(batch_size);
    if let Some(sel) = selection {
        builder = builder.with_row_selection(sel);
    }
    let mut stream = builder
        .build()
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    let mut batches = Vec::new();
    while let Some(item) = stream.next().await {
        batches.push(item.map_err(|e| LakeDiffError::Parquet(e.to_string()))?);
    }
    Ok(batches)
}
