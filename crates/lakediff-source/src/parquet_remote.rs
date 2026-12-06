use std::collections::{BTreeMap, HashSet};
use std::future::Future;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{Field, Schema, SchemaRef};
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use lakediff_core::hasher::{
    ColumnMajorAccumulator, CompiledColumnSource, CompiledHashColumn, CompiledHashPlan,
    ROW_INIT_SEED, fold_u128_to_u64,
};
use lakediff_core::spill::{InFlightRecord, RowLoc};
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use object_store::aws::AmazonS3Builder;
use object_store::azure::MicrosoftAzureBuilder;
use object_store::gcp::GoogleCloudStorageBuilder;
use object_store::http::HttpBuilder;
use object_store::path::Path as ObjectPath;
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, RowSelection};
use parquet::arrow::async_reader::{AsyncFileReader, MetadataSuffixFetch, SpawnedReader};
use parquet::arrow::{ParquetRecordBatchStreamBuilder, ProjectionMask};
use parquet::errors::ParquetError;
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader};
use tokio::runtime::Handle;
use tokio::sync::{OnceCell, Semaphore, mpsc};
use twox_hash::xxhash3_128::Hasher as Xxh3_128;

use crate::parquet_local::check_parquet_magic_bytes;
use crate::row_counts::{row_group_rows, row_group_rows_hint, validate_footer_row_counts};
use crate::traits::{
    ChunkHashOutcome, FileContentIdentity, HashedBatchChunk, HydratedBatch, HydrationRequest,
    INLINED_FILE_IDX_BIT, IndexedBatch, LakeSource, LeafChunkDescriptor, PathBWindowPlan,
    RowGroupChunkDescriptor, RowGroupKeyBounds, RowOffsetOrigin, ScanOptions, StoreKind,
    TableScanFootprint, TableSnapshotMeta, WorkerBatchObserver, build_arrow_reader_schema_hint,
    build_hydration_schema_hint, build_page_index_mask, build_projection_mask_with_strict,
    build_row_group_selection, collect_file_kv_metadata, compute_reader_cap,
    estimate_parquet_scan_footprint, extract_exact_key_bounds_from_metadata, extract_file_meta,
    is_inlined_file_idx, merge_directory_schemas_with_counts, normalize_strong_32hex_md5_etag,
    reserve_path_b_window, safe_column_chunk_byte_range, should_use_one_col_path, strip_page_index,
    verify_non_overlapping_ranges,
};
use crate::uri::{SourceUri, extract_hive_partitions};

/// Async Parquet reader backed by `object_store::ObjectStore` and `ObjectStoreExt`.
#[derive(Clone)]
pub struct ObjectStoreReader {
    store: Arc<dyn ObjectStore>,
    location: ObjectPath,
    file_size: Option<u64>,
    prefetch_hint: Option<usize>,
    e_tag: Option<String>,
    version: Option<String>,
}

impl ObjectStoreReader {
    /// Create a new `ObjectStoreReader` for the given store and object path.
    #[must_use]
    pub fn new(store: Arc<dyn ObjectStore>, location: ObjectPath) -> Self {
        Self {
            store,
            location,
            file_size: None,
            prefetch_hint: None,
            e_tag: None,
            version: None,
        }
    }

    #[must_use]
    pub fn with_file_size(mut self, file_size: Option<u64>) -> Self {
        self.file_size = file_size;
        self
    }

    #[must_use]
    pub fn with_prefetch_hint(mut self, prefetch_hint: Option<usize>) -> Self {
        self.prefetch_hint = prefetch_hint;
        self
    }

    #[must_use]
    pub fn with_version_pin(mut self, e_tag: Option<String>, version: Option<String>) -> Self {
        self.e_tag = e_tag;
        self.version = version;
        self
    }

    fn pinned_get_options(&self) -> GetOptions {
        let mut opts = GetOptions::new();
        opts.if_match.clone_from(&self.e_tag);
        opts.version.clone_from(&self.version);
        opts
    }
}

impl AsyncFileReader for ObjectStoreReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        async move {
            let opts = self
                .pinned_get_options()
                .with_range(Some(GetRange::Bounded(range)));
            let get_result = self
                .store
                .get_opts(&self.location, opts)
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))?;
            get_result
                .bytes()
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))
        }
        .boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
        async move {
            if self.e_tag.is_none() && self.version.is_none() {
                return self
                    .store
                    .get_ranges(&self.location, &ranges)
                    .await
                    .map_err(|e| ParquetError::External(Box::new(e)));
            }
            let futs = ranges.into_iter().map(|range| {
                let opts = self
                    .pinned_get_options()
                    .with_range(Some(GetRange::Bounded(range)));
                let store = Arc::clone(&self.store);
                let location = self.location.clone();
                async move {
                    let get_result = store
                        .get_opts(&location, opts)
                        .await
                        .map_err(|e| ParquetError::External(Box::new(e)))?;
                    get_result
                        .bytes()
                        .await
                        .map_err(|e| ParquetError::External(Box::new(e)))
                }
            });
            futures::future::try_join_all(futs).await
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
        async move {
            let reader = ParquetMetaDataReader::new()
                .with_arrow_reader_options(options)
                .with_prefetch_hint(self.prefetch_hint);
            let metadata = match self.file_size {
                Some(size) => reader.load_and_finish(self, size).await?,
                None => reader.load_via_suffix_and_finish(self).await?,
            };
            Ok(Arc::new(metadata))
        }
        .boxed()
    }
}

impl MetadataSuffixFetch for &mut ObjectStoreReader {
    fn fetch_suffix(&mut self, suffix: usize) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        async move {
            let opts = self
                .pinned_get_options()
                .with_range(Some(GetRange::Suffix(suffix as u64)));
            let get_result = self
                .store
                .get_opts(&self.location, opts)
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))?;
            get_result
                .bytes()
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))
        }
        .boxed()
    }
}

fn map_object_store_error(
    location: &ObjectPath,
    err: &object_store::Error,
    fallback: impl FnOnce() -> LakeDiffError,
) -> LakeDiffError {
    match err {
        object_store::Error::Precondition { .. } | object_store::Error::NotModified { .. } => {
            LakeDiffError::SnapshotMutated(format!(
                "remote Parquet object `{location}` changed during diff: {err}"
            ))
        }
        _ => fallback(),
    }
}

fn map_parquet_error(location: &ObjectPath, err: ParquetError) -> LakeDiffError {
    if let ParquetError::External(ref inner) = err
        && let Some(os_err) = inner.downcast_ref::<object_store::Error>()
        && matches!(
            os_err,
            object_store::Error::Precondition { .. } | object_store::Error::NotModified { .. }
        )
    {
        return LakeDiffError::SnapshotMutated(format!(
            "remote Parquet object `{location}` changed during diff: {os_err}"
        ));
    }
    LakeDiffError::Parquet(format!("{location}: {err}"))
}

#[derive(Debug, Clone)]
struct RemoteObject {
    location: ObjectPath,
    size: Option<u64>,
    e_tag: Option<String>,
    version: Option<String>,
    footer_meta: Arc<OnceCell<Arc<ArrowReaderMetadata>>>,
}

impl RemoteObject {
    fn new(
        location: ObjectPath,
        size: Option<u64>,
        e_tag: Option<String>,
        version: Option<String>,
    ) -> Self {
        Self {
            location,
            size,
            e_tag,
            version,
            footer_meta: Arc::new(OnceCell::new()),
        }
    }
}

/// Cap concurrent remote async Parquet readers dynamically against `ScanPool`
/// (`budget.scan_limit()`) and `budget.max_remote_readers()` using the largest active
/// row-group footprint from Parquet footers.
#[must_use]
pub(crate) fn compute_remote_reader_cap(budget: &MemoryBudget, max_rg_bytes: u64) -> usize {
    let max_readers = budget.max_remote_readers().max(1);
    let scan_limit = budget.scan_limit().max(1) as u64;
    if max_rg_bytes == 0 {
        return max_readers;
    }
    if max_rg_bytes > scan_limit / 2 {
        return 1;
    }
    let by_scan = usize::try_from(scan_limit / max_rg_bytes).unwrap_or(usize::MAX);
    by_scan.min(max_readers).max(1)
}

/// Remote object-store Parquet source (`s3://`, `r2://`, `gs://`, `az://`, `http(s)://`).
#[derive(Clone)]
pub struct RemoteParquetSource {
    uri_display: String,
    store: Arc<dyn ObjectStore>,
    key: String,
    is_http: bool,
    store_kind: StoreKind,
    resolved_objects: Arc<OnceCell<Vec<RemoteObject>>>,
    /// Explicit object keys (manifest-pinned file lists); `None` lists the `key` prefix.
    explicit_keys: Option<Arc<Vec<String>>>,
}

impl RemoteParquetSource {
    /// Construct a `RemoteParquetSource` from a parsed `SourceUri`.
    pub fn from_uri(uri: &SourceUri) -> Result<Self> {
        let (store, key, is_http) = build_store_from_uri(uri)?;
        let store_kind = match uri {
            SourceUri::S3 { .. } => StoreKind::S3,
            SourceUri::R2 { .. } => StoreKind::R2,
            SourceUri::Gcs { .. } => StoreKind::Gcs,
            SourceUri::Azure { .. } => StoreKind::Azure,
            SourceUri::Http { .. } => StoreKind::Http,
            SourceUri::LocalPath(_) | SourceUri::DuckLake { .. } => StoreKind::Custom,
        };
        Ok(Self {
            uri_display: uri.to_string(),
            store,
            key,
            is_http,
            store_kind,
            resolved_objects: Arc::new(OnceCell::new()),
            explicit_keys: None,
        })
    }

    /// Construct a source over an explicit list of objects in ONE bucket/container
    /// (manifest-pinned file sets). Each object is `HEAD`-verified on first use; a missing object
    /// fails closed. No prefix listing happens, so unreferenced objects are never scanned.
    pub fn from_explicit_uris(uri_display: String, uris: &[SourceUri]) -> Result<Self> {
        let Some(first) = uris.first() else {
            return Err(LakeDiffError::InvalidUri {
                uri: uri_display,
                reason: "explicit file list is empty".to_owned(),
            });
        };
        if matches!(first, SourceUri::Http { .. }) {
            return Err(LakeDiffError::Unsupported(
                "explicit file lists are not supported for http(s) URIs".to_owned(),
            ));
        }
        let store_id = |u: &SourceUri| -> Option<String> {
            match u {
                SourceUri::S3 {
                    bucket,
                    endpoint,
                    region,
                    ..
                } => Some(format!("s3|{bucket}|{endpoint:?}|{region:?}")),
                SourceUri::R2 {
                    bucket,
                    account_id,
                    endpoint,
                    ..
                } => Some(format!("r2|{bucket}|{account_id:?}|{endpoint:?}")),
                SourceUri::Gcs { bucket, .. } => Some(format!("gs|{bucket}")),
                SourceUri::Azure { container, .. } => Some(format!("az|{container}")),
                _ => None,
            }
        };
        let base_id = store_id(first).ok_or_else(|| {
            LakeDiffError::Unsupported(
                "explicit remote file lists require s3://, r2://, gs://, or az:// URIs".to_owned(),
            )
        })?;
        let (store, _, _) = build_store_from_uri(first)?;
        let mut keys = Vec::with_capacity(uris.len());
        for u in uris {
            if store_id(u).as_deref() != Some(base_id.as_str()) {
                return Err(LakeDiffError::InvalidUri {
                    uri: u.to_string(),
                    reason: "every file in an explicit remote list must live in the same bucket/container".to_owned(),
                });
            }
            let (_, key, _) = build_store_from_uri(u)?;
            let key = key.trim_matches('/').to_owned();
            if key.is_empty() {
                return Err(LakeDiffError::InvalidUri {
                    uri: u.to_string(),
                    reason: "explicit file entry must name an object, not a bucket root".to_owned(),
                });
            }
            keys.push(key);
        }
        keys.sort();
        if let Some(w) = keys.windows(2).find(|w| w[0] == w[1]) {
            return Err(LakeDiffError::InvalidUri {
                uri: uri_display,
                reason: format!("explicit file list contains `{}` more than once", w[0]),
            });
        }
        let store_kind = match first {
            SourceUri::S3 { .. } => StoreKind::S3,
            SourceUri::R2 { .. } => StoreKind::R2,
            SourceUri::Gcs { .. } => StoreKind::Gcs,
            SourceUri::Azure { .. } => StoreKind::Azure,
            _ => StoreKind::Custom,
        };
        Ok(Self {
            uri_display,
            store,
            key: String::new(),
            is_http: false,
            store_kind,
            resolved_objects: Arc::new(OnceCell::new()),
            explicit_keys: Some(Arc::new(keys)),
        })
    }

    /// Construct a `RemoteParquetSource` from an existing `ObjectStore` (useful for testing).
    #[must_use]
    pub fn with_store(uri_display: String, store: Arc<dyn ObjectStore>, key: String) -> Self {
        Self::with_store_kind(uri_display, store, key, StoreKind::Custom)
    }

    /// Construct a `RemoteParquetSource` with an explicit [`StoreKind`] (for integration tests).
    #[doc(hidden)]
    #[must_use]
    pub fn with_store_kind(
        uri_display: String,
        store: Arc<dyn ObjectStore>,
        key: String,
        store_kind: StoreKind,
    ) -> Self {
        Self {
            uri_display,
            store,
            key,
            is_http: matches!(store_kind, StoreKind::Http),
            store_kind,
            resolved_objects: Arc::new(OnceCell::new()),
            explicit_keys: None,
        }
    }

    async fn resolve_objects(&self) -> Result<&[RemoteObject]> {
        self.resolved_objects
            .get_or_try_init(|| self.resolve_objects_uncached())
            .await
            .map(Vec::as_slice)
    }

    async fn resolve_objects_uncached(&self) -> Result<Vec<RemoteObject>> {
        if let Some(keys) = &self.explicit_keys {
            let mut objects = Vec::with_capacity(keys.len());
            for key in keys.iter() {
                let location = ObjectPath::from(key.as_str());
                let head_meta = self.store.head(&location).await.map_err(|e| {
                    map_object_store_error(&location, &e, || LakeDiffError::InvalidUri {
                        uri: location.to_string(),
                        reason: format!("listed object is missing or unreadable: {e}"),
                    })
                })?;
                objects.push(RemoteObject::new(
                    location,
                    Some(head_meta.size),
                    head_meta.e_tag,
                    head_meta.version,
                ));
            }
            return Ok(objects);
        }
        let trimmed = self.key.trim_matches('/');
        if self.is_http || trimmed.to_ascii_lowercase().ends_with(".parquet") {
            let location = ObjectPath::from(trimmed);
            let head_meta = self.store.head(&location).await.map_err(|e| {
                map_object_store_error(&location, &e, || {
                    LakeDiffError::External(format!(
                        "remote object HEAD failed for `{location}`: {e}"
                    ))
                })
            })?;
            return Ok(vec![RemoteObject::new(
                location,
                Some(head_meta.size),
                head_meta.e_tag,
                head_meta.version,
            )]);
        }

        let prefix = if trimmed.is_empty() {
            None
        } else {
            Some(ObjectPath::from(trimmed))
        };

        let mut objects = Vec::new();
        let mut list_stream = self.store.list(prefix.as_ref());
        while let Some(meta) = list_stream
            .try_next()
            .await
            .map_err(|e| LakeDiffError::External(format!("object list failed: {e}")))?
        {
            let loc_str = meta.location.as_ref();
            let has_ignored_segment = loc_str.split('/').any(|seg| {
                seg.starts_with('.') || seg.starts_with('_') || seg.ends_with("_$folder$")
            });
            if !has_ignored_segment && loc_str.to_ascii_lowercase().ends_with(".parquet") {
                objects.push(RemoteObject::new(
                    meta.location,
                    Some(meta.size),
                    meta.e_tag,
                    meta.version,
                ));
            }
        }

        if objects.is_empty() && !trimmed.is_empty() {
            let location = ObjectPath::from(trimmed);
            if let Ok(meta) = self.store.head(&location).await {
                objects.push(RemoteObject::new(
                    location,
                    Some(meta.size),
                    meta.e_tag,
                    meta.version,
                ));
            }
        }

        objects.sort_by(|a, b| a.location.as_ref().cmp(b.location.as_ref()));

        if objects.is_empty() {
            return Err(LakeDiffError::InvalidUri {
                uri: self.uri_display.clone(),
                reason: "no .parquet objects found at remote location".to_owned(),
            });
        }

        Ok(objects)
    }
    fn compute_channel_cap(&self, opts: &ScanOptions) -> usize {
        if let Some(objs) = self.resolved_objects.get() {
            let mut max_est_reader_bytes = 0_u64;
            let mut max_est_row_bytes = 0_usize;
            for (idx, obj) in objs.iter().enumerate() {
                if let Ok(file_idx) = u32::try_from(idx)
                    && opts.skip_file_indices.contains(&file_idx)
                {
                    continue;
                }
                if let Some(meta) = obj.footer_meta.get() {
                    let (est_reader, est_row) = estimate_parquet_scan_footprint(
                        meta.metadata(),
                        opts.projected_columns.as_deref(),
                    );
                    max_est_reader_bytes = max_est_reader_bytes.max(est_reader);
                    max_est_row_bytes = max_est_row_bytes.max(est_row);
                }
            }
            if max_est_reader_bytes > (opts.budget.scan_limit() as u64) / 2 {
                return 1;
            }
            return opts.budget.wide_row_channel_cap(max_est_row_bytes);
        }
        opts.budget.wide_row_channel_cap(0)
    }
}

impl LakeSource for RemoteParquetSource {
    fn uri_display(&self) -> &str {
        &self.uri_display
    }

    fn snapshot_meta(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
        Box::pin(async move {
            let objects = self.resolve_objects().await?;
            let mut file_metas = Vec::with_capacity(objects.len());
            let mut schemas_with_rows: Vec<(SchemaRef, u64)> = Vec::with_capacity(objects.len());
            let mut total_rows: u64 = 0;
            let mut total_uncompressed_bytes: u64 = 0;
            let mut max_rg_uncompressed_bytes: u64 = 0;
            let mut file_kv_metadata: BTreeMap<String, Vec<String>> = BTreeMap::new();
            let mut max_estimated_page_bytes: u64 = 0;
            let mut max_estimated_page_column: Option<String> = None;

            for obj in objects {
                check_remote_parquet_magic_pinned(&self.store, obj, &self.uri_display).await?;
                let reader = ObjectStoreReader::new(Arc::clone(&self.store), obj.location.clone())
                    .with_file_size(obj.size)
                    .with_version_pin(obj.e_tag.clone(), obj.version.clone());
                let mut spawned = SpawnedReader::new(reader, Handle::current());
                let options =
                    ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
                let arrow_meta = ArrowReaderMetadata::load_async(&mut spawned, options)
                    .await
                    .map_err(|e| map_parquet_error(&obj.location, e))?;
                validate_footer_row_counts(arrow_meta.metadata(), &obj.location)?;
                let stripped = strip_page_index(arrow_meta.metadata());
                let cached_meta =
                    ArrowReaderMetadata::try_new(Arc::new(stripped), ArrowReaderOptions::new())
                        .unwrap_or_else(|_| arrow_meta.clone());
                let _ = obj.footer_meta.set(Arc::new(cached_meta));

                collect_file_kv_metadata(arrow_meta.metadata(), &mut file_kv_metadata);
                let file_meta = extract_file_meta(
                    obj.location.to_string(),
                    obj.size,
                    arrow_meta.metadata(),
                    arrow_meta.schema(),
                )?;
                if file_meta.max_estimated_page_bytes > max_estimated_page_bytes {
                    max_estimated_page_bytes = file_meta.max_estimated_page_bytes;
                    max_estimated_page_column.clone_from(&file_meta.max_estimated_page_column);
                }
                schemas_with_rows.push((Arc::clone(arrow_meta.schema()), file_meta.num_rows));
                for rg in &file_meta.row_groups {
                    max_rg_uncompressed_bytes = max_rg_uncompressed_bytes.max(rg.total_byte_size);
                    total_uncompressed_bytes =
                        total_uncompressed_bytes.saturating_add(rg.total_byte_size);
                }
                total_rows = total_rows.saturating_add(file_meta.num_rows);
                file_metas.push(file_meta);
            }

            let merged_schema = merge_directory_schemas_with_counts(&schemas_with_rows)?;
            let est_row_bytes = total_uncompressed_bytes
                .checked_div(total_rows)
                .map_or(0, |avg| usize::try_from(avg).unwrap_or(64).max(16));

            let schema_fields = merged_schema
                .fields()
                .iter()
                .map(|f| (f.name().clone(), format!("{:?}", f.data_type())))
                .collect();

            Ok(TableSnapshotMeta {
                uri: self.uri_display.clone(),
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
        })
    }

    fn open_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>> {
        let channel_cap = self.compute_channel_cap(&opts);
        let (tx, rx) = mpsc::channel(channel_cap);
        self.spawn_remote_scan(opts, RemoteScanSink::Plain(tx));
        Ok(rx)
    }

    fn open_indexed_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<IndexedBatch>>> {
        let channel_cap = self.compute_channel_cap(&opts);
        let (tx, rx) = mpsc::channel(channel_cap);
        self.spawn_remote_scan(opts, RemoteScanSink::Indexed(tx));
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
        self.hydrate_impl(requests, projected_columns, budget, false)
    }

    fn hydrate_columns_cached(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_impl(requests, projected_columns, budget, true)
    }

    fn scan_footprint(
        &self,
        projected_columns: Option<&[String]>,
    ) -> Pin<Box<dyn Future<Output = Result<TableScanFootprint>> + Send + '_>> {
        let projected = projected_columns.map(<[String]>::to_vec);
        Box::pin(async move {
            let objects = self.resolve_objects().await?;
            let mut metas = Vec::with_capacity(objects.len());
            for obj in objects {
                let meta = load_or_get_footer_meta(&self.store, obj, &self.uri_display).await?;
                metas.push(meta);
            }
            Ok(compute_remote_table_footprint(&metas, projected.as_deref()))
        })
    }

    fn open_hashed_scan(
        &self,
        opts: ScanOptions,
        hash_plan: Arc<CompiledHashPlan>,
    ) -> Result<mpsc::Receiver<Result<HashedBatchChunk>>> {
        let channel_cap = self.compute_channel_cap(&opts);
        let (tx, rx) = mpsc::channel(channel_cap);
        self.spawn_remote_hashed_scan(opts, hash_plan, tx);
        Ok(rx)
    }

    fn file_identity_metadata(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<FileContentIdentity>>> + Send + '_>> {
        Box::pin(async move {
            let objects = self.resolve_objects().await?;
            let trimmed = self.key.trim_matches('/');
            let is_dir_prefix =
                !self.is_http && !trimmed.to_ascii_lowercase().ends_with(".parquet");
            let root_path = Path::new(trimmed);

            let mut out = Vec::with_capacity(objects.len());
            for (idx, obj) in objects.iter().enumerate() {
                let file_idx = u32::try_from(idx).map_err(|_| {
                    LakeDiffError::InvalidContract(
                        "remote object count exceeds u32::MAX".to_owned(),
                    )
                })?;
                let normalized_etag = obj
                    .e_tag
                    .as_deref()
                    .and_then(normalize_strong_32hex_md5_etag);
                let is_strong_md5_etag = normalized_etag.is_some();
                let e_tag = normalized_etag.or_else(|| obj.e_tag.clone());
                let hive_partitions = if is_dir_prefix {
                    extract_hive_partitions(root_path, Path::new(obj.location.as_ref()))
                } else {
                    Vec::new()
                };
                out.push(FileContentIdentity {
                    file_idx,
                    path: obj.location.to_string(),
                    file_size_bytes: obj.size,
                    store_kind: Some(self.store_kind),
                    e_tag,
                    is_strong_md5_etag,
                    version: obj.version.clone(),
                    local_dev_ino: None,
                    mtime_ns: None,
                    hive_partitions,
                });
            }
            Ok(out)
        })
    }

    fn row_group_chunk_hashes(
        &self,
        file_idx: u32,
        rg_indices: &[usize],
        aligned_root_cols: &[String],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<ChunkHashOutcome>>> + Send + '_>> {
        let rg_indices = rg_indices.to_vec();
        let aligned_root_cols = aligned_root_cols.to_vec();
        Box::pin(async move {
            if rg_indices.is_empty() {
                return Ok(Vec::new());
            }
            let objects = self.resolve_objects().await?;
            let idx = usize::try_from(file_idx)
                .map_err(|_| LakeDiffError::InvalidContract("file_idx exceeds usize".to_owned()))?;
            let obj = objects.get(idx).ok_or_else(|| {
                LakeDiffError::InvalidContract(format!(
                    "row_group_chunk_hashes file_idx {file_idx} out of bounds (total files: {})",
                    objects.len()
                ))
            })?;

            let meta = load_or_get_footer_meta(&self.store, obj, &self.uri_display).await?;
            let file_size = match obj.size {
                Some(sz) => sz,
                None => match self.store.head(&obj.location).await {
                    Ok(m) => m.size,
                    Err(_) => {
                        return Ok(rg_indices
                            .iter()
                            .map(|&rg_idx| ChunkHashOutcome::NotPrunable {
                                rg_idx,
                                reason: "remote object size unknown".to_owned(),
                            })
                            .collect());
                    }
                },
            };

            let parquet_meta = meta.metadata();
            let schema_descr = parquet_meta.file_metadata().schema_descr();
            let leaf_cols = schema_descr.columns();

            let mut leaf_indices = Vec::new();
            for root_col in &aligned_root_cols {
                let mut found = false;
                for (col_idx, leaf) in leaf_cols.iter().enumerate() {
                    if leaf.path().parts().first().map(String::as_str) == Some(root_col.as_str()) {
                        leaf_indices.push(col_idx);
                        found = true;
                    }
                }
                if !found {
                    let reason = format!(
                        "aligned root column `{root_col}` missing from `{}`",
                        obj.location
                    );
                    return Ok(rg_indices
                        .iter()
                        .map(|&rg_idx| ChunkHashOutcome::NotPrunable {
                            rg_idx,
                            reason: reason.clone(),
                        })
                        .collect());
                }
            }

            const CHUNK_HASH_SLICE_BYTES: u64 = 4 * 1024 * 1024;
            let mut outcomes = Vec::with_capacity(rg_indices.len());

            for &rg_idx in &rg_indices {
                let Some(rg) = parquet_meta.row_groups().get(rg_idx) else {
                    outcomes.push(ChunkHashOutcome::NotPrunable {
                        rg_idx,
                        reason: format!("row group index {rg_idx} out of bounds"),
                    });
                    continue;
                };
                let Ok(rg_num_rows) = row_group_rows(rg, &obj.location) else {
                    outcomes.push(ChunkHashOutcome::NotPrunable {
                        rg_idx,
                        reason: "negative row group row count".to_owned(),
                    });
                    continue;
                };

                let mut leaves = Vec::with_capacity(leaf_indices.len());
                let mut ranges = Vec::with_capacity(leaf_indices.len());
                let mut quirk_reason: Option<String> = None;

                for &col_idx in &leaf_indices {
                    let col_chunk = rg.column(col_idx);
                    let leaf_descr = schema_descr.column(col_idx);
                    let byte_range = match safe_column_chunk_byte_range(col_chunk, file_size) {
                        Ok(r) => r,
                        Err(reason) => {
                            quirk_reason = Some(reason.to_owned());
                            break;
                        }
                    };
                    let compressed_size = byte_range.end - byte_range.start;
                    ranges.push(byte_range.clone());
                    leaves.push(LeafChunkDescriptor {
                        physical_type: format!("{:?}", leaf_descr.physical_type()),
                        logical_type: format!(
                            "{:?}/{:?}",
                            leaf_descr.logical_type_ref(),
                            leaf_descr.converted_type()
                        ),
                        compression: format!("{:?}", col_chunk.compression()),
                        encodings_bits: col_chunk.encodings_mask().as_i32() as u32,
                        byte_range,
                        compressed_size,
                    });
                }

                if let Some(reason) = quirk_reason {
                    outcomes.push(ChunkHashOutcome::NotPrunable { rg_idx, reason });
                    continue;
                }
                if let Err(reason) = verify_non_overlapping_ranges(&ranges) {
                    outcomes.push(ChunkHashOutcome::NotPrunable {
                        rg_idx,
                        reason: reason.to_owned(),
                    });
                    continue;
                }

                let mut hasher = Xxh3_128::new();
                hasher.write(&rg_num_rows.to_le_bytes());
                hasher.write(&(leaves.len() as u64).to_le_bytes());

                let mut short_read_reason: Option<String> = None;
                for leaf in &leaves {
                    hasher.write(&(leaf.physical_type.len() as u64).to_le_bytes());
                    hasher.write(leaf.physical_type.as_bytes());
                    hasher.write(&(leaf.logical_type.len() as u64).to_le_bytes());
                    hasher.write(leaf.logical_type.as_bytes());
                    hasher.write(&(leaf.compression.len() as u64).to_le_bytes());
                    hasher.write(leaf.compression.as_bytes());
                    hasher.write(&leaf.encodings_bits.to_le_bytes());
                    hasher.write(&leaf.compressed_size.to_le_bytes());

                    let mut pos = leaf.byte_range.start;
                    while pos < leaf.byte_range.end {
                        let slice_end = pos
                            .saturating_add(CHUNK_HASH_SLICE_BYTES)
                            .min(leaf.byte_range.end);
                        let mut get_opts =
                            GetOptions::new().with_range(Some(GetRange::Bounded(pos..slice_end)));
                        get_opts.if_match.clone_from(&obj.e_tag);
                        get_opts.version.clone_from(&obj.version);
                        let bytes = self
                            .store
                            .get_opts(&obj.location, get_opts)
                            .await
                            .map_err(|e| {
                                map_object_store_error(&obj.location, &e, || {
                                    LakeDiffError::External(format!(
                                        "failed to read chunk range {}..{} from `{}`: {e}",
                                        pos, slice_end, obj.location
                                    ))
                                })
                            })?
                            .bytes()
                            .await
                            .map_err(|e| {
                                map_object_store_error(&obj.location, &e, || {
                                    LakeDiffError::External(format!(
                                        "failed to read chunk range {}..{} from `{}`: {e}",
                                        pos, slice_end, obj.location
                                    ))
                                })
                            })?;
                        let expected_len = usize::try_from(slice_end - pos).unwrap_or(0);
                        if bytes.len() != expected_len {
                            short_read_reason = Some(format!(
                                "short remote range read ({} != {expected_len})",
                                bytes.len()
                            ));
                            break;
                        }
                        hasher.write(&bytes);
                        pos = slice_end;
                    }
                    if short_read_reason.is_some() {
                        break;
                    }
                }

                if let Some(reason) = short_read_reason {
                    outcomes.push(ChunkHashOutcome::NotPrunable { rg_idx, reason });
                    continue;
                }

                outcomes.push(ChunkHashOutcome::Hashed {
                    rg_idx,
                    descriptor: RowGroupChunkDescriptor {
                        rg_idx,
                        num_rows: rg_num_rows,
                        leaves,
                    },
                    xxh3_128: hasher.finish_128(),
                });
            }

            Ok(outcomes)
        })
    }

    fn exact_key_bounds(
        &self,
        key_column: &str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<RowGroupKeyBounds>>>> + Send + '_>> {
        let key_col = key_column.to_owned();
        Box::pin(async move {
            let objects = self.resolve_objects().await?;
            let mut out = Vec::with_capacity(objects.len());
            for obj in objects {
                let meta = load_or_get_footer_meta(&self.store, obj, &self.uri_display).await?;
                out.push(extract_exact_key_bounds_from_metadata(
                    meta.metadata(),
                    meta.schema(),
                    &key_col,
                    &obj.location,
                )?);
            }
            Ok(out)
        })
    }
}

impl RemoteParquetSource {
    fn hydrate_impl(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
        one_col_cached: bool,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        let requests = requests.to_vec();
        let projected_columns = projected_columns.to_vec();
        let scan_limit = budget.scan_limit();
        let budget_arc = Arc::new(MemoryBudget::new(budget.total_bytes()));
        Box::pin(async move {
            if requests.is_empty() {
                return Ok(Vec::new());
            }
            let objects = self.resolve_objects().await?;

            let mut grouped: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            for req in requests {
                if is_inlined_file_idx(req.file_idx) {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "hydration file_idx {:#x} carries INLINED_FILE_IDX_BIT for a remote Parquet source",
                        req.file_idx
                    )));
                }
                let idx = usize::try_from(req.file_idx).map_err(|_| {
                    LakeDiffError::InvalidContract("file_idx exceeds usize".to_owned())
                })?;
                if idx >= objects.len() {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "hydration file_idx {} out of bounds (total files: {})",
                        req.file_idx,
                        objects.len()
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
                let mut max_rg_bytes = 0_u64;
                for &file_idx in grouped.keys() {
                    let obj = &objects[file_idx as usize];
                    let meta = load_or_get_footer_meta(&self.store, obj, &self.uri_display).await?;
                    for rg in meta.metadata().row_groups() {
                        let rg_bytes = u64::try_from(rg.compressed_size())
                            .unwrap_or(0)
                            .max(u64::try_from(rg.total_byte_size()).unwrap_or(0));
                        max_rg_bytes = max_rg_bytes.max(rg_bytes);
                    }
                }
                compute_remote_reader_cap(&budget_arc, max_rg_bytes)
            };
            let is_single_file = objects.len() == 1;
            let semaphore = Arc::new(Semaphore::new(max_concurrent));
            let projected = Arc::new(projected_columns);
            let mut handles = Vec::with_capacity(grouped.len());

            for (file_idx, mut offsets) in grouped {
                offsets.sort_unstable();
                offsets.dedup();
                if offsets.is_empty() {
                    continue;
                }
                let obj = objects[file_idx as usize].clone();
                let store = Arc::clone(&self.store);
                let uri_display = self.uri_display.clone();
                let sem = Arc::clone(&semaphore);
                let proj = Arc::clone(&projected);
                let b_clone = Arc::clone(&budget_arc);

                let handle = tokio::spawn(async move {
                    let permit = sem.acquire_owned().await.map_err(|e| {
                        LakeDiffError::External(format!("remote hydration semaphore closed: {e}"))
                    })?;
                    let _permit = permit;
                    if one_col_cached {
                        hydrate_single_remote_object_cached(
                            file_idx,
                            store,
                            obj,
                            &uri_display,
                            is_single_file,
                            &offsets,
                            &proj,
                            &b_clone,
                        )
                        .await
                    } else {
                        hydrate_single_remote_object(
                            file_idx,
                            store,
                            obj,
                            &uri_display,
                            is_single_file,
                            &offsets,
                            &proj,
                            &b_clone,
                            max_concurrent,
                        )
                        .await
                    }
                });
                handles.push(handle);
            }

            let mut out = Vec::new();
            for handle in handles {
                let batches = handle.await.map_err(|e| {
                    LakeDiffError::External(format!("remote hydration task failed: {e}"))
                })??;
                out.extend(batches);
            }

            out.sort_by_key(|b| (b.file_idx, b.row_offsets.first().copied().unwrap_or(0)));
            Ok(out)
        })
    }
}

#[derive(Clone)]
enum RemoteScanSink {
    Plain(mpsc::Sender<Result<RecordBatch>>),
    Indexed(mpsc::Sender<Result<IndexedBatch>>),
}

impl RemoteScanSink {
    fn is_closed(&self) -> bool {
        match self {
            Self::Plain(tx) => tx.is_closed(),
            Self::Indexed(tx) => tx.is_closed(),
        }
    }

    async fn send_batch(&self, file_idx: u32, start_offset: u32, batch: RecordBatch) -> bool {
        match self {
            Self::Plain(tx) => tx.send(Ok(batch)).await.is_ok(),
            Self::Indexed(tx) => tx
                .send(Ok(IndexedBatch {
                    file_idx,
                    batch,
                    row_offsets: RowOffsetOrigin::Contiguous(start_offset),
                }))
                .await
                .is_ok(),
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

struct ActiveRemoteObjects {
    is_single_file: bool,
    active: Vec<(u32, RemoteObject, Arc<ArrowReaderMetadata>)>,
}

impl RemoteParquetSource {
    async fn resolve_active_objects_and_metas(
        &self,
        opts: &ScanOptions,
    ) -> Result<ActiveRemoteObjects> {
        let objects = self.resolve_objects().await?.to_vec();
        let total_objects = objects.len();
        let is_single_file = total_objects == 1;
        let mut uncached_active: Vec<(u32, RemoteObject)> = Vec::with_capacity(total_objects);
        let mut seen_projected: HashSet<String> = HashSet::new();

        for (idx, obj) in objects.into_iter().enumerate() {
            let file_idx = u32::try_from(idx).map_err(|_| {
                LakeDiffError::InvalidContract("remote object count exceeds u32::MAX".to_owned())
            })?;
            if file_idx >= INLINED_FILE_IDX_BIT {
                return Err(LakeDiffError::InvalidContract(
                    "remote object count exceeds INLINED_FILE_IDX_BIT limit".to_owned(),
                ));
            }
            if !opts.skip_file_indices.contains(&file_idx) {
                uncached_active.push((file_idx, obj));
            } else if let Some(ref cols) = opts.projected_columns
                && let Some(meta) = obj.footer_meta.get()
            {
                for f in meta
                    .metadata()
                    .file_metadata()
                    .schema_descr()
                    .root_schema()
                    .get_fields()
                {
                    if cols.iter().any(|c| c == f.name()) {
                        seen_projected.insert(f.name().to_owned());
                    }
                }
            }
        }

        if uncached_active.is_empty() {
            return Ok(ActiveRemoteObjects {
                is_single_file,
                active: Vec::new(),
            });
        }

        let mut all_skipped_cached = true;
        if let Some(objs) = self.resolved_objects.get() {
            for (idx, obj) in objs.iter().enumerate() {
                if let Ok(file_idx) = u32::try_from(idx)
                    && opts.skip_file_indices.contains(&file_idx)
                    && obj.footer_meta.get().is_none()
                {
                    all_skipped_cached = false;
                    break;
                }
            }
        }

        let mut active = Vec::with_capacity(uncached_active.len());
        for (file_idx, obj) in uncached_active {
            let meta = load_or_get_footer_meta(&self.store, &obj, &self.uri_display).await?;
            if let Some(ref cols) = opts.projected_columns {
                let root_fields = meta
                    .metadata()
                    .file_metadata()
                    .schema_descr()
                    .root_schema()
                    .get_fields();
                for col in cols {
                    if root_fields.iter().any(|f| f.name() == col) {
                        seen_projected.insert(col.clone());
                    } else if is_single_file {
                        return Err(LakeDiffError::SchemaIncompatible(format!(
                            "projected column `{col}` not found in {}",
                            obj.location
                        )));
                    }
                }
            }
            active.push((file_idx, obj, meta));
        }

        if let Some(ref cols) = opts.projected_columns
            && !is_single_file
            && (opts.skip_file_indices.is_empty() || all_skipped_cached)
        {
            for col in cols {
                if !seen_projected.contains(col) {
                    return Err(LakeDiffError::SchemaIncompatible(format!(
                        "projected column `{col}` not found in any remote parquet object"
                    )));
                }
            }
        }

        Ok(ActiveRemoteObjects {
            is_single_file,
            active,
        })
    }

    fn spawn_remote_scan(&self, opts: ScanOptions, sink: RemoteScanSink) {
        let this = self.clone();
        tokio::spawn(async move {
            let resolved = match this.resolve_active_objects_and_metas(&opts).await {
                Ok(r) => r,
                Err(err) => {
                    sink.send_err(err).await;
                    return;
                }
            };
            if resolved.active.is_empty() {
                return;
            }

            let mut max_est_reader_bytes = 0_u64;
            for (_, _, meta) in &resolved.active {
                let (est_reader, _) = estimate_parquet_scan_footprint(
                    meta.metadata(),
                    opts.projected_columns.as_deref(),
                );
                max_est_reader_bytes = max_est_reader_bytes.max(est_reader);
            }

            let effective_readers = compute_remote_reader_cap(&opts.budget, max_est_reader_bytes);
            let semaphore = Arc::new(Semaphore::new(effective_readers));
            let mut handles = Vec::with_capacity(resolved.active.len());

            for (file_idx, obj, _) in resolved.active {
                let Ok(permit) = semaphore.clone().acquire_owned().await else {
                    break;
                };
                if sink.is_closed() {
                    break;
                }
                let sink_clone = sink.clone();
                let opts_clone = opts.clone();
                let store = Arc::clone(&this.store);
                let uri_display = this.uri_display.clone();
                let is_single_file = resolved.is_single_file;

                let handle = tokio::spawn(async move {
                    let _permit = permit;
                    if let Err(err) = scan_single_remote_object(
                        file_idx,
                        store,
                        obj,
                        &uri_display,
                        is_single_file,
                        &opts_clone,
                        effective_readers,
                        &sink_clone,
                    )
                    .await
                    {
                        sink_clone.send_err(err).await;
                    }
                });
                handles.push(handle);
            }

            for handle in handles {
                if let Err(err) = handle.await {
                    sink.send_err(LakeDiffError::External(format!(
                        "remote scan task failed: {err}"
                    )))
                    .await;
                    break;
                }
            }
        });
    }

    fn spawn_remote_hashed_scan(
        &self,
        opts: ScanOptions,
        hash_plan: Arc<CompiledHashPlan>,
        tx: mpsc::Sender<Result<HashedBatchChunk>>,
    ) {
        let this = self.clone();
        tokio::spawn(async move {
            let resolved = match this.resolve_active_objects_and_metas(&opts).await {
                Ok(r) => r,
                Err(err) => {
                    let _ = tx.send(Err(err)).await;
                    return;
                }
            };
            if resolved.active.is_empty() || tx.is_closed() {
                return;
            }

            let plan_phys_cols = collect_plan_physical_columns(&hash_plan);
            let footprint_cols: Option<&[String]> = opts
                .projected_columns
                .as_deref()
                .or(Some(plan_phys_cols.as_slice()));
            let metas_only: Vec<Arc<ArrowReaderMetadata>> = resolved
                .active
                .iter()
                .map(|(_, _, m)| Arc::clone(m))
                .collect();
            let fp = compute_remote_table_footprint(&metas_only, footprint_cols);
            let use_one_col = should_use_one_col_path(fp, &opts);

            let eff_scan_limit = opts
                .scan_budget_bytes
                .unwrap_or_else(|| opts.budget.scan_limit())
                .max(1) as u64;
            let has_oversized_chunk = use_one_col
                && resolved.active.iter().any(|(file_idx, _, meta)| {
                    max_active_proj_chunk_compressed_bytes(
                        meta.metadata(),
                        footprint_cols,
                        opts.skip_row_groups.get(file_idx),
                    ) > eff_scan_limit / 2
                });

            let base_readers = opts
                .max_concurrent_readers
                .or_else(|| Some(opts.budget.max_remote_readers()));
            let effective_readers = if has_oversized_chunk {
                1
            } else {
                compute_reader_cap(
                    &opts.budget,
                    fp.max_rg_proj_data_bytes,
                    fp.max_col_proj_bytes,
                    if use_one_col {
                        usize::MAX
                    } else {
                        fp.est_row_bytes
                    },
                    opts.scan_budget_bytes,
                    base_readers,
                    opts.reader_concurrency_divisor.max(1),
                )
            };

            let semaphore = Arc::new(Semaphore::new(effective_readers));
            let mut handles = Vec::with_capacity(resolved.active.len());

            for (file_idx, obj, _) in resolved.active {
                let Ok(permit) = semaphore.clone().acquire_owned().await else {
                    break;
                };
                if tx.is_closed() {
                    break;
                }
                let tx_clone = tx.clone();
                let opts_clone = opts.clone();
                let plan_clone = Arc::clone(&hash_plan);
                let plan_cols_clone = plan_phys_cols.clone();
                let store = Arc::clone(&this.store);
                let uri_display = this.uri_display.clone();
                let is_single_file = resolved.is_single_file;

                let handle = tokio::spawn(async move {
                    let _permit = permit;
                    let res = if use_one_col {
                        hashed_scan_path_b_object(
                            file_idx,
                            store,
                            obj,
                            &uri_display,
                            &opts_clone,
                            plan_clone,
                            &plan_cols_clone,
                            fp.est_row_bytes,
                            eff_scan_limit,
                            effective_readers,
                            &tx_clone,
                        )
                        .await
                    } else {
                        hashed_scan_path_a_object(
                            file_idx,
                            store,
                            obj,
                            &uri_display,
                            is_single_file,
                            &opts_clone,
                            plan_clone,
                            fp.est_row_bytes,
                            effective_readers,
                            &tx_clone,
                        )
                        .await
                    };
                    if let Err(err) = res {
                        let _ = tx_clone.send(Err(err)).await;
                    }
                });
                handles.push(handle);
            }

            for handle in handles {
                if let Err(err) = handle.await {
                    let _ = tx
                        .send(Err(LakeDiffError::External(format!(
                            "remote hashed scan task failed: {err}"
                        ))))
                        .await;
                    break;
                }
            }
        });
    }
}

fn collect_plan_physical_columns(plan: &CompiledHashPlan) -> Vec<String> {
    let mut cols = Vec::new();
    for col in plan.key_columns.iter().chain(&plan.value_columns) {
        if let CompiledColumnSource::Column { source_name, .. } = &col.source
            && !cols.iter().any(|c| c == source_name)
        {
            cols.push(source_name.clone());
        }
    }
    cols
}

fn compute_remote_table_footprint(
    metas: &[Arc<ArrowReaderMetadata>],
    projected_columns: Option<&[String]>,
) -> TableScanFootprint {
    let mut total_rows = 0_u64;
    let mut total_uncompressed = 0_u64;
    let mut total_proj_uncompressed = 0_u64;
    let mut max_rg_proj_data_bytes = 0_u64;
    let mut max_col_proj_bytes = 0_u64;

    for meta in metas {
        let parquet_meta = meta.metadata();
        let schema_descr = parquet_meta.file_metadata().schema_descr();
        let root_fields = schema_descr.root_schema().get_fields();
        let leaf_cols = schema_descr.columns();

        let leaf_to_root: Vec<Option<usize>> = leaf_cols
            .iter()
            .map(|leaf| {
                let root_name = leaf.path().parts().first().map(String::as_str)?;
                let included =
                    projected_columns.is_none_or(|cols| cols.iter().any(|c| c == root_name));
                if included {
                    root_fields.iter().position(|f| f.name() == root_name)
                } else {
                    None
                }
            })
            .collect();

        for rg in parquet_meta.row_groups() {
            let rg_rows = row_group_rows_hint(rg);
            total_rows = total_rows.saturating_add(rg_rows);
            total_uncompressed =
                total_uncompressed.saturating_add(u64::try_from(rg.total_byte_size()).unwrap_or(0));

            let mut rg_proj_uncompressed = 0_u64;
            let mut rg_proj_compressed = 0_u64;
            let mut per_root_uncompressed = vec![0_u64; root_fields.len()];

            for (col_idx, col_chunk) in rg.columns().iter().enumerate() {
                if let Some(Some(root_idx)) = leaf_to_root.get(col_idx).copied() {
                    let u = u64::try_from(col_chunk.uncompressed_size()).unwrap_or(0);
                    let c = u64::try_from(col_chunk.compressed_size()).unwrap_or(0);
                    rg_proj_uncompressed = rg_proj_uncompressed.saturating_add(u);
                    rg_proj_compressed = rg_proj_compressed.saturating_add(c);
                    per_root_uncompressed[root_idx] =
                        per_root_uncompressed[root_idx].saturating_add(u);
                }
            }

            total_proj_uncompressed = total_proj_uncompressed.saturating_add(rg_proj_uncompressed);
            max_rg_proj_data_bytes =
                max_rg_proj_data_bytes.max(rg_proj_uncompressed.saturating_add(rg_proj_compressed));
            for col_u in per_root_uncompressed {
                max_col_proj_bytes = max_col_proj_bytes.max(col_u);
            }
        }
    }

    let row_bytes_total = if projected_columns.is_some() || total_proj_uncompressed > 0 {
        total_proj_uncompressed
    } else {
        total_uncompressed
    };
    let est_row_bytes = if total_rows == 0 || projected_columns.is_some_and(<[String]>::is_empty) {
        0
    } else {
        usize::try_from(row_bytes_total / total_rows)
            .unwrap_or(64)
            .max(16)
    };

    TableScanFootprint {
        est_row_bytes,
        max_rg_proj_data_bytes,
        max_col_proj_bytes,
    }
}

fn max_active_proj_chunk_compressed_bytes(
    parquet_meta: &ParquetMetaData,
    projected_columns: Option<&[String]>,
    skipped_rgs: Option<&HashSet<usize>>,
) -> u64 {
    let schema_descr = parquet_meta.file_metadata().schema_descr();
    let leaf_cols = schema_descr.columns();
    let mut max_compressed = 0_u64;
    for (rg_idx, rg) in parquet_meta.row_groups().iter().enumerate() {
        if row_group_rows_hint(rg) == 0 || skipped_rgs.is_some_and(|s| s.contains(&rg_idx)) {
            continue;
        }
        for (col_idx, col_chunk) in rg.columns().iter().enumerate() {
            let include = match projected_columns {
                None => true,
                Some(cols) => leaf_cols
                    .get(col_idx)
                    .and_then(|c| c.path().parts().first())
                    .is_some_and(|root| cols.iter().any(|p| p == root)),
            };
            if include {
                max_compressed =
                    max_compressed.max(u64::try_from(col_chunk.compressed_size()).unwrap_or(0));
            }
        }
    }
    max_compressed
}

fn apply_schema_hint_with(
    meta: ArrowReaderMetadata,
    projected_columns: Option<&[String]>,
    hint_fn: fn(&ParquetMetaData, &Schema, Option<&[String]>) -> Option<SchemaRef>,
) -> ArrowReaderMetadata {
    let Some(hint) = hint_fn(meta.metadata(), meta.schema(), projected_columns) else {
        return meta;
    };
    ArrowReaderMetadata::try_new(
        Arc::clone(meta.metadata()),
        ArrowReaderOptions::new().with_schema(hint),
    )
    .unwrap_or(meta)
}

fn apply_schema_hint(
    meta: ArrowReaderMetadata,
    projected_columns: Option<&[String]>,
) -> ArrowReaderMetadata {
    apply_schema_hint_with(meta, projected_columns, build_arrow_reader_schema_hint)
}

fn apply_hydration_schema_hint(
    meta: ArrowReaderMetadata,
    projected_columns: Option<&[String]>,
) -> ArrowReaderMetadata {
    apply_schema_hint_with(meta, projected_columns, build_hydration_schema_hint)
}

async fn load_metadata_with_page_index(
    store: &Arc<dyn ObjectStore>,
    obj: &RemoteObject,
    uri_display: &str,
    page_index_cols: &[String],
) -> Result<ArrowReaderMetadata> {
    if page_index_cols.is_empty() {
        let base = load_or_get_footer_meta(store, obj, uri_display).await?;
        return Ok((*base).clone());
    }

    if let Some(base) = obj.footer_meta.get() {
        let mask = build_page_index_mask(
            base.metadata().file_metadata().schema_descr(),
            page_index_cols,
        );
        let reader = ObjectStoreReader::new(Arc::clone(store), obj.location.clone())
            .with_file_size(obj.size)
            .with_version_pin(obj.e_tag.clone(), obj.version.clone());
        let mut spawned = SpawnedReader::new(reader, Handle::current());
        let page_opts = ArrowReaderOptions::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .with_page_index_mask(mask);
        let loaded = ArrowReaderMetadata::load_async(&mut spawned, page_opts)
            .await
            .map_err(|e| map_parquet_error(&obj.location, e))?;
        validate_footer_row_counts(loaded.metadata(), &obj.location)?;
        return Ok(loaded);
    }

    check_remote_parquet_magic_pinned(store, obj, uri_display).await?;
    let reader = ObjectStoreReader::new(Arc::clone(store), obj.location.clone())
        .with_file_size(obj.size)
        .with_version_pin(obj.e_tag.clone(), obj.version.clone());
    let mut spawned = SpawnedReader::new(reader, Handle::current());
    let page_opts = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
    let loaded = ArrowReaderMetadata::load_async(&mut spawned, page_opts)
        .await
        .map_err(|e| map_parquet_error(&obj.location, e))?;
    validate_footer_row_counts(loaded.metadata(), &obj.location)?;
    let stripped = strip_page_index(loaded.metadata());
    if let Ok(cached) = ArrowReaderMetadata::try_new(Arc::new(stripped), ArrowReaderOptions::new())
    {
        let _ = obj.footer_meta.set(Arc::new(cached));
    }
    Ok(loaded)
}

async fn load_or_get_footer_meta(
    store: &Arc<dyn ObjectStore>,
    obj: &RemoteObject,
    uri_display: &str,
) -> Result<Arc<ArrowReaderMetadata>> {
    obj.footer_meta
        .get_or_try_init(|| async {
            check_remote_parquet_magic_pinned(store, obj, uri_display).await?;
            let reader = ObjectStoreReader::new(Arc::clone(store), obj.location.clone())
                .with_file_size(obj.size)
                .with_version_pin(obj.e_tag.clone(), obj.version.clone());
            let mut spawned = SpawnedReader::new(reader, Handle::current());
            let meta = ArrowReaderMetadata::load_async(&mut spawned, ArrowReaderOptions::new())
                .await
                .map_err(|e| map_parquet_error(&obj.location, e))?;
            validate_footer_row_counts(meta.metadata(), &obj.location)?;
            Ok(Arc::new(meta))
        })
        .await
        .map(Arc::clone)
}

async fn check_remote_parquet_magic_pinned(
    store: &Arc<dyn ObjectStore>,
    obj: &RemoteObject,
    uri_display: &str,
) -> Result<()> {
    let mut opts = GetOptions::new().with_range(Some(GetRange::Bounded(0..4)));
    opts.if_match.clone_from(&obj.e_tag);
    opts.version.clone_from(&obj.version);
    let magic = store
        .get_opts(&obj.location, opts)
        .await
        .map_err(|e| {
            map_object_store_error(&obj.location, &e, || {
                LakeDiffError::External(format!("failed to read magic from `{uri_display}`: {e}"))
            })
        })?
        .bytes()
        .await
        .map_err(|e| {
            map_object_store_error(&obj.location, &e, || {
                LakeDiffError::External(format!("failed to read magic from `{uri_display}`: {e}"))
            })
        })?;
    let display_path = PathBuf::from(obj.location.as_ref());
    check_parquet_magic_bytes(&magic, &display_path)
}

pub(crate) async fn check_remote_parquet_magic(
    store: &Arc<dyn ObjectStore>,
    location: &ObjectPath,
    uri_display: &str,
) -> Result<()> {
    let magic = store.get_range(location, 0..4).await.map_err(|e| {
        LakeDiffError::External(format!("failed to read magic from `{uri_display}`: {e}"))
    })?;
    let display_path = PathBuf::from(location.as_ref());
    check_parquet_magic_bytes(&magic, &display_path)
}

#[allow(clippy::too_many_arguments)]
async fn scan_single_remote_object(
    file_idx: u32,
    store: Arc<dyn ObjectStore>,
    obj: RemoteObject,
    uri_display: &str,
    is_single_file: bool,
    opts: &ScanOptions,
    max_readers: usize,
    sink: &RemoteScanSink,
) -> Result<()> {
    let page_or_base =
        load_metadata_with_page_index(&store, &obj, uri_display, &opts.page_index_columns).await?;
    let arrow_meta = apply_schema_hint(page_or_base, opts.projected_columns.as_deref());

    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let projection = build_projection_mask_with_strict(
        schema_descr,
        opts.projected_columns.as_deref(),
        is_single_file,
    )?;

    let (_, est_row_bytes) =
        estimate_parquet_scan_footprint(arrow_meta.metadata(), opts.projected_columns.as_deref());
    let batch_size = opts.budget.adaptive_batch_size(est_row_bytes, max_readers);

    let reader = ObjectStoreReader::new(store, obj.location.clone())
        .with_file_size(obj.size)
        .with_version_pin(obj.e_tag.clone(), obj.version.clone());
    let spawned = SpawnedReader::new(reader, Handle::current());
    let mut stream = ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, arrow_meta)
        .with_projection(projection)
        .with_batch_size(batch_size)
        .build()
        .map_err(|e| map_parquet_error(&obj.location, e))?;

    let mut cur_offset = 0_u32;
    while let Some(batch_res) = stream.next().await {
        let batch = batch_res.map_err(|e| map_parquet_error(&obj.location, e))?;
        let batch_rows = u32::try_from(batch.num_rows()).map_err(|_| {
            LakeDiffError::InvalidContract("batch row count exceeds u32::MAX".to_owned())
        })?;
        let next_offset = cur_offset.checked_add(batch_rows).ok_or_else(|| {
            LakeDiffError::InvalidContract("remote object row offset exceeds u32::MAX".to_owned())
        })?;
        if !sink.send_batch(file_idx, cur_offset, batch).await {
            break;
        }
        cur_offset = next_offset;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn drain_hashed_stream_into_tx(
    stream: &mut parquet::arrow::async_reader::ParquetRecordBatchStream<
        SpawnedReader<ObjectStoreReader>,
    >,
    location: &ObjectPath,
    file_idx: u32,
    start_offset: u32,
    hash_plan: &Arc<CompiledHashPlan>,
    acc: &mut ColumnMajorAccumulator,
    observer: &mut Option<Box<dyn WorkerBatchObserver>>,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<bool> {
    let mut cur_offset = start_offset;
    while let Some(batch_res) = stream.next().await {
        if tx.is_closed() {
            return Ok(false);
        }
        let batch = batch_res.map_err(|e| map_parquet_error(location, e))?;
        let batch_rows = u32::try_from(batch.num_rows()).map_err(|_| {
            LakeDiffError::InvalidContract("batch row count exceeds u32::MAX".to_owned())
        })?;
        let next_offset = cur_offset.checked_add(batch_rows).ok_or_else(|| {
            LakeDiffError::InvalidContract("remote object row offset exceeds u32::MAX".to_owned())
        })?;
        if batch_rows > 0 {
            let plan_clone = Arc::clone(hash_plan);
            let mut moved_acc = std::mem::take(acc);
            let mut moved_obs = observer.take();
            let (ret_acc, ret_obs, res) = tokio::task::spawn_blocking(move || {
                if let Some(obs) = moved_obs.as_mut() {
                    obs.observe_batch(&batch);
                }
                let mut records = Vec::with_capacity(batch.num_rows());
                let res = moved_acc.hash_batch_into_records(
                    &plan_clone,
                    &batch,
                    file_idx,
                    &RowOffsetOrigin::Contiguous(cur_offset),
                    &mut records,
                );
                let canon = moved_acc.take_canonicalized_float_count();
                (
                    moved_acc,
                    moved_obs,
                    res.map(|()| HashedBatchChunk {
                        records,
                        canonicalized_float_count: canon,
                    }),
                )
            })
            .await
            .map_err(|e| LakeDiffError::External(format!("remote hash task failed: {e}")))?;
            *acc = ret_acc;
            *observer = ret_obs;
            let chunk = res?;
            if tx.send(Ok(chunk)).await.is_err() {
                return Ok(false);
            }
        }
        cur_offset = next_offset;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
async fn hashed_scan_path_a_object(
    file_idx: u32,
    store: Arc<dyn ObjectStore>,
    obj: RemoteObject,
    uri_display: &str,
    is_single_file: bool,
    opts: &ScanOptions,
    hash_plan: Arc<CompiledHashPlan>,
    est_row_bytes: usize,
    max_readers: usize,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<()> {
    let page_or_base =
        load_metadata_with_page_index(&store, &obj, uri_display, &opts.page_index_columns).await?;
    let arrow_meta = apply_schema_hint(page_or_base, opts.projected_columns.as_deref());
    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let projection = build_projection_mask_with_strict(
        schema_descr,
        opts.projected_columns.as_deref(),
        is_single_file,
    )?;
    let batch_size =
        opts.budget
            .scan_batch_size(est_row_bytes, max_readers, opts.scan_budget_bytes);

    let mut acc = ColumnMajorAccumulator::default();
    let mut observer = opts.batch_observer.as_ref().map(|f| f.new_worker());
    let skipped_rgs = opts.skip_row_groups.get(&file_idx);

    if skipped_rgs.is_some_and(|s| !s.is_empty()) {
        let mut row_acc = 0_u64;
        for (rg_idx, rg) in arrow_meta.metadata().row_groups().iter().enumerate() {
            let rg_rows = row_group_rows(rg, &obj.location)?;
            let rg_start_offset = u32::try_from(row_acc).map_err(|_| {
                LakeDiffError::InvalidContract(
                    "remote object row offset exceeds u32::MAX".to_owned(),
                )
            })?;
            row_acc = row_acc.saturating_add(rg_rows);
            if rg_rows == 0 || skipped_rgs.is_some_and(|s| s.contains(&rg_idx)) {
                continue;
            }
            if tx.is_closed() {
                break;
            }
            let reader = ObjectStoreReader::new(Arc::clone(&store), obj.location.clone())
                .with_file_size(obj.size)
                .with_version_pin(obj.e_tag.clone(), obj.version.clone());
            let spawned = SpawnedReader::new(reader, Handle::current());
            let mut stream =
                ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, arrow_meta.clone())
                    .with_projection(projection.clone())
                    .with_row_groups(vec![rg_idx])
                    .with_batch_size(batch_size)
                    .build()
                    .map_err(|e| map_parquet_error(&obj.location, e))?;
            if !drain_hashed_stream_into_tx(
                &mut stream,
                &obj.location,
                file_idx,
                rg_start_offset,
                &hash_plan,
                &mut acc,
                &mut observer,
                tx,
            )
            .await?
            {
                break;
            }
        }
    } else {
        let reader = ObjectStoreReader::new(store, obj.location.clone())
            .with_file_size(obj.size)
            .with_version_pin(obj.e_tag.clone(), obj.version.clone());
        let spawned = SpawnedReader::new(reader, Handle::current());
        let mut stream = ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, arrow_meta)
            .with_projection(projection)
            .with_batch_size(batch_size)
            .build()
            .map_err(|e| map_parquet_error(&obj.location, e))?;
        let _ = drain_hashed_stream_into_tx(
            &mut stream,
            &obj.location,
            file_idx,
            0,
            &hash_plan,
            &mut acc,
            &mut observer,
            tx,
        )
        .await?;
    }

    if let Some(obs) = observer {
        obs.finish();
    }
    Ok(())
}

async fn fold_path_b_default_via_blocking(
    target: &mut Vec<u128>,
    canon_count: &mut u64,
    scalar: lakediff_core::hasher::DefaultScalar,
    seed: u128,
) -> Result<()> {
    let mut buf = std::mem::take(target);
    let (returned_buf, added_canon) = tokio::task::spawn_blocking(move || {
        let mut local_canon = 0_u64;
        ColumnMajorAccumulator::fold_default_into(&mut buf, &scalar, seed, &mut local_canon);
        (buf, local_canon)
    })
    .await
    .map_err(|e| LakeDiffError::External(format!("Path B default hash failed: {e}")))?;
    *target = returned_buf;
    *canon_count = canon_count.saturating_add(added_canon);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn fold_path_b_column_into(
    col: &CompiledHashColumn,
    target: &mut Vec<u128>,
    canon_count: &mut u64,
    acc: &mut ColumnMajorAccumulator,
    observer: &mut Option<Box<dyn WorkerBatchObserver>>,
    store: &Arc<dyn ObjectStore>,
    obj: &RemoteObject,
    arrow_meta: &ArrowReaderMetadata,
    rg_idx: usize,
    rg_rows_usize: usize,
    win_start: usize,
    win_end: usize,
    opts: &ScanOptions,
    max_readers: usize,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<bool> {
    let w = win_end - win_start;
    if tx.is_closed() {
        return Ok(false);
    }

    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let root_fields = schema_descr.root_schema().get_fields();

    let (source_name, missing_fallback) = match &col.source {
        CompiledColumnSource::Default(scalar) => {
            fold_path_b_default_via_blocking(
                target,
                canon_count,
                scalar.clone(),
                col.col_ordinal_seed,
            )
            .await?;
            return Ok(true);
        }
        CompiledColumnSource::Column {
            source_name,
            missing_fallback,
        } => (source_name, missing_fallback),
    };

    let Some(root_idx) = root_fields.iter().position(|f| f.name() == source_name) else {
        if let Some(scalar) = missing_fallback {
            fold_path_b_default_via_blocking(
                target,
                canon_count,
                scalar.clone(),
                col.col_ordinal_seed,
            )
            .await?;
            return Ok(true);
        }
        return Err(LakeDiffError::SchemaIncompatible(format!(
            "expected column `{source_name}` (canonical `{}`) missing from {}",
            col.canonical_name, obj.location
        )));
    };

    let single_col_slice = std::slice::from_ref(source_name);
    let (_, col_est_row_bytes) =
        estimate_parquet_scan_footprint(arrow_meta.metadata(), Some(single_col_slice));
    let batch_size = opts
        .budget
        .scan_batch_size(col_est_row_bytes, max_readers, opts.scan_budget_bytes)
        .clamp(1, 4096)
        .min(w)
        .max(1);

    let projection = ProjectionMask::roots(schema_descr, [root_idx]);
    let reader = ObjectStoreReader::new(Arc::clone(store), obj.location.clone())
        .with_file_size(obj.size)
        .with_version_pin(obj.e_tag.clone(), obj.version.clone());
    let spawned = SpawnedReader::new(reader, Handle::current());
    let mut builder =
        ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, arrow_meta.clone())
            .with_projection(projection)
            .with_row_groups(vec![rg_idx])
            .with_batch_size(batch_size);
    if win_start > 0 || win_end < rg_rows_usize {
        let selection = RowSelection::from_consecutive_ranges(
            std::iter::once(win_start..win_end),
            rg_rows_usize,
        );
        builder = builder.with_row_selection(selection);
    }
    let mut stream = builder
        .build()
        .map_err(|e| map_parquet_error(&obj.location, e))?;

    let mut cursor = 0_usize;
    while let Some(batch_res) = stream.next().await {
        if tx.is_closed() {
            return Ok(false);
        }
        let batch = batch_res.map_err(|e| map_parquet_error(&obj.location, e))?;
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        let end = cursor.checked_add(n).ok_or_else(|| {
            LakeDiffError::Parquet("Path B column batch row count overflow".to_owned())
        })?;
        if end > w {
            return Err(LakeDiffError::Parquet(format!(
                "Path B column `{source_name}` yielded {end} rows, exceeding window {w}"
            )));
        }
        if batch.num_columns() != 1 {
            return Err(LakeDiffError::Parquet(format!(
                "Path B 1-column read for `{source_name}` yielded {} columns",
                batch.num_columns()
            )));
        }

        let array = Arc::clone(batch.column(0));
        let mut buf = std::mem::take(target);
        let mut moved_acc = std::mem::take(acc);
        let mut moved_obs = observer.take();
        let obs_name = source_name.clone();
        let seed = col.col_ordinal_seed;

        let (ret_acc, ret_obs, ret_buf, fold_res) = tokio::task::spawn_blocking(move || {
            if let Some(obs) = moved_obs.as_mut() {
                obs.observe_column(&obs_name, array.as_ref());
            }
            let res = moved_acc.fold_array_into(&mut buf[cursor..end], array.as_ref(), seed);
            (moved_acc, moved_obs, buf, res)
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("Path B hash task failed: {e}")))?;

        *acc = ret_acc;
        *observer = ret_obs;
        *target = ret_buf;
        fold_res?;
        cursor = end;
    }

    if cursor != w {
        return Err(LakeDiffError::Parquet(format!(
            "Path B column `{source_name}` yielded {cursor} rows, expected window {w}"
        )));
    }

    Ok(true)
}

#[allow(clippy::too_many_arguments)]
async fn hashed_scan_path_b_object(
    file_idx: u32,
    store: Arc<dyn ObjectStore>,
    obj: RemoteObject,
    uri_display: &str,
    opts: &ScanOptions,
    hash_plan: Arc<CompiledHashPlan>,
    plan_phys_cols: &[String],
    est_row_bytes: usize,
    eff_scan_limit: u64,
    max_readers: usize,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<()> {
    let hint_cols = opts.projected_columns.as_deref().unwrap_or(plan_phys_cols);
    let prelim_meta = load_or_get_footer_meta(&store, &obj, uri_display).await?;
    let skipped_rgs = opts.skip_row_groups.get(&file_idx);
    let obj_oversized = max_active_proj_chunk_compressed_bytes(
        prelim_meta.metadata(),
        Some(hint_cols),
        skipped_rgs,
    ) > eff_scan_limit / 2;

    let page_index_cols: Vec<String> = if obj_oversized {
        let mut combined = opts.page_index_columns.clone();
        for c in hint_cols {
            if !combined.iter().any(|x| x == c) {
                combined.push(c.clone());
            }
        }
        combined
    } else {
        opts.page_index_columns.clone()
    };

    let page_or_base =
        load_metadata_with_page_index(&store, &obj, uri_display, &page_index_cols).await?;
    let arrow_meta = apply_schema_hint(page_or_base, Some(hint_cols));

    let mut acc = ColumnMajorAccumulator::default();
    let mut observer = opts.batch_observer.as_ref().map(|f| f.new_worker());
    let mut row_acc = 0_u64;

    let rg_count = arrow_meta.metadata().num_row_groups();
    for rg_idx in 0..rg_count {
        let rg = arrow_meta.metadata().row_group(rg_idx);
        let rg_rows = row_group_rows(rg, &obj.location)?;
        let rg_start_offset = u32::try_from(row_acc).map_err(|_| {
            LakeDiffError::InvalidContract("remote object row offset exceeds u32::MAX".to_owned())
        })?;
        row_acc = row_acc.saturating_add(rg_rows);

        if rg_rows == 0 {
            continue;
        }
        if skipped_rgs.is_some_and(|s| s.contains(&rg_idx)) {
            continue;
        }
        if tx.is_closed() {
            break;
        }

        let rg_rows_usize = usize::try_from(rg_rows).map_err(|_| {
            LakeDiffError::InvalidContract("row group row count exceeds usize".to_owned())
        })?;

        let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
        let leaf_cols = schema_descr.columns();
        let rg_page_index = arrow_meta.metadata().page_index_for_row_group(rg_idx);
        let half_scan = (eff_scan_limit / 2).max(1);

        let mut max_rg_col_compressed = 0_u64;
        let mut all_oversized_have_offset_index = true;
        for (col_idx, col_chunk) in rg.columns().iter().enumerate() {
            let is_proj = leaf_cols
                .get(col_idx)
                .and_then(|c| c.path().parts().first())
                .is_some_and(|root| hint_cols.iter().any(|p| p == root));
            if !is_proj {
                continue;
            }
            let comp = u64::try_from(col_chunk.compressed_size()).unwrap_or(0);
            max_rg_col_compressed = max_rg_col_compressed.max(comp);
            if comp > half_scan {
                let has_oi = rg_page_index
                    .offset_index(col_idx)
                    .is_some_and(|oi| !oi.page_locations().is_empty());
                if !has_oi {
                    all_oversized_have_offset_index = false;
                }
            }
        }

        let mut win_cap = opts.max_window_rows.unwrap_or(1_048_576).max(1);
        if max_rg_col_compressed > half_scan {
            if all_oversized_have_offset_index {
                let proportional = usize::try_from(
                    (u128::from(rg_rows) * u128::from(half_scan)
                        / u128::from(max_rg_col_compressed))
                    .max(16),
                )
                .unwrap_or(usize::MAX);
                win_cap = win_cap.min(proportional);
            } else {
                let fallback_cap = opts
                    .budget
                    .scan_batch_size(est_row_bytes.max(1), 1, opts.scan_budget_bytes)
                    .clamp(16, 4096);
                win_cap = win_cap.min(fallback_cap);
            }
        }

        let mut win_opts = opts.clone();
        win_opts.max_window_rows = Some(win_cap);
        let eff_readers_for_rg = if max_rg_col_compressed > half_scan {
            1
        } else {
            max_readers
        };

        match reserve_path_b_window(rg_rows_usize, &win_opts) {
            PathBWindowPlan::Windowed { window_rows, guard } => {
                let _guard = guard;
                if window_rows == 0 {
                    continue;
                }
                let mut win_start = 0_usize;
                while win_start < rg_rows_usize {
                    if tx.is_closed() {
                        break;
                    }
                    let win_end = win_start.saturating_add(window_rows).min(rg_rows_usize);
                    let w = win_end - win_start;

                    let mut pk_hashes = vec![ROW_INIT_SEED; w];
                    let mut val_acc = vec![ROW_INIT_SEED; w];
                    let mut window_canon_count = 0_u64;

                    if let Some(obs) = observer.as_mut() {
                        obs.observe_row_count(w);
                    }

                    let mut keep_going = true;
                    for col in &hash_plan.key_columns {
                        keep_going = fold_path_b_column_into(
                            col,
                            &mut pk_hashes,
                            &mut window_canon_count,
                            &mut acc,
                            &mut observer,
                            &store,
                            &obj,
                            &arrow_meta,
                            rg_idx,
                            rg_rows_usize,
                            win_start,
                            win_end,
                            opts,
                            eff_readers_for_rg,
                            tx,
                        )
                        .await?;
                        if !keep_going {
                            break;
                        }
                    }
                    if !keep_going {
                        break;
                    }

                    for col in &hash_plan.value_columns {
                        keep_going = fold_path_b_column_into(
                            col,
                            &mut val_acc,
                            &mut window_canon_count,
                            &mut acc,
                            &mut observer,
                            &store,
                            &obj,
                            &arrow_meta,
                            rg_idx,
                            rg_rows_usize,
                            win_start,
                            win_end,
                            opts,
                            eff_readers_for_rg,
                            tx,
                        )
                        .await?;
                        if !keep_going {
                            break;
                        }
                    }
                    if !keep_going {
                        break;
                    }

                    window_canon_count =
                        window_canon_count.saturating_add(acc.take_canonicalized_float_count());

                    const PATH_B_CHUNK_ROWS: usize = 8_192;
                    let win_base_offset = rg_start_offset
                        .checked_add(u32::try_from(win_start).map_err(|_| {
                            LakeDiffError::InvalidContract(
                                "window start offset exceeds u32::MAX".to_owned(),
                            )
                        })?)
                        .ok_or_else(|| {
                            LakeDiffError::InvalidContract(
                                "remote object row offset exceeds u32::MAX".to_owned(),
                            )
                        })?;

                    let mut chunk_start = 0_usize;
                    while chunk_start < w {
                        if tx.is_closed() {
                            break;
                        }
                        let chunk_end = chunk_start.saturating_add(PATH_B_CHUNK_ROWS).min(w);
                        let mut records = Vec::with_capacity(chunk_end - chunk_start);
                        for i in chunk_start..chunk_end {
                            let row_offset = win_base_offset
                                .checked_add(u32::try_from(i).map_err(|_| {
                                    LakeDiffError::InvalidContract(
                                        "row offset exceeds u32::MAX".to_owned(),
                                    )
                                })?)
                                .ok_or_else(|| {
                                    LakeDiffError::InvalidContract(
                                        "remote object row offset exceeds u32::MAX".to_owned(),
                                    )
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
                        let chunk = HashedBatchChunk {
                            records,
                            canonicalized_float_count: std::mem::take(&mut window_canon_count),
                        };
                        if tx.send(Ok(chunk)).await.is_err() {
                            break;
                        }
                        chunk_start = chunk_end;
                    }

                    win_start = win_end;
                }
            }
            PathBWindowPlan::FallbackBoundedMultiCol { batch_size } => {
                let projection =
                    build_projection_mask_with_strict(schema_descr, Some(hint_cols), false)?;
                let reader = ObjectStoreReader::new(Arc::clone(&store), obj.location.clone())
                    .with_file_size(obj.size)
                    .with_version_pin(obj.e_tag.clone(), obj.version.clone());
                let spawned = SpawnedReader::new(reader, Handle::current());
                let mut stream =
                    ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, arrow_meta.clone())
                        .with_projection(projection)
                        .with_row_groups(vec![rg_idx])
                        .with_batch_size(batch_size)
                        .build()
                        .map_err(|e| map_parquet_error(&obj.location, e))?;

                if !drain_hashed_stream_into_tx(
                    &mut stream,
                    &obj.location,
                    file_idx,
                    rg_start_offset,
                    &hash_plan,
                    &mut acc,
                    &mut observer,
                    tx,
                )
                .await?
                {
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

#[allow(clippy::too_many_arguments)]
async fn hydrate_single_remote_object(
    file_idx: u32,
    store: Arc<dyn ObjectStore>,
    obj: RemoteObject,
    uri_display: &str,
    is_single_file: bool,
    sorted_deduped_offsets: &[u32],
    projected_columns: &[String],
    budget: &MemoryBudget,
    max_concurrent: usize,
) -> Result<Vec<HydratedBatch>> {
    let page_meta =
        load_metadata_with_page_index(&store, &obj, uri_display, projected_columns).await?;
    let arrow_meta = apply_hydration_schema_hint(page_meta, Some(projected_columns));

    let Some(plan) =
        build_row_group_selection(arrow_meta.metadata(), sorted_deduped_offsets, &obj.location)?
    else {
        return Ok(Vec::new());
    };

    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let projection =
        build_projection_mask_with_strict(schema_descr, Some(projected_columns), is_single_file)?;

    if projected_columns.is_empty() {
        let batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            Vec::new(),
            &RecordBatchOptions::new().with_row_count(Some(plan.valid_offsets.len())),
        )
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        return Ok(vec![HydratedBatch {
            file_idx,
            row_offsets: plan.valid_offsets,
            batch,
        }]);
    }

    let (_, est_row_bytes) =
        estimate_parquet_scan_footprint(arrow_meta.metadata(), Some(projected_columns));
    let max_batch = budget
        .adaptive_batch_size(est_row_bytes, max_concurrent)
        .min(1024);
    let batch_size = plan.valid_offsets.len().clamp(1, max_batch);

    let reader = ObjectStoreReader::new(store, obj.location.clone())
        .with_file_size(obj.size)
        .with_version_pin(obj.e_tag.clone(), obj.version.clone());
    let spawned = SpawnedReader::new(reader, Handle::current());
    let mut stream = ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, arrow_meta)
        .with_projection(projection)
        .with_row_groups(plan.selected_row_groups)
        .with_row_selection(plan.selection)
        .with_batch_size(batch_size)
        .build()
        .map_err(|e| map_parquet_error(&obj.location, e))?;

    let mut out = Vec::new();
    let mut cursor = 0_usize;
    while let Some(batch_res) = stream.next().await {
        let batch = batch_res.map_err(|e| map_parquet_error(&obj.location, e))?;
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
async fn hydrate_chunk_one_col_at_a_time(
    file_idx: u32,
    store: &Arc<dyn ObjectStore>,
    obj: &RemoteObject,
    arrow_meta: &ArrowReaderMetadata,
    target_cols: &[(usize, String)],
    chunk_offsets: &[u32],
) -> Result<Option<HydratedBatch>> {
    let Some(chunk_plan) =
        build_row_group_selection(arrow_meta.metadata(), chunk_offsets, &obj.location)?
    else {
        return Ok(None);
    };
    let expected_rows = chunk_plan.valid_offsets.len();
    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();

    let mut fields: Vec<Field> = Vec::with_capacity(target_cols.len());
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(target_cols.len());

    for (root_idx, col_name) in target_cols {
        let projection = ProjectionMask::roots(schema_descr, [*root_idx]);
        let reader = ObjectStoreReader::new(Arc::clone(store), obj.location.clone())
            .with_file_size(obj.size)
            .with_version_pin(obj.e_tag.clone(), obj.version.clone());
        let spawned = SpawnedReader::new(reader, Handle::current());
        let mut stream =
            ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, arrow_meta.clone())
                .with_projection(projection)
                .with_row_groups(chunk_plan.selected_row_groups.clone())
                .with_row_selection(chunk_plan.selection.clone())
                .with_batch_size(expected_rows.max(1))
                .build()
                .map_err(|e| map_parquet_error(&obj.location, e))?;

        let mut col_field: Option<Field> = None;
        let mut col_array: Option<ArrayRef> = None;

        while let Some(batch_res) = stream.next().await {
            let batch = batch_res.map_err(|e| map_parquet_error(&obj.location, e))?;
            let n = batch.num_rows();
            if n == 0 {
                continue;
            }
            if n < expected_rows && expected_rows > 1 && col_array.is_none() {
                return Ok(None);
            }
            if col_array.is_some() || n != expected_rows {
                return Err(LakeDiffError::Parquet(format!(
                    "1-column cached hydration for `{col_name}` yielded {n} rows (expected {expected_rows})"
                )));
            }
            col_field = Some(batch.schema().field(0).clone());
            col_array = Some(Arc::clone(batch.column(0)));
        }

        let (Some(field), Some(array)) = (col_field, col_array) else {
            return Err(LakeDiffError::Parquet(format!(
                "1-column cached hydration for `{col_name}` yielded 0 rows (expected {expected_rows})"
            )));
        };
        fields.push(field);
        columns.push(array);
    }

    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    Ok(Some(HydratedBatch {
        file_idx,
        row_offsets: chunk_plan.valid_offsets,
        batch,
    }))
}

#[allow(clippy::too_many_arguments)]
async fn hydrate_single_remote_col_chunk_streaming(
    file_idx: u32,
    store: &Arc<dyn ObjectStore>,
    obj: &RemoteObject,
    arrow_meta: &ArrowReaderMetadata,
    root_idx: usize,
    chunk_offsets: &[u32],
    out: &mut Vec<HydratedBatch>,
) -> Result<()> {
    let Some(chunk_plan) =
        build_row_group_selection(arrow_meta.metadata(), chunk_offsets, &obj.location)?
    else {
        return Ok(());
    };
    let expected_rows = chunk_plan.valid_offsets.len();
    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let projection = ProjectionMask::roots(schema_descr, [root_idx]);
    let reader = ObjectStoreReader::new(Arc::clone(store), obj.location.clone())
        .with_file_size(obj.size)
        .with_version_pin(obj.e_tag.clone(), obj.version.clone());
    let spawned = SpawnedReader::new(reader, Handle::current());
    let mut stream =
        ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, arrow_meta.clone())
            .with_projection(projection)
            .with_row_groups(chunk_plan.selected_row_groups)
            .with_row_selection(chunk_plan.selection)
            .with_batch_size(expected_rows.max(1))
            .build()
            .map_err(|e| map_parquet_error(&obj.location, e))?;

    let mut offset = 0_usize;
    while let Some(batch_res) = stream.next().await {
        let batch = batch_res.map_err(|e| map_parquet_error(&obj.location, e))?;
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        let next_offset = offset.checked_add(n).ok_or_else(|| {
            LakeDiffError::Parquet("hydrated row count overflowed expected selection".to_owned())
        })?;
        if next_offset > expected_rows {
            return Err(LakeDiffError::Parquet(format!(
                "1-column cached hydration yielded {next_offset} rows (expected {expected_rows})"
            )));
        }
        out.push(HydratedBatch {
            file_idx,
            row_offsets: chunk_plan.valid_offsets[offset..next_offset].to_vec(),
            batch,
        });
        offset = next_offset;
    }

    if offset != expected_rows {
        return Err(LakeDiffError::Parquet(format!(
            "1-column cached hydration yielded {offset} rows (expected {expected_rows})"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn hydrate_single_remote_object_cached(
    file_idx: u32,
    store: Arc<dyn ObjectStore>,
    obj: RemoteObject,
    uri_display: &str,
    is_single_file: bool,
    sorted_deduped_offsets: &[u32],
    projected_columns: &[String],
    budget: &MemoryBudget,
) -> Result<Vec<HydratedBatch>> {
    let page_meta =
        load_metadata_with_page_index(&store, &obj, uri_display, projected_columns).await?;
    let arrow_meta = apply_hydration_schema_hint(page_meta, Some(projected_columns));

    let Some(plan) =
        build_row_group_selection(arrow_meta.metadata(), sorted_deduped_offsets, &obj.location)?
    else {
        return Ok(Vec::new());
    };

    let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
    let _ =
        build_projection_mask_with_strict(schema_descr, Some(projected_columns), is_single_file)?;

    let root_fields = schema_descr.root_schema().get_fields();
    let target_cols: Vec<(usize, String)> = root_fields
        .iter()
        .enumerate()
        .filter(|(_, f)| projected_columns.iter().any(|p| p == f.name()))
        .map(|(idx, f)| (idx, f.name().to_owned()))
        .collect();

    if target_cols.is_empty() {
        let batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            Vec::new(),
            &RecordBatchOptions::new().with_row_count(Some(plan.valid_offsets.len())),
        )
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        return Ok(vec![HydratedBatch {
            file_idx,
            row_offsets: plan.valid_offsets,
            batch,
        }]);
    }

    let (_, est_row_bytes) =
        estimate_parquet_scan_footprint(arrow_meta.metadata(), Some(projected_columns));
    let base_chunk = budget.adaptive_hydration_chunk_size(est_row_bytes, projected_columns.len());
    let chunk_size = if est_row_bytes >= 4096 {
        base_chunk.min(16)
    } else {
        base_chunk.min(1024)
    }
    .max(1);

    let mut out = Vec::new();
    for chunk_offsets in plan.valid_offsets.chunks(chunk_size) {
        if target_cols.len() == 1 {
            hydrate_single_remote_col_chunk_streaming(
                file_idx,
                &store,
                &obj,
                &arrow_meta,
                target_cols[0].0,
                chunk_offsets,
                &mut out,
            )
            .await?;
            continue;
        }
        if let Some(hb) = hydrate_chunk_one_col_at_a_time(
            file_idx,
            &store,
            &obj,
            &arrow_meta,
            &target_cols,
            chunk_offsets,
        )
        .await?
        {
            out.push(hb);
            continue;
        }

        // 1-row fallback on page split (zero arrow-select).
        for &single_off in chunk_offsets {
            if let Some(hb) = hydrate_chunk_one_col_at_a_time(
                file_idx,
                &store,
                &obj,
                &arrow_meta,
                &target_cols,
                std::slice::from_ref(&single_off),
            )
            .await?
            {
                out.push(hb);
            }
        }
    }

    Ok(out)
}

pub(crate) fn build_store_from_uri(
    uri: &SourceUri,
) -> Result<(Arc<dyn ObjectStore>, String, bool)> {
    match uri {
        SourceUri::S3 {
            bucket,
            key,
            endpoint,
            region,
        } => {
            let mut builder = AmazonS3Builder::from_env().with_bucket_name(bucket);
            if let Some(ep) = endpoint {
                builder = builder.with_endpoint(ep);
            }
            if let Some(reg) = region {
                builder = builder.with_region(reg);
            }
            let store = builder
                .build()
                .map_err(|e| LakeDiffError::External(format!("S3 store error: {e}")))?;
            Ok((Arc::new(store), key.clone(), false))
        }
        SourceUri::R2 {
            bucket,
            key,
            account_id,
            endpoint,
        } => {
            let mut builder = AmazonS3Builder::from_env()
                .with_bucket_name(bucket)
                .with_region("auto")
                .with_virtual_hosted_style_request(false);
            if let Some(ep) = endpoint {
                builder = builder.with_endpoint(ep);
            } else if let Some(id) = account_id {
                builder = builder.with_endpoint(format!("https://{id}.r2.cloudflarestorage.com"));
            }
            let store = builder
                .build()
                .map_err(|e| LakeDiffError::External(format!("R2 store error: {e}")))?;
            Ok((Arc::new(store), key.clone(), false))
        }
        SourceUri::Gcs { bucket, key } => {
            let store = GoogleCloudStorageBuilder::from_env()
                .with_bucket_name(bucket)
                .build()
                .map_err(|e| LakeDiffError::External(format!("GCS store error: {e}")))?;
            Ok((Arc::new(store), key.clone(), false))
        }
        SourceUri::Azure { container, key } => {
            let store = MicrosoftAzureBuilder::from_env()
                .with_container_name(container)
                .build()
                .map_err(|e| LakeDiffError::External(format!("Azure store error: {e}")))?;
            Ok((Arc::new(store), key.clone(), false))
        }
        SourceUri::Http { url } => {
            let store = HttpBuilder::new()
                .with_url(url)
                .build()
                .map_err(|e| LakeDiffError::External(format!("HTTP store error: {e}")))?;
            Ok((Arc::new(store), String::new(), true))
        }
        SourceUri::LocalPath(path) => Err(LakeDiffError::InvalidUri {
            uri: path.display().to_string(),
            reason: "local path cannot be opened as a remote object store".to_owned(),
        }),
        SourceUri::DuckLake { .. } => Err(LakeDiffError::InvalidUri {
            uri: uri.to_string(),
            reason: "DuckLake catalog URI cannot be opened as a raw remote object store".to_owned(),
        }),
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;
    use arrow_array::{Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use lakediff_core::budget::MIN_LIMIT_BYTES;
    use object_store::memory::InMemory;
    use object_store::{ObjectStoreExt, PutPayload};
    use parquet::arrow::ArrowWriter;

    #[test]
    fn remote_reader_concurrency_capped_to_scan_pool() {
        // MIN_LIMIT_BYTES = 1 MiB => scan_limit = 256 KiB (262_144 B), max_remote_readers = 4.
        let budget = MemoryBudget::new(MIN_LIMIT_BYTES);
        assert_eq!(budget.scan_limit(), 256 * 1024);
        assert_eq!(compute_remote_reader_cap(&budget, 0), 4);
        assert_eq!(compute_remote_reader_cap(&budget, 32 * 1024), 4);
        assert_eq!(compute_remote_reader_cap(&budget, 128 * 1024), 2);
        assert_eq!(compute_remote_reader_cap(&budget, 200 * 1024), 1);
        assert_eq!(compute_remote_reader_cap(&budget, 1024 * 1024), 1);
    }

    #[tokio::test]
    async fn remote_scan_respects_dynamic_scan_pool_cap() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("payload", DataType::Utf8, false),
        ]));
        let n = 4_000_usize;
        let ids: Vec<i64> = (0..n as i64).collect();
        let payloads: Vec<String> = (0..n)
            .map(|i| format!("row_payload_value_{i:08}_padding_abcdef"))
            .collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(payloads)),
            ],
        )
        .unwrap();

        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let store = Arc::new(InMemory::new());
        for idx in 0..3 {
            let loc = ObjectPath::from(format!("ds/part-{idx}.parquet"));
            store
                .put(&loc, PutPayload::from(buf.clone()))
                .await
                .unwrap();
        }

        let src = RemoteParquetSource::with_store("mem://ds".to_owned(), store, "ds".to_owned());
        let budget = Arc::new(MemoryBudget::new(MIN_LIMIT_BYTES));
        let mut rx = src
            .open_indexed_scan(ScanOptions::with_budget(budget))
            .unwrap();
        let mut total_rows = 0_usize;
        while let Some(res) = rx.recv().await {
            let ib = res.unwrap();
            assert!(!is_inlined_file_idx(ib.file_idx));
            total_rows += ib.batch.num_rows();
        }
        assert_eq!(total_rows, 3 * n);
    }

    #[tokio::test]
    async fn remote_heterogeneous_two_file_directory_merges_and_projects_tolerantly() {
        use arrow_array::{Float64Array, Int32Array};

        let store = Arc::new(InMemory::new());

        let write_bytes = |batch: &RecordBatch| {
            let mut buf = Vec::new();
            let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), None).unwrap();
            writer.write(batch).unwrap();
            writer.close().unwrap();
            buf
        };

        // 0-row file with conflicting type should be skipped when non-empty files exist.
        let s0 = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, true)]));
        let b0 = RecordBatch::new_empty(s0);
        store
            .put(
                &ObjectPath::from("het/part-0.parquet"),
                PutPayload::from(write_bytes(&b0)),
            )
            .await
            .unwrap();

        // Ignored temp checkpoint under _delta_log/
        store
            .put(
                &ObjectPath::from("het/_delta_log/000.checkpoint.parquet"),
                PutPayload::from(write_bytes(&b0)),
            )
            .await
            .unwrap();

        let s1 = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("only_a", DataType::Utf8, false),
        ]));
        let b1 = RecordBatch::try_new(
            s1,
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(StringArray::from(vec!["x"])),
            ],
        )
        .unwrap();
        store
            .put(
                &ObjectPath::from("het/part-1.parquet"),
                PutPayload::from(write_bytes(&b1)),
            )
            .await
            .unwrap();

        let s2 = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("only_b", DataType::Float64, false),
        ]));
        let b2 = RecordBatch::try_new(
            s2,
            vec![
                Arc::new(Int64Array::from(vec![2])),
                Arc::new(Float64Array::from(vec![3.25])),
            ],
        )
        .unwrap();
        store
            .put(
                &ObjectPath::from("het/part-2.parquet"),
                PutPayload::from(write_bytes(&b2)),
            )
            .await
            .unwrap();

        let src = RemoteParquetSource::with_store("mem://het".to_owned(), store, "het".to_owned());
        let snap = src.snapshot_meta().await.unwrap();
        assert_eq!(snap.total_files, 3);
        let merged = snap.arrow_schema.as_ref().unwrap();
        assert_eq!(
            merged.field_with_name("id").unwrap().data_type(),
            &DataType::Int64
        );
        assert!(merged.field_with_name("only_a").unwrap().is_nullable());
        assert!(merged.field_with_name("only_b").unwrap().is_nullable());

        let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.projected_columns = Some(vec!["id".to_owned(), "only_b".to_owned()]);
        let mut rx = src.open_scan(opts).unwrap();
        let mut rows = 0_usize;
        while let Some(res) = rx.recv().await {
            rows += res.unwrap().num_rows();
        }
        assert_eq!(rows, 2);

        let mut bad_opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        bad_opts.projected_columns = Some(vec!["id".to_owned(), "nonexistent".to_owned()]);
        let mut bad_rx = src.open_scan(bad_opts).unwrap();
        let err = bad_rx.recv().await.unwrap().unwrap_err();
        assert!(matches!(err, LakeDiffError::SchemaIncompatible(_)));
    }

    type EtagOverrideMap = std::collections::HashMap<String, (Option<String>, Option<String>)>;

    #[derive(Debug)]
    struct EtagInjectingStore {
        inner: Arc<InMemory>,
        overrides: std::sync::Mutex<EtagOverrideMap>,
        range_bytes_requested: std::sync::atomic::AtomicU64,
        range_get_calls: std::sync::atomic::AtomicUsize,
    }

    impl EtagInjectingStore {
        fn new(inner: Arc<InMemory>) -> Self {
            Self {
                inner,
                overrides: std::sync::Mutex::new(std::collections::HashMap::new()),
                range_bytes_requested: std::sync::atomic::AtomicU64::new(0),
                range_get_calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn set_meta(&self, path: &str, e_tag: Option<&str>, version: Option<&str>) {
            let mut guard = self.overrides.lock().unwrap();
            guard.insert(
                path.to_owned(),
                (e_tag.map(str::to_owned), version.map(str::to_owned)),
            );
        }

        fn patch_meta(&self, mut meta: object_store::ObjectMeta) -> object_store::ObjectMeta {
            let guard = self.overrides.lock().unwrap();
            if let Some((e_tag, version)) = guard.get(meta.location.as_ref()) {
                meta.e_tag = e_tag.clone();
                meta.version = version.clone();
            }
            meta
        }

        fn range_bytes_requested(&self) -> u64 {
            self.range_bytes_requested
                .load(std::sync::atomic::Ordering::Relaxed)
        }

        fn range_get_calls(&self) -> usize {
            self.range_get_calls
                .load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl std::fmt::Display for EtagInjectingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "EtagInjectingStore({})", self.inner)
        }
    }

    impl ObjectStore for EtagInjectingStore {
        fn put_opts<'life0, 'life1, 'async_trait>(
            &'life0 self,
            location: &'life1 ObjectPath,
            payload: PutPayload,
            opts: object_store::PutOptions,
        ) -> Pin<
            Box<
                dyn Future<Output = object_store::Result<object_store::PutResult>>
                    + Send
                    + 'async_trait,
            >,
        >
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            Self: 'async_trait,
        {
            self.inner.put_opts(location, payload, opts)
        }

        fn put_multipart_opts<'life0, 'life1, 'async_trait>(
            &'life0 self,
            location: &'life1 ObjectPath,
            opts: object_store::PutMultipartOptions,
        ) -> Pin<
            Box<
                dyn Future<Output = object_store::Result<Box<dyn object_store::MultipartUpload>>>
                    + Send
                    + 'async_trait,
            >,
        >
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            Self: 'async_trait,
        {
            self.inner.put_multipart_opts(location, opts)
        }

        fn get_opts<'life0, 'life1, 'async_trait>(
            &'life0 self,
            location: &'life1 ObjectPath,
            options: GetOptions,
        ) -> Pin<
            Box<
                dyn Future<Output = object_store::Result<object_store::GetResult>>
                    + Send
                    + 'async_trait,
            >,
        >
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            Self: 'async_trait,
        {
            if let Some(GetRange::Bounded(ref r)) = options.range {
                self.range_bytes_requested.fetch_add(
                    r.end.saturating_sub(r.start),
                    std::sync::atomic::Ordering::Relaxed,
                );
                self.range_get_calls
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Box::pin(async move {
                let mut res = self.inner.get_opts(location, options).await?;
                res.meta = self.patch_meta(res.meta);
                Ok(res)
            })
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectPath>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            let overrides = self.overrides.lock().unwrap().clone();
            self.inner
                .list(prefix)
                .map_ok(move |mut meta| {
                    if let Some((e_tag, version)) = overrides.get(meta.location.as_ref()) {
                        meta.e_tag = e_tag.clone();
                        meta.version = version.clone();
                    }
                    meta
                })
                .boxed()
        }

        fn list_with_delimiter<'life0, 'life1, 'async_trait>(
            &'life0 self,
            prefix: Option<&'life1 ObjectPath>,
        ) -> Pin<
            Box<
                dyn Future<Output = object_store::Result<object_store::ListResult>>
                    + Send
                    + 'async_trait,
            >,
        >
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            Self: 'async_trait,
        {
            Box::pin(async move {
                let mut res = self.inner.list_with_delimiter(prefix).await?;
                res.objects = res
                    .objects
                    .into_iter()
                    .map(|m| self.patch_meta(m))
                    .collect();
                Ok(res)
            })
        }

        fn copy_opts<'life0, 'life1, 'life2, 'async_trait>(
            &'life0 self,
            from: &'life1 ObjectPath,
            to: &'life2 ObjectPath,
            options: object_store::CopyOptions,
        ) -> Pin<Box<dyn Future<Output = object_store::Result<()>> + Send + 'async_trait>>
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            'life2: 'async_trait,
            Self: 'async_trait,
        {
            self.inner.copy_opts(from, to, options)
        }
    }

    fn write_parquet_bytes(
        batch: &RecordBatch,
        props: Option<parquet::file::properties::WriterProperties>,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), props).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
        buf
    }

    #[tokio::test]
    async fn gate1_etag_injecting_store_kind_and_normalization() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1, 2, 3]))]).unwrap();
        let bytes = write_parquet_bytes(&batch, None);
        let expected_len = bytes.len() as u64;

        let inner = Arc::new(InMemory::new());
        let strong_path = "ds/region=us-east/dt=__HIVE_DEFAULT_PARTITION__/strong.parquet";
        let weak_path = "ds/weak.parquet";
        let multipart_path = "ds/multipart.parquet";
        for p in [strong_path, weak_path, multipart_path] {
            inner
                .put(&ObjectPath::from(p), PutPayload::from(bytes.clone()))
                .await
                .unwrap();
        }

        let store = Arc::new(EtagInjectingStore::new(inner));
        store.set_meta(
            strong_path,
            Some("\"D41D8CD98F00B204E9800998ECF8427E\""),
            Some("v42"),
        );
        store.set_meta(
            weak_path,
            Some("W/\"d41d8cd98f00b204e9800998ecf8427e\""),
            None,
        );
        store.set_meta(
            multipart_path,
            Some("\"d41d8cd98f00b204e9800998ecf8427e-3\""),
            None,
        );

        let store_dyn: Arc<dyn ObjectStore> = store;

        // S3 | R2 | Gcs accept normalized strong 32-hex MD5 ETags; weak & multipart fall through.
        for kind in [StoreKind::S3, StoreKind::R2, StoreKind::Gcs] {
            let src = RemoteParquetSource::with_store_kind(
                "s3://bucket/ds".to_owned(),
                Arc::clone(&store_dyn),
                "ds".to_owned(),
                kind,
            );
            let ids = src.file_identity_metadata().await.unwrap();
            assert_eq!(ids.len(), 3);

            let multipart = ids.iter().find(|f| f.path == multipart_path).unwrap();
            assert_eq!(multipart.store_kind, Some(kind));
            assert!(!multipart.is_strong_md5_etag);

            let strong = ids.iter().find(|f| f.path == strong_path).unwrap();
            assert_eq!(strong.store_kind, Some(kind));
            assert!(strong.is_strong_md5_etag);
            assert_eq!(
                strong.e_tag.as_deref(),
                Some("d41d8cd98f00b204e9800998ecf8427e")
            );
            assert_eq!(strong.version.as_deref(), Some("v42"));
            assert_eq!(strong.file_size_bytes, Some(expected_len));
            assert_eq!(
                strong.hive_partitions,
                vec![
                    ("region".to_owned(), Some("us-east".to_owned())),
                    ("dt".to_owned(), None)
                ]
            );

            let weak = ids.iter().find(|f| f.path == weak_path).unwrap();
            assert!(!weak.is_strong_md5_etag);
        }

        // with_store defaults to StoreKind::Custom; InMemory/Azure/Http report their kinds.
        let custom_src = RemoteParquetSource::with_store(
            "mem://ds".to_owned(),
            Arc::clone(&store_dyn),
            "ds".to_owned(),
        );
        assert_eq!(
            custom_src.file_identity_metadata().await.unwrap()[0].store_kind,
            Some(StoreKind::Custom)
        );
        for non_gate1_kind in [StoreKind::InMemory, StoreKind::Azure, StoreKind::Http] {
            let src = RemoteParquetSource::with_store_kind(
                "mem://ds".to_owned(),
                Arc::clone(&store_dyn),
                strong_path.to_owned(),
                non_gate1_kind,
            );
            let id = &src.file_identity_metadata().await.unwrap()[0];
            assert_eq!(id.store_kind, Some(non_gate1_kind));
            assert!(id.is_strong_md5_etag);
        }

        // Verify URI scheme inference for from_uri.
        for (uri_str, expected_kind) in [
            ("s3://bucket/path/a.parquet", StoreKind::S3),
            ("r2://bucket/path/a.parquet", StoreKind::R2),
            ("gs://bucket/path/a.parquet", StoreKind::Gcs),
            ("az://container/path/a.parquet", StoreKind::Azure),
            ("https://example.com/a.parquet", StoreKind::Http),
        ] {
            if let Ok(parsed) = SourceUri::parse(uri_str)
                && let Ok(src) = RemoteParquetSource::from_uri(&parsed)
            {
                assert_eq!(src.store_kind, expected_kind);
            }
        }
    }

    #[tokio::test]
    async fn remote_scan_footprint_and_exact_key_bounds() {
        use crate::traits::{ExactKeyInterval, StatsStatus};
        use arrow_array::Float64Array;

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, false),
            Field::new("payload", DataType::Utf8, false),
        ]));
        let props = parquet::file::properties::WriterProperties::builder()
            .set_max_row_group_row_count(Some(10))
            .build();

        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(&schema), Some(props)).unwrap();
        for rg in 0..2_i64 {
            let start = rg * 10;
            let ids: Vec<i64> = (start..start + 10).collect();
            let scores: Vec<f64> = ids.iter().map(|&i| i as f64).collect();
            let payloads: Vec<String> = ids.iter().map(|i| format!("payload_{i:04}")).collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Float64Array::from(scores)),
                    Arc::new(StringArray::from(payloads)),
                ],
            )
            .unwrap();
            writer.write(&batch).unwrap();
        }
        writer.close().unwrap();

        let store = Arc::new(InMemory::new());
        store
            .put(
                &ObjectPath::from("fp/part-0.parquet"),
                PutPayload::from(buf),
            )
            .await
            .unwrap();

        let src = RemoteParquetSource::with_store("mem://fp".to_owned(), store, "fp".to_owned());
        let fp_full = src.scan_footprint(None).await.unwrap();
        let fp_id = src.scan_footprint(Some(&["id".to_owned()])).await.unwrap();
        assert!(fp_full.max_rg_proj_data_bytes > fp_id.max_rg_proj_data_bytes);
        assert!(fp_full.max_col_proj_bytes >= fp_id.max_col_proj_bytes);
        assert!(fp_id.est_row_bytes >= 16);

        let id_bounds = src.exact_key_bounds("id").await.unwrap();
        assert_eq!(id_bounds.len(), 1);
        assert_eq!(id_bounds[0].len(), 2);
        assert_eq!(id_bounds[0][0].status, StatsStatus::Exact);
        assert_eq!(id_bounds[0][0].interval, Some(ExactKeyInterval::Int(0, 9)));
        assert_eq!(
            id_bounds[0][1].interval,
            Some(ExactKeyInterval::Int(10, 19))
        );

        let float_bounds = src.exact_key_bounds("score").await.unwrap();
        assert_eq!(float_bounds[0][0].interval, None);
    }

    #[tokio::test]
    async fn remote_hashed_scan_path_a_path_b_parity_and_oversized_chunks() {
        use arrow_array::{Float64Array, TimestampMicrosecondArray};
        use parquet::file::properties::{EnabledStatistics, WriterProperties};

        // 1. Multi-RG file with 0-row RG, floats (-0.0, NaN), and wide column.
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("f", DataType::Float64, false),
            Field::new(
                "ts",
                DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("wide", DataType::Utf8, false),
        ]));

        let mut buf = Vec::new();
        let props = WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_data_page_size_limit(2 * 1024)
            .build();
        let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(&schema), Some(props)).unwrap();

        let write_rg = |writer: &mut ArrowWriter<&mut Vec<u8>>, ids: Vec<i64>, fs: Vec<f64>| {
            let n = ids.len();
            let tss: Vec<i64> = ids.iter().map(|i| i * 1_000_000).collect();
            let wides: Vec<String> = ids
                .iter()
                .map(|i| format!("row_{i:04}_{}", "X".repeat(256)))
                .collect();
            let b = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Float64Array::from(fs)),
                    Arc::new(TimestampMicrosecondArray::from(tss)),
                    Arc::new(StringArray::from(wides)),
                ],
            )
            .unwrap();
            assert_eq!(b.num_rows(), n);
            writer.write(&b).unwrap();
            writer.flush().unwrap();
        };

        // RG 0: 40 rows (skipped via skip_row_groups)
        write_rg(&mut writer, (0..40).collect(), vec![1.5; 40]);
        // RG 1: 0-row RG (must be skipped cleanly after advancing rg_start_offset!)
        writer
            .write(&RecordBatch::new_empty(Arc::clone(&schema)))
            .unwrap();
        writer.flush().unwrap();
        // RG 2: 60 rows with -0.0 and NaN
        let mut fs2 = vec![-0.0_f64; 30];
        fs2.extend(vec![f64::NAN; 30]);
        write_rg(&mut writer, (40..100).collect(), fs2);
        writer.close().unwrap();

        let inner = Arc::new(InMemory::new());
        inner
            .put(&ObjectPath::from("h/data.parquet"), PutPayload::from(buf))
            .await
            .unwrap();
        let counting_store = Arc::new(EtagInjectingStore::new(inner));
        let src = RemoteParquetSource::with_store_kind(
            "s3://b/h".to_owned(),
            Arc::clone(&counting_store) as Arc<dyn ObjectStore>,
            "h".to_owned(),
            StoreKind::S3,
        );

        let right_schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("f", DataType::Float64, false),
            Field::new(
                "ts",
                DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("wide", DataType::Utf8, false),
            Field::new("missing_col", DataType::Float64, true),
        ]);
        let mut left_defaults = BTreeMap::new();
        left_defaults.insert(
            "missing_col".to_owned(),
            lakediff_core::hasher::DefaultScalar::Float64(-0.0),
        );
        let alignment = lakediff_core::schema::align_schemas(
            &schema,
            &right_schema,
            &["id".to_owned()],
            &lakediff_core::schema::SchemaAlignOptions::default(),
            &left_defaults,
            &BTreeMap::new(),
        )
        .unwrap();
        let hash_plan = Arc::new(CompiledHashPlan::from_alignment(&alignment, true));

        let collect_hashed = |mut rx: mpsc::Receiver<Result<HashedBatchChunk>>| async move {
            let mut recs = Vec::new();
            let mut canon = 0_u64;
            while let Some(item) = rx.recv().await {
                let chunk = item.unwrap();
                canon += chunk.canonicalized_float_count;
                recs.extend(chunk.records);
            }
            recs.sort_by_key(|r| (r.loc.file_idx, r.loc.row_offset));
            (recs, canon)
        };

        let mut skip_rgs = BTreeMap::new();
        skip_rgs.insert(0_u32, HashSet::from([0_usize]));

        let mut opts_a = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_a.force_path = crate::traits::ScanPathOverride::ForceNormal;
        opts_a.skip_row_groups = skip_rgs.clone();
        opts_a.projected_columns = Some(vec![
            "id".to_owned(),
            "f".to_owned(),
            "ts".to_owned(),
            "wide".to_owned(),
        ]);
        let (recs_a, canon_a) = collect_hashed(
            src.open_hashed_scan(opts_a, Arc::clone(&hash_plan))
                .unwrap(),
        )
        .await;

        let mut opts_b = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_b.force_path = crate::traits::ScanPathOverride::ForceOneCol;
        opts_b.max_window_rows = Some(16);
        opts_b.scan_budget_bytes = Some(16 * 1024); // triggers oversized chunk rule (eff_scan_limit / 2 = 8 KiB)
        opts_b.skip_row_groups = skip_rgs;
        opts_b.projected_columns = Some(vec![
            "id".to_owned(),
            "f".to_owned(),
            "ts".to_owned(),
            "wide".to_owned(),
        ]);
        let (recs_b, canon_b) = collect_hashed(
            src.open_hashed_scan(opts_b, Arc::clone(&hash_plan))
                .unwrap(),
        )
        .await;

        assert_eq!(recs_a.len(), 60);
        assert_eq!(recs_a[0].loc.row_offset, 40);
        assert_eq!(recs_a, recs_b);
        // 60 rows from `f` (-0.0 and NaN) + 60 rows from `missing_col` (-0.0) = 120.
        assert_eq!(canon_a, 120);
        assert_eq!(canon_b, 120);
        assert!(counting_store.range_get_calls() > 0);
        assert!(counting_store.range_bytes_requested() > 0);

        // Also test oversized chunk WITHOUT OffsetIndex -> clean window cap & sequential execution.
        let mut buf_no_oi = Vec::new();
        let props_no_oi = WriterProperties::builder()
            .set_offset_index_disabled(true)
            .build();
        let mut w_no_oi =
            ArrowWriter::try_new(&mut buf_no_oi, Arc::clone(&schema), Some(props_no_oi)).unwrap();
        let mut fs3 = vec![-0.0_f64; 30];
        fs3.extend(vec![f64::NAN; 30]);
        write_rg(&mut w_no_oi, (40..100).collect(), fs3);
        w_no_oi.close().unwrap();

        let store_no_oi = Arc::new(InMemory::new());
        store_no_oi
            .put(
                &ObjectPath::from("no_oi/data.parquet"),
                PutPayload::from(buf_no_oi),
            )
            .await
            .unwrap();
        let src_no_oi = RemoteParquetSource::with_store(
            "mem://no_oi".to_owned(),
            store_no_oi,
            "no_oi".to_owned(),
        );

        let mut opts_no_oi_a = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_no_oi_a.force_path = crate::traits::ScanPathOverride::ForceNormal;
        let (recs_no_oi_a, canon_no_oi_a) = collect_hashed(
            src_no_oi
                .open_hashed_scan(opts_no_oi_a, Arc::clone(&hash_plan))
                .unwrap(),
        )
        .await;

        let mut opts_no_oi_b = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_no_oi_b.force_path = crate::traits::ScanPathOverride::ForceOneCol;
        opts_no_oi_b.scan_budget_bytes = Some(4 * 1024);
        let (recs_no_oi_b, canon_no_oi_b) =
            collect_hashed(src_no_oi.open_hashed_scan(opts_no_oi_b, hash_plan).unwrap()).await;

        assert_eq!(recs_no_oi_a, recs_no_oi_b);
        assert_eq!(canon_no_oi_a, canon_no_oi_b);
    }

    #[tokio::test]
    async fn remote_row_group_chunk_hashes_slices_and_quirks() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
            ],
        )
        .unwrap();
        let bytes = write_parquet_bytes(&batch, None);

        let store = Arc::new(InMemory::new());
        store
            .put(&ObjectPath::from("ch/a.parquet"), PutPayload::from(bytes))
            .await
            .unwrap();

        let src = RemoteParquetSource::with_store("mem://ch".to_owned(), store, "ch".to_owned());
        let outcomes = src
            .row_group_chunk_hashes(0, &[0, 99], &["id".to_owned(), "val".to_owned()])
            .await
            .unwrap();
        assert_eq!(outcomes.len(), 2);
        assert!(matches!(
            outcomes[0],
            ChunkHashOutcome::Hashed { rg_idx: 0, .. }
        ));
        assert!(matches!(
            outcomes[1],
            ChunkHashOutcome::NotPrunable { rg_idx: 99, .. }
        ));

        let missing_col = src
            .row_group_chunk_hashes(0, &[0], &["nonexistent".to_owned()])
            .await
            .unwrap();
        assert!(matches!(
            missing_col[0],
            ChunkHashOutcome::NotPrunable { rg_idx: 0, .. }
        ));
    }

    #[tokio::test]
    async fn remote_hydrate_columns_cached_parity_and_page_split() {
        use arrow_array::BinaryArray;
        use parquet::file::properties::{EnabledStatistics, WriterProperties};

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("text", DataType::Utf8, false),
            Field::new("blob", DataType::Binary, false),
        ]));
        let n = 40_usize;
        let ids: Vec<i64> = (0..n as i64).collect();
        let texts: Vec<String> = (0..n)
            .map(|i| format!("txt_{i:04}_{}", "A".repeat(400)))
            .collect();
        let blobs: Vec<Vec<u8>> = (0..n).map(|i| vec![(i % 251) as u8; 400]).collect();
        let blob_refs: Vec<&[u8]> = blobs.iter().map(Vec::as_slice).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(texts)),
                Arc::new(BinaryArray::from(blob_refs)),
            ],
        )
        .unwrap();
        let props = WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_data_page_size_limit(1024)
            .build();
        let bytes = write_parquet_bytes(&batch, Some(props));

        let store = Arc::new(InMemory::new());
        store
            .put(
                &ObjectPath::from("hy/part.parquet"),
                PutPayload::from(bytes),
            )
            .await
            .unwrap();
        let src = RemoteParquetSource::with_store("mem://hy".to_owned(), store, "hy".to_owned());

        let offsets: Vec<u32> = (0..n as u32).step_by(3).collect();
        let reqs = vec![HydrationRequest {
            file_idx: 0,
            row_offsets: offsets.clone(),
        }];
        let cols = vec!["id".to_owned(), "text".to_owned(), "blob".to_owned()];
        let budget = MemoryBudget::default();

        let std_batches = src
            .hydrate_rows_with_budget(&reqs, &cols, &budget)
            .await
            .unwrap();
        let cached_batches = src
            .hydrate_columns_cached(&reqs, &cols, &budget)
            .await
            .unwrap();

        let flatten = |batches: &[HydratedBatch]| -> (Vec<u32>, Vec<DataType>, usize) {
            let mut offs = Vec::new();
            let mut rows = 0_usize;
            for hb in batches {
                assert_eq!(hb.row_offsets.len(), hb.batch.num_rows());
                offs.extend_from_slice(&hb.row_offsets);
                rows += hb.batch.num_rows();
            }
            let dts = batches[0]
                .batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.data_type().clone())
                .collect();
            (offs, dts, rows)
        };

        let (std_offs, std_dts, std_rows) = flatten(&std_batches);
        let (cached_offs, cached_dts, cached_rows) = flatten(&cached_batches);
        assert_eq!(std_offs, offsets);
        assert_eq!(cached_offs, offsets);
        assert_eq!(std_rows, cached_rows);
        assert_eq!(std_dts, cached_dts);
        let expected_text_dt =
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        assert_eq!(
            cached_dts,
            vec![DataType::Int64, expected_text_dt.clone(), DataType::Binary]
        );

        // Single-column remote hydration across multi-page column streams batches directly.
        let one_col = vec!["text".to_owned()];
        let one_col_batches = src
            .hydrate_columns_cached(&reqs, &one_col, &budget)
            .await
            .unwrap();
        let (one_offs, one_dts, one_rows) = flatten(&one_col_batches);
        assert_eq!(one_offs, offsets);
        assert_eq!(one_dts, vec![expected_text_dt]);
        assert_eq!(one_rows, offsets.len());
    }

    #[tokio::test]
    async fn remote_int96_path_a_path_b_parity() {
        use arrow_schema::TimeUnit;
        use parquet::data_type::{Int96, Int96Type};
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;

        let message_type = "message m { REQUIRED INT64 id; REQUIRED INT96 ts; }";
        let pq_schema = Arc::new(parse_message_type(message_type).unwrap());
        let mut buf = Vec::new();
        {
            let mut writer =
                SerializedFileWriter::new(&mut buf, pq_schema, Default::default()).unwrap();
            let mut rg_writer = writer.next_row_group().unwrap();
            {
                let mut col_writer = rg_writer.next_column().unwrap().unwrap();
                col_writer
                    .typed::<parquet::data_type::Int64Type>()
                    .write_batch(&[1_i64], None, None)
                    .unwrap();
                col_writer.close().unwrap();
            }
            {
                let mut col_writer = rg_writer.next_column().unwrap().unwrap();
                // Year ~2370 overflows i64 ns, so INT96 -> Timestamp(us) hint is mandatory.
                let days_after_epoch: i64 = 400 * 365;
                let julian_day = u32::try_from(2_440_588_i64 + days_after_epoch).unwrap();
                let mut v = Int96::new();
                v.set_data(0, 0, julian_day);
                col_writer
                    .typed::<Int96Type>()
                    .write_batch(&[v], None, None)
                    .unwrap();
                col_writer.close().unwrap();
            }
            rg_writer.close().unwrap();
            writer.close().unwrap();
        }

        let store = Arc::new(InMemory::new());
        store
            .put(&ObjectPath::from("i96/a.parquet"), PutPayload::from(buf))
            .await
            .unwrap();
        let src = RemoteParquetSource::with_store("mem://i96".to_owned(), store, "i96".to_owned());

        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
        ]);
        let alignment = lakediff_core::schema::align_schemas(
            &schema,
            &schema,
            &["id".to_owned()],
            &lakediff_core::schema::SchemaAlignOptions::default(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap();
        let hash_plan = Arc::new(CompiledHashPlan::from_alignment(&alignment, true));

        let mut opts_a = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_a.force_path = crate::traits::ScanPathOverride::ForceNormal;
        let mut rx_a = src
            .open_hashed_scan(opts_a, Arc::clone(&hash_plan))
            .unwrap();
        let rec_a = rx_a.recv().await.unwrap().unwrap().records;

        let mut opts_b = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_b.force_path = crate::traits::ScanPathOverride::ForceOneCol;
        let mut rx_b = src.open_hashed_scan(opts_b, hash_plan).unwrap();
        let rec_b = rx_b.recv().await.unwrap().unwrap().records;

        assert_eq!(rec_a, rec_b);
        assert_eq!(rec_a.len(), 1);
    }

    #[tokio::test]
    async fn remote_snapshot_mutated_between_meta_and_scan_or_hydrate() {
        let store = Arc::new(InMemory::new());
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        let batch_v1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(arrow_array::StringArray::from(vec!["a", "b"])),
            ],
        )
        .unwrap();
        let batch_v2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(arrow_array::StringArray::from(vec!["x", "y"])),
            ],
        )
        .unwrap();

        let path = ObjectPath::from("mutated.parquet");
        store
            .put(&path, write_parquet_bytes(&batch_v1, None).into())
            .await
            .unwrap();

        let src = RemoteParquetSource::with_store(
            "mem://mutated.parquet".to_owned(),
            store.clone(),
            "mutated.parquet".to_owned(),
        );
        let meta = src.snapshot_meta().await.unwrap();
        assert_eq!(meta.total_rows, 2);

        // Overwrite the object in the store, changing its e_tag.
        store
            .put(&path, write_parquet_bytes(&batch_v2, None).into())
            .await
            .unwrap();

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
            "expected SnapshotMutated from scan, got: {scan_err:?}"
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
