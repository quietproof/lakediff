use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch, RecordBatchOptions, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::StreamExt;
use lakediff_core::hasher::{
    ColumnMajorAccumulator, CompiledColumnSource, CompiledHashPlan, DefaultScalar, ROW_INIT_SEED,
    fold_u128_to_u64,
};
use lakediff_core::spill::{InFlightRecord, RowLoc};
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
};
use parquet::arrow::{ParquetRecordBatchStreamBuilder, ProjectionMask};
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData};
use roaring::RoaringTreemap;
use tokio::runtime::Handle;
use tokio::sync::{OnceCell, Semaphore, mpsc};
use twox_hash::xxhash3_128::Hasher as Xxh3_128;

use crate::ducklake::backend::CatalogBackend;
use crate::ducklake::inlined::{
    DUCKLAKE_ROW_ID_COL, InlinedTableMeta, build_constant_array, read_inlined_table_batches,
    resolve_inlined_tables, widen_array_if_needed,
};
use crate::ducklake::schema::{
    DuckLakeColumn, DuckLakeDataFile, DuckLakeDeleteFile, DuckLakeInlinedDelete,
    DuckLakeNameMappingEntry, PARQUET_FIELD_ID_KEY, column_to_arrow_field, is_remote_uri,
    load_catalog,
};
use crate::parquet_local::{check_parquet_magic_bytes, compute_local_reader_cap};
use crate::parquet_remote::{ObjectStoreReader, build_store_from_uri, check_remote_parquet_magic};
use crate::puffin::decode_puffin_dvs;
use crate::row_counts::{file_rows, row_group_rows};
use crate::traits::{
    ColumnStatsMeta, DuckLakeDataFileDiffMeta, DuckLakeDiffMetadata, DuckLakeFileColumnStat,
    DuckLakeInlinedTableDiffMeta, FileMeta, HashedBatchChunk, HydratedBatch, HydrationRequest,
    INLINED_FILE_IDX_BIT, IndexedBatch, LakeSource, PathBWindowPlan, RowGroupMeta, RowOffsetOrigin,
    ScanOptions, StatsStatus, TableScanFootprint, TableSnapshotMeta, WorkerBatchObserver,
    build_arrow_reader_schema_hint, build_hydration_schema_hint, build_page_index_mask,
    build_row_group_selection, compute_reader_cap, decode_inlined_row_id,
    estimate_parquet_scan_footprint, is_inlined_file_idx, reserve_path_b_window,
    should_use_one_col_path,
};
use crate::uri::{DuckLakeCatalogUri, SnapshotSelector, SourceUri};

const INTERNAL_SNAPSHOT_ID_FIELD_ID: &str = "2147483539";
const INTERNAL_SNAPSHOT_ID_NAME: &str = "_ducklake_internal_snapshot_id";
const INTERNAL_ROW_ID_FIELD_ID: &str = "2147483540";
const INTERNAL_ROW_ID_NAME: &str = "_ducklake_internal_row_id";

#[derive(Clone)]
struct ResolvedDataFile {
    file_idx: u32,
    data_file_id: i64,
    resolved_path: String,
    record_count: u64,
    file_size_bytes: Option<u64>,
    row_id_start: Option<i64>,
    mapping_id: Option<i64>,
    partial_max: Option<i64>,
    deleted_positions: Arc<RoaringTreemap>,
    surviving_offsets_cache: Arc<OnceCell<Option<Vec<u32>>>>,
    footer_meta_cache: Arc<OnceCell<Arc<ArrowReaderMetadata>>>,
    page_index_meta_cache: Arc<OnceCell<Arc<ArrowReaderMetadata>>>,
    remote_target_cache: Arc<OnceCell<(Arc<dyn ObjectStore>, ObjectPath)>>,
}

/// Native `LakeSource` for DuckLake `1.0` & `1.1` catalogs (SQLite + `.ducklake`).
#[derive(Clone)]
pub struct DuckLakeSource {
    uri_display: String,
    backend: CatalogBackend,
    snapshot_id: i64,
    top_columns: Vec<DuckLakeColumn>,
    children_by_parent: HashMap<i64, Vec<DuckLakeColumn>>,
    arrow_schema: SchemaRef,
    initial_defaults: BTreeMap<String, DefaultScalar>,
    data_files: Vec<ResolvedDataFile>,
    name_mappings: Vec<DuckLakeNameMappingEntry>,
    inlined_tables: Vec<InlinedTableMeta>,
    diff_metadata: DuckLakeDiffMetadata,
}

impl DuckLakeSource {
    /// Open a DuckLake catalog at the specified snapshot and optional table selector.
    pub async fn open(
        uri_display: String,
        catalog_uri: &DuckLakeCatalogUri,
        snapshot: &SnapshotSelector,
        table: Option<&str>,
    ) -> Result<Self> {
        let catalog_uri = catalog_uri.clone();
        let snapshot = snapshot.clone();
        let table = table.map(str::to_owned);
        let uri_clone = uri_display.clone();

        let (backend, loaded, inlined_tables) = tokio::task::spawn_blocking(move || {
            let backend = CatalogBackend::open(&catalog_uri, &uri_clone)?;
            let loaded = load_catalog(&backend, &uri_clone, &snapshot, table.as_deref())?;
            if loaded.data_files.len() >= INLINED_FILE_IDX_BIT as usize {
                return Err(LakeDiffError::InvalidContract(
                    "DuckLake data file count exceeds INLINED_FILE_IDX_BIT limit".to_owned(),
                ));
            }
            let inlined_tables = resolve_inlined_tables(
                &backend,
                loaded.metadata.version,
                loaded.table_id,
                loaded.snapshot.snapshot_id,
                &loaded.inlined_tables,
                &loaded.schema_versions,
                &loaded.top_columns,
            )?;
            Ok::<_, LakeDiffError>((backend, loaded, inlined_tables))
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("DuckLake catalog task failed: {e}")))??;

        let snapshot_id = loaded.snapshot.snapshot_id;

        let mut del_files_by_id: HashMap<i64, Vec<&DuckLakeDeleteFile>> = HashMap::new();
        for df in &loaded.delete_files {
            del_files_by_id.entry(df.data_file_id).or_default().push(df);
        }

        let mut inlined_dels_by_id: HashMap<i64, Vec<u64>> = HashMap::new();
        for DuckLakeInlinedDelete { file_id, row_id } in &loaded.inlined_deletes {
            let pos = u64::try_from(*row_id).map_err(|_| {
                LakeDiffError::External(format!("negative inlined delete row_id {row_id}"))
            })?;
            inlined_dels_by_id.entry(*file_id).or_default().push(pos);
        }

        let mut data_files = Vec::with_capacity(loaded.data_files.len());
        let mut diff_files = Vec::with_capacity(loaded.data_files.len());

        for (idx, df) in loaded.data_files.iter().enumerate() {
            let file_idx = u32::try_from(idx).map_err(|_| {
                LakeDiffError::InvalidContract("DuckLake data file index exceeds u32".to_owned())
            })?;

            let del_files = del_files_by_id
                .get(&df.data_file_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let inl_dels = inlined_dels_by_id
                .get(&df.data_file_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            let (deleted_positions, delete_fingerprint) =
                resolve_merged_deletes(df, del_files, inl_dels, snapshot_id).await?;
            let has_deletes = !deleted_positions.is_empty();

            diff_files.push(DuckLakeDataFileDiffMeta {
                data_file_id: df.data_file_id,
                file_idx,
                file_path: df.resolved_path.clone(),
                delete_fingerprint,
                partial_max: df.partial_max,
                record_count: df.record_count,
                row_id_start: df.row_id_start,
                mapping_id: df.mapping_id,
                has_deletes,
            });

            data_files.push(ResolvedDataFile {
                file_idx,
                data_file_id: df.data_file_id,
                resolved_path: df.resolved_path.clone(),
                record_count: df.record_count,
                file_size_bytes: df.file_size_bytes,
                row_id_start: df.row_id_start,
                mapping_id: df.mapping_id,
                partial_max: df.partial_max,
                deleted_positions: Arc::new(deleted_positions),
                surviving_offsets_cache: Arc::new(OnceCell::new()),
                footer_meta_cache: Arc::new(OnceCell::new()),
                page_index_meta_cache: Arc::new(OnceCell::new()),
                remote_target_cache: Arc::new(OnceCell::new()),
            });
        }

        let diff_inlined: Vec<DuckLakeInlinedTableDiffMeta> = inlined_tables
            .iter()
            .map(|t| DuckLakeInlinedTableDiffMeta {
                file_idx: t.file_idx,
                table_name: t.table_name.clone(),
                schema_version: t.schema_version,
                active_row_count: t.active_row_count,
            })
            .collect();

        let diff_metadata = DuckLakeDiffMetadata {
            catalog_version: loaded.metadata.version.as_str().to_owned(),
            snapshot_id,
            schema_version: loaded.snapshot.schema_version,
            next_file_id: loaded.snapshot.next_file_id,
            table_id: loaded.table_id,
            schema_name: loaded.schema_name,
            table_name: loaded.table_name,
            is_latest_snapshot: loaded.snapshot.is_latest,
            supports_row_id_key: true,
            files: diff_files,
            inlined_tables: diff_inlined,
            file_column_stats: loaded.file_column_stats,
            initial_defaults: loaded.initial_defaults.clone(),
            column_ids: loaded.column_ids,
        };

        Ok(Self {
            uri_display,
            backend,
            snapshot_id,
            top_columns: loaded.top_columns,
            children_by_parent: loaded.children_by_parent,
            arrow_schema: loaded.arrow_schema,
            initial_defaults: loaded.initial_defaults,
            data_files,
            name_mappings: loaded.name_mappings,
            inlined_tables,
            diff_metadata,
        })
    }

    fn validate_requested_columns(
        &self,
        projected_columns: Option<&[String]>,
    ) -> Result<Vec<String>> {
        let Some(cols) = projected_columns else {
            return Ok(self
                .top_columns
                .iter()
                .map(|c| c.column_name.clone())
                .collect());
        };
        for col in cols {
            if col == DUCKLAKE_ROW_ID_COL {
                continue;
            }
            if !self.top_columns.iter().any(|c| c.column_name == *col) {
                return Err(LakeDiffError::SchemaIncompatible(format!(
                    "projected column `{col}` not found in DuckLake table `{}.{}`",
                    self.diff_metadata.schema_name, self.diff_metadata.table_name
                )));
            }
        }
        Ok(cols.to_vec())
    }
}

impl LakeSource for DuckLakeSource {
    fn uri_display(&self) -> &str {
        &self.uri_display
    }

    fn snapshot_meta(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
        Box::pin(async move {
            let mut files_meta =
                Vec::with_capacity(self.data_files.len() + self.inlined_tables.len());
            let mut total_rows = 0_u64;

            let col_by_id: HashMap<i64, &DuckLakeColumn> =
                self.top_columns.iter().map(|c| (c.column_id, c)).collect();
            let mut stats_by_file: HashMap<i64, Vec<&DuckLakeFileColumnStat>> = HashMap::new();
            for st in &self.diff_metadata.file_column_stats {
                stats_by_file.entry(st.data_file_id).or_default().push(st);
            }

            for df in &self.data_files {
                let is_partial = df.partial_max.is_some_and(|pm| pm > self.snapshot_id);
                let active_rows = if is_partial {
                    let surviving = get_or_compute_surviving_offsets(df, self.snapshot_id).await?;
                    surviving
                        .as_ref()
                        .map_or(0, |v| u64::try_from(v.len()).unwrap_or(u64::MAX))
                } else {
                    df.record_count.saturating_sub(df.deleted_positions.len())
                };
                total_rows = total_rows.saturating_add(active_rows);

                let has_mutation_mask = !df.deleted_positions.is_empty() || is_partial;
                let file_stats = stats_by_file
                    .get(&df.data_file_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);

                let mut col_metas = Vec::with_capacity(file_stats.len());
                for st in file_stats {
                    let Some(col) = col_by_id.get(&st.column_id) else {
                        continue;
                    };
                    let field = column_to_arrow_field(col, &self.children_by_parent)?;
                    let is_nan_contaminated = st.contains_nan == Some(true);
                    let (min_is_exact, max_is_exact, status) = if is_nan_contaminated {
                        (false, false, StatsStatus::NanContaminated)
                    } else if has_mutation_mask {
                        (false, false, StatsStatus::Unknown)
                    } else if st.min_is_exact == Some(true) && st.max_is_exact == Some(true) {
                        (true, true, StatsStatus::Exact)
                    } else if st.min_value.is_some() || st.max_value.is_some() {
                        (false, false, StatsStatus::Truncated)
                    } else {
                        (false, false, StatsStatus::Unknown)
                    };

                    col_metas.push(ColumnStatsMeta {
                        name: col.column_name.clone(),
                        arrow_type: format!("{:?}", field.data_type()),
                        null_count: if has_mutation_mask {
                            None
                        } else {
                            st.null_count
                        },
                        distinct_count: None,
                        nan_count: None,
                        min_display: if has_mutation_mask {
                            None
                        } else {
                            st.min_value.clone()
                        },
                        max_display: if has_mutation_mask {
                            None
                        } else {
                            st.max_value.clone()
                        },
                        min_f64: if has_mutation_mask {
                            None
                        } else {
                            st.min_value.as_deref().and_then(|s| s.parse::<f64>().ok())
                        },
                        max_f64: if has_mutation_mask {
                            None
                        } else {
                            st.max_value.as_deref().and_then(|s| s.parse::<f64>().ok())
                        },
                        min_is_exact,
                        max_is_exact,
                        status,
                        has_bloom_filter: false,
                        has_column_index: false,
                        has_offset_index: false,
                        is_sorted_asc: false,
                        compressed_bytes: 0,
                    });
                }

                files_meta.push(FileMeta {
                    path: df.resolved_path.clone(),
                    num_rows: active_rows,
                    num_row_groups: 1,
                    file_size_bytes: df.file_size_bytes,
                    row_groups: vec![RowGroupMeta {
                        index: 0,
                        num_rows: active_rows,
                        total_byte_size: df.file_size_bytes.unwrap_or(0),
                        compressed_size: df.file_size_bytes.unwrap_or(0),
                        columns: col_metas,
                    }],
                    max_estimated_page_bytes: 0,
                    max_estimated_page_column: None,
                });
            }

            for inl in &self.inlined_tables {
                total_rows = total_rows.saturating_add(inl.active_row_count);
                if inl.active_row_count > 0 {
                    files_meta.push(FileMeta {
                        path: format!("inlined://{}", inl.table_name),
                        num_rows: inl.active_row_count,
                        num_row_groups: 1,
                        file_size_bytes: None,
                        row_groups: Vec::new(),
                        max_estimated_page_bytes: 0,
                        max_estimated_page_column: None,
                    });
                }
            }

            let schema_fields = self
                .arrow_schema
                .fields()
                .iter()
                .map(|f| (f.name().clone(), format!("{:?}", f.data_type())))
                .collect();

            let max_rg_uncompressed_bytes = files_meta
                .iter()
                .flat_map(|f| f.row_groups.iter())
                .map(|rg| rg.total_byte_size)
                .max()
                .unwrap_or(0);
            let total_uncompressed: u64 = files_meta
                .iter()
                .flat_map(|f| f.row_groups.iter())
                .map(|rg| rg.total_byte_size)
                .sum();
            let est_row_bytes =
                usize::try_from(total_uncompressed / total_rows.max(1)).unwrap_or(64);

            Ok(TableSnapshotMeta {
                uri: self.uri_display.clone(),
                schema_fields,
                arrow_schema: Some(Arc::clone(&self.arrow_schema)),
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
                match item {
                    Ok(ib) => {
                        if tx.send(Ok(ib.batch)).await.is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(Err(err)).await;
                        break;
                    }
                }
            }
        });
        Ok(rx)
    }

    fn open_indexed_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<IndexedBatch>>> {
        let requested_names = self.validate_requested_columns(opts.projected_columns.as_deref())?;
        let channel_cap = if opts.budget.scan_limit() <= 32 * 1024 * 1024 {
            2
        } else {
            4
        };
        let (tx, rx) = mpsc::channel(channel_cap);

        let this = self.clone();
        tokio::spawn(async move {
            let mut max_est_reader_bytes = 0_u64;
            let mut local_paths: Vec<PathBuf> = Vec::new();
            for df in &this.data_files {
                if opts.skip_file_indices.contains(&df.file_idx) {
                    continue;
                }
                if is_remote_uri(&df.resolved_path) {
                    max_est_reader_bytes =
                        max_est_reader_bytes.max(df.file_size_bytes.unwrap_or(0));
                } else {
                    local_paths.push(PathBuf::from(&df.resolved_path));
                }
            }
            if !local_paths.is_empty() {
                let local_res = tokio::task::spawn_blocking(move || -> Result<u64> {
                    let mut max_bytes = 0_u64;
                    for p in local_paths {
                        let mut magic_f = File::open(&p)?;
                        let mut magic = [0_u8; 4];
                        let n = std::io::Read::read(&mut magic_f, &mut magic)?;
                        check_parquet_magic_bytes(&magic[..n], &p)?;
                        drop(magic_f);
                        let file = File::open(&p)?;
                        let meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
                            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;
                        let (est_bytes, _) = estimate_parquet_scan_footprint(meta.metadata(), None);
                        max_bytes = max_bytes.max(est_bytes);
                        drop(meta);
                    }
                    Ok(max_bytes)
                })
                .await;
                match local_res {
                    Ok(Ok(bytes)) => max_est_reader_bytes = max_est_reader_bytes.max(bytes),
                    Ok(Err(err)) => {
                        let _ = tx.send(Err(err)).await;
                        return;
                    }
                    Err(err) => {
                        let _ = tx
                            .send(Err(LakeDiffError::External(format!(
                                "DuckLake footer inspection failed: {err}"
                            ))))
                            .await;
                        return;
                    }
                }
            }

            let max_readers = compute_local_reader_cap(&opts.budget, max_est_reader_bytes);
            let semaphore = Arc::new(Semaphore::new(max_readers));
            let mut handles = Vec::with_capacity(this.data_files.len() + this.inlined_tables.len());

            for df in &this.data_files {
                if opts.skip_file_indices.contains(&df.file_idx) {
                    continue;
                }
                let Ok(permit) = semaphore.clone().acquire_owned().await else {
                    break;
                };
                if tx.is_closed() {
                    break;
                }
                let tx_clone = tx.clone();
                let df = df.clone();
                let opts_clone = opts.clone();
                let req_names = requested_names.clone();
                let top_cols = this.top_columns.clone();
                let children = this.children_by_parent.clone();
                let defaults = this.initial_defaults.clone();
                let name_mappings = this.name_mappings.clone();
                let snap_id = this.snapshot_id;

                let handle = tokio::spawn(async move {
                    let _permit = permit;
                    if let Err(err) = scan_ducklake_data_file(
                        &df,
                        snap_id,
                        &opts_clone,
                        max_readers,
                        &req_names,
                        &top_cols,
                        &children,
                        &defaults,
                        &name_mappings,
                        &tx_clone,
                    )
                    .await
                    {
                        let _ = tx_clone.send(Err(err)).await;
                    }
                });
                handles.push(handle);
            }

            for inl in &this.inlined_tables {
                if inl.active_row_count == 0 || opts.skip_file_indices.contains(&inl.file_idx) {
                    continue;
                }
                let Ok(permit) = semaphore.clone().acquire_owned().await else {
                    break;
                };
                if tx.is_closed() {
                    break;
                }
                let tx_clone = tx.clone();
                let backend = this.backend.clone();
                let inl = inl.clone();
                let snap_id = this.snapshot_id;
                let top_cols = this.top_columns.clone();
                let children = this.children_by_parent.clone();
                let defaults = this.initial_defaults.clone();
                let req_names = requested_names.clone();

                let handle = tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    match read_inlined_table_batches(
                        &backend,
                        &inl,
                        snap_id,
                        &top_cols,
                        &children,
                        &defaults,
                        Some(&req_names),
                        None,
                    ) {
                        Ok(batches) => {
                            for (tagged_file_idx, batch, low_offsets) in batches {
                                if tx_clone
                                    .blocking_send(Ok(IndexedBatch {
                                        file_idx: tagged_file_idx,
                                        batch,
                                        row_offsets: RowOffsetOrigin::Explicit(low_offsets),
                                    }))
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        }
                        Err(err) => {
                            let _ = tx_clone.blocking_send(Err(err));
                        }
                    }
                });
                handles.push(handle);
            }

            for handle in handles {
                if let Err(err) = handle.await {
                    let _ = tx
                        .send(Err(LakeDiffError::External(format!(
                            "DuckLake scan worker failed: {err}"
                        ))))
                        .await;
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
        self.hydrate_rows_with_budget(requests, projected_columns, &MemoryBudget::default())
    }

    fn hydrate_rows_with_budget(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_ducklake_impl(requests, projected_columns, budget, false)
    }

    fn hydrate_columns_cached(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_ducklake_impl(requests, projected_columns, budget, true)
    }

    fn ducklake_diff_metadata(&self) -> Option<&DuckLakeDiffMetadata> {
        Some(&self.diff_metadata)
    }

    fn scan_footprint(
        &self,
        projected_columns: Option<&[String]>,
    ) -> Pin<Box<dyn Future<Output = Result<TableScanFootprint>> + Send + '_>> {
        let projected_columns = projected_columns.map(<[String]>::to_vec);
        Box::pin(async move {
            let req_names = self.validate_requested_columns(projected_columns.as_deref())?;
            let mut max_rg_proj_data_bytes = 0_u64;
            let mut max_col_proj_bytes = 0_u64;
            let mut total_proj_uncompressed = 0_u64;
            let mut total_file_uncompressed = 0_u64;
            let mut total_parquet_rows = 0_u64;

            for df in &self.data_files {
                if df.record_count == 0
                    || (df.partial_max.is_none_or(|pm| pm <= self.snapshot_id)
                        && df.deleted_positions.len() >= df.record_count)
                {
                    continue;
                }
                let arrow_meta = get_or_load_footer_meta(df).await?;
                let pq_meta = arrow_meta.metadata();
                let schema_descr = pq_meta.file_metadata().schema_descr();
                let plan = plan_parquet_projection(
                    arrow_meta.schema(),
                    schema_descr,
                    df.mapping_id,
                    &self.name_mappings,
                    &req_names,
                    &self.top_columns,
                    &self.children_by_parent,
                    &self.initial_defaults,
                )?;

                let leaf_cols = schema_descr.columns();
                let root_fields = schema_descr.root_schema().get_fields();
                let mut root_idx_by_leaf: Vec<Option<usize>> = Vec::with_capacity(leaf_cols.len());
                for leaf in leaf_cols {
                    let root_name = leaf.path().parts().first().map(String::as_str);
                    let matched_root = root_name.and_then(|rn| {
                        plan.parquet_root_indices
                            .iter()
                            .copied()
                            .find(|&ri| root_fields.get(ri).is_some_and(|f| f.name() == rn))
                    });
                    root_idx_by_leaf.push(matched_root);
                }

                total_parquet_rows = total_parquet_rows
                    .saturating_add(file_rows(pq_meta.file_metadata(), &df.resolved_path)?);

                for rg in pq_meta.row_groups() {
                    let rg_rows = row_group_rows(rg, &df.resolved_path)?;
                    total_file_uncompressed = total_file_uncompressed
                        .saturating_add(u64::try_from(rg.total_byte_size()).unwrap_or(0));
                    if rg_rows == 0 {
                        continue;
                    }

                    let mut rg_proj_uncompressed = 0_u64;
                    let mut rg_proj_compressed = 0_u64;
                    let mut per_root_uncompressed: HashMap<usize, u64> = HashMap::new();

                    for (leaf_idx, col_chunk) in rg.columns().iter().enumerate() {
                        if let Some(root_idx) = root_idx_by_leaf.get(leaf_idx).copied().flatten() {
                            let uncomp = u64::try_from(col_chunk.uncompressed_size()).unwrap_or(0);
                            let comp = u64::try_from(col_chunk.compressed_size()).unwrap_or(0);
                            rg_proj_uncompressed = rg_proj_uncompressed.saturating_add(uncomp);
                            rg_proj_compressed = rg_proj_compressed.saturating_add(comp);
                            *per_root_uncompressed.entry(root_idx).or_insert(0) += uncomp;
                        }
                    }

                    total_proj_uncompressed =
                        total_proj_uncompressed.saturating_add(rg_proj_uncompressed);
                    max_rg_proj_data_bytes = max_rg_proj_data_bytes
                        .max(rg_proj_uncompressed.saturating_add(rg_proj_compressed));
                    if let Some(&col_max) = per_root_uncompressed.values().max() {
                        max_col_proj_bytes = max_col_proj_bytes.max(col_max);
                    }
                }
            }

            let num = if total_proj_uncompressed > 0 {
                total_proj_uncompressed
            } else {
                total_file_uncompressed
            };
            let est_row_bytes = num
                .checked_div(total_parquet_rows)
                .map_or(0, |avg| usize::try_from(avg).unwrap_or(64).max(16));

            Ok(TableScanFootprint {
                est_row_bytes,
                max_rg_proj_data_bytes,
                max_col_proj_bytes,
            })
        })
    }

    fn open_hashed_scan(
        &self,
        opts: ScanOptions,
        hash_plan: Arc<CompiledHashPlan>,
    ) -> Result<mpsc::Receiver<Result<HashedBatchChunk>>> {
        let requested_names = self.validate_requested_columns(opts.projected_columns.as_deref())?;
        let channel_cap = if opts.budget.scan_limit() <= 32 * 1024 * 1024 {
            2
        } else {
            4
        };
        let (tx, rx) = mpsc::channel(channel_cap);

        let this = self.clone();
        tokio::spawn(async move {
            let footprint = match this.scan_footprint(opts.projected_columns.as_deref()).await {
                Ok(fp) => fp,
                Err(err) => {
                    let _ = tx.send(Err(err)).await;
                    return;
                }
            };
            let use_one_col = should_use_one_col_path(footprint, &opts);
            let max_readers = if use_one_col {
                1
            } else {
                compute_reader_cap(
                    &opts.budget,
                    footprint.max_rg_proj_data_bytes,
                    footprint.max_col_proj_bytes,
                    footprint.est_row_bytes,
                    opts.scan_budget_bytes,
                    opts.max_concurrent_readers,
                    opts.reader_concurrency_divisor,
                )
            };

            let semaphore = Arc::new(Semaphore::new(max_readers));
            let mut handles = Vec::with_capacity(this.data_files.len() + this.inlined_tables.len());

            for df in &this.data_files {
                if opts.skip_file_indices.contains(&df.file_idx) {
                    continue;
                }
                let Ok(permit) = semaphore.clone().acquire_owned().await else {
                    break;
                };
                if tx.is_closed() {
                    break;
                }
                let tx_clone = tx.clone();
                let df = df.clone();
                let opts_clone = opts.clone();
                let hash_plan_clone = Arc::clone(&hash_plan);
                let req_names = requested_names.clone();
                let top_cols = this.top_columns.clone();
                let children = this.children_by_parent.clone();
                let defaults = this.initial_defaults.clone();
                let name_mappings = this.name_mappings.clone();
                let snap_id = this.snapshot_id;
                let est_row_bytes = footprint.est_row_bytes.max(16);

                let handle = tokio::spawn(async move {
                    let _permit = permit;
                    let res = scan_ducklake_data_file_hashed(
                        &df,
                        snap_id,
                        &opts_clone,
                        max_readers,
                        est_row_bytes,
                        use_one_col,
                        &hash_plan_clone,
                        &req_names,
                        &top_cols,
                        &children,
                        &defaults,
                        &name_mappings,
                        &tx_clone,
                    )
                    .await;
                    if let Err(err) = res {
                        let _ = tx_clone.send(Err(err)).await;
                    }
                });
                handles.push(handle);
            }

            for inl in &this.inlined_tables {
                if inl.active_row_count == 0 || opts.skip_file_indices.contains(&inl.file_idx) {
                    continue;
                }
                let Ok(permit) = semaphore.clone().acquire_owned().await else {
                    break;
                };
                if tx.is_closed() {
                    break;
                }
                let tx_clone = tx.clone();
                let backend = this.backend.clone();
                let inl = inl.clone();
                let snap_id = this.snapshot_id;
                let top_cols = this.top_columns.clone();
                let children = this.children_by_parent.clone();
                let defaults = this.initial_defaults.clone();
                let req_names = requested_names.clone();
                let hash_plan_clone = Arc::clone(&hash_plan);
                let observer_factory = opts.batch_observer.clone();

                let handle = tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let mut observer = observer_factory.as_ref().map(|f| f.new_worker());
                    let mut acc = ColumnMajorAccumulator::default();
                    match read_inlined_table_batches(
                        &backend,
                        &inl,
                        snap_id,
                        &top_cols,
                        &children,
                        &defaults,
                        Some(&req_names),
                        None,
                    ) {
                        Ok(batches) => {
                            for (tagged_file_idx, batch, low_offsets) in batches {
                                if tx_clone.is_closed() {
                                    break;
                                }
                                if let Some(obs) = observer.as_deref_mut() {
                                    obs.observe_batch(&batch);
                                }
                                let mut records = Vec::with_capacity(batch.num_rows());
                                let origin = RowOffsetOrigin::Explicit(low_offsets);
                                if let Err(err) = acc.hash_batch_into_records(
                                    &hash_plan_clone,
                                    &batch,
                                    tagged_file_idx,
                                    &origin,
                                    &mut records,
                                ) {
                                    let _ = tx_clone.blocking_send(Err(err));
                                    break;
                                }
                                let canon = acc.take_canonicalized_float_count();
                                if tx_clone
                                    .blocking_send(Ok(HashedBatchChunk {
                                        records,
                                        canonicalized_float_count: canon,
                                    }))
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        }
                        Err(err) => {
                            let _ = tx_clone.blocking_send(Err(err));
                        }
                    }
                    if let Some(obs) = observer {
                        obs.finish();
                    }
                });
                handles.push(handle);
            }

            for handle in handles {
                if let Err(err) = handle.await {
                    let _ = tx
                        .send(Err(LakeDiffError::External(format!(
                            "DuckLake hashed scan worker failed: {err}"
                        ))))
                        .await;
                    break;
                }
            }
        });

        Ok(rx)
    }
}

impl DuckLakeSource {
    fn hydrate_ducklake_impl(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
        one_col_cached: bool,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        let requests = requests.to_vec();
        let projected_columns = projected_columns.to_vec();
        let budget_arc = Arc::new(MemoryBudget::new(budget.total_bytes()));
        Box::pin(async move {
            if requests.is_empty() {
                return Ok(Vec::new());
            }
            let req_names = self.validate_requested_columns(Some(&projected_columns))?;

            let mut parquet_grouped: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            let mut inlined_row_ids: HashSet<u64> = HashSet::new();

            for req in requests {
                if is_inlined_file_idx(req.file_idx) {
                    for off in req.row_offsets {
                        if let Some(full_row_id) = decode_inlined_row_id(req.file_idx, off) {
                            inlined_row_ids.insert(full_row_id);
                        }
                    }
                } else {
                    let idx = usize::try_from(req.file_idx).map_err(|_| {
                        LakeDiffError::InvalidContract("file_idx exceeds usize".to_owned())
                    })?;
                    if idx >= self.data_files.len() {
                        return Err(LakeDiffError::InvalidContract(format!(
                            "DuckLake hydration file_idx {} out of bounds (data files: {})",
                            req.file_idx,
                            self.data_files.len()
                        )));
                    }
                    parquet_grouped
                        .entry(req.file_idx)
                        .or_default()
                        .extend(req.row_offsets);
                }
            }

            let mut out = Vec::new();
            for (file_idx, mut offsets) in parquet_grouped {
                offsets.sort_unstable();
                offsets.dedup();
                if offsets.is_empty() {
                    continue;
                }

                let df = &self.data_files[file_idx as usize];
                let batches = if one_col_cached {
                    hydrate_ducklake_data_file_cached(
                        df,
                        self.snapshot_id,
                        &offsets,
                        &req_names,
                        &self.top_columns,
                        &self.children_by_parent,
                        &self.initial_defaults,
                        &self.name_mappings,
                        &budget_arc,
                    )
                    .await?
                } else {
                    hydrate_ducklake_data_file(
                        df,
                        self.snapshot_id,
                        &offsets,
                        &req_names,
                        &self.top_columns,
                        &self.children_by_parent,
                        &self.initial_defaults,
                        &self.name_mappings,
                        &budget_arc,
                    )
                    .await?
                };
                out.extend(batches);
            }

            if !inlined_row_ids.is_empty() {
                let inlined_tables = self.inlined_tables.clone();
                let backend = self.backend.clone();
                let snap_id = self.snapshot_id;
                let top_cols = self.top_columns.clone();
                let children = self.children_by_parent.clone();
                let defaults = self.initial_defaults.clone();
                let req_clone = req_names.clone();

                let inlined_batches = tokio::task::spawn_blocking(move || {
                    let mut collected = Vec::new();
                    for inl in &inlined_tables {
                        if inl.active_row_count == 0 {
                            continue;
                        }
                        let batches = read_inlined_table_batches(
                            &backend,
                            inl,
                            snap_id,
                            &top_cols,
                            &children,
                            &defaults,
                            Some(&req_clone),
                            Some(&inlined_row_ids),
                        )?;
                        for (tagged_file_idx, batch, low_offsets) in batches {
                            collected.push(HydratedBatch {
                                file_idx: tagged_file_idx,
                                row_offsets: low_offsets,
                                batch,
                            });
                        }
                    }
                    Ok::<_, LakeDiffError>(collected)
                })
                .await
                .map_err(|e| LakeDiffError::External(format!("inlined hydration failed: {e}")))??;

                out.extend(inlined_batches);
            }

            out.sort_by_key(|b| (b.file_idx, b.row_offsets.first().copied().unwrap_or(0)));
            Ok(out)
        })
    }
}

async fn resolve_merged_deletes(
    data_file: &DuckLakeDataFile,
    del_files: &[&DuckLakeDeleteFile],
    inlined_dels: &[u64],
    snapshot_id: i64,
) -> Result<(RoaringTreemap, u128)> {
    let mut deleted = RoaringTreemap::new();

    for df in del_files {
        if df.format == "puffin" {
            let bytes = read_path_or_remote_bytes(&df.resolved_path).await?;
            let dv = decode_puffin_dvs(&bytes, Some(snapshot_id), Some(&data_file.resolved_path))?;
            deleted |= dv;
        } else if df.format == "parquet" {
            let positions = read_parquet_delete_positions(
                &df.resolved_path,
                &data_file.resolved_path,
                df.partial_max.is_some_and(|pm| pm > snapshot_id),
                snapshot_id,
            )
            .await?;
            for pos in positions {
                deleted.insert(pos);
            }
        }
    }

    for &pos in inlined_dels {
        deleted.insert(pos);
    }

    let mut hasher = Xxh3_128::new();
    hasher.write(&(del_files.len() as u64).to_le_bytes());
    for df in del_files {
        hasher.write(&df.delete_file_id.to_le_bytes());
        hasher.write(&df.begin_snapshot.to_le_bytes());
        hasher.write(&df.partial_max.unwrap_or(-1).to_le_bytes());
    }
    hasher.write(&(inlined_dels.len() as u64).to_le_bytes());
    for &pos in inlined_dels {
        hasher.write(&pos.to_le_bytes());
    }
    let mut bitmap_bytes = Vec::new();
    deleted
        .serialize_into(&mut bitmap_bytes)
        .map_err(|e| LakeDiffError::External(format!("failed to serialize delete bitmap: {e}")))?;
    hasher.write(&(bitmap_bytes.len() as u64).to_le_bytes());
    hasher.write(&bitmap_bytes);

    Ok((deleted, hasher.finish_128()))
}

async fn read_path_or_remote_bytes(path_or_uri: &str) -> Result<Vec<u8>> {
    if is_remote_uri(path_or_uri) {
        let parsed = SourceUri::parse(path_or_uri)?;
        let (store, key, _) = build_store_from_uri(&parsed)?;
        let location = ObjectPath::from(key.trim_matches('/'));
        let bytes = store
            .get(&location)
            .await
            .map_err(|e| LakeDiffError::External(format!("failed to fetch `{path_or_uri}`: {e}")))?
            .bytes()
            .await
            .map_err(|e| LakeDiffError::External(format!("failed to read `{path_or_uri}`: {e}")))?;
        Ok(bytes.to_vec())
    } else {
        let path = PathBuf::from(path_or_uri);
        tokio::fs::read(&path).await.map_err(|e| {
            LakeDiffError::External(format!("failed to read `{}`: {e}", path.display()))
        })
    }
}

async fn read_parquet_delete_positions(
    del_path_or_uri: &str,
    target_data_file_path: &str,
    filter_snapshot: bool,
    snapshot_id: i64,
) -> Result<Vec<u64>> {
    let target_norm = normalize_path_for_match(target_data_file_path);
    let del_path = del_path_or_uri.to_owned();

    let batches: Vec<RecordBatch> = if is_remote_uri(&del_path) {
        let parsed = SourceUri::parse(&del_path)?;
        let (store, key, _) = build_store_from_uri(&parsed)?;
        let location = ObjectPath::from(key.trim_matches('/'));
        check_remote_parquet_magic(&store, &location, &del_path).await?;
        let reader = ObjectStoreReader::new(store, location);
        let arrow_meta = ArrowReaderMetadata::load_async(
            &mut parquet::arrow::async_reader::SpawnedReader::new(
                reader.clone(),
                Handle::current(),
            ),
            ArrowReaderOptions::new(),
        )
        .await
        .map_err(|e| LakeDiffError::Parquet(format!("{del_path}: {e}")))?;

        let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
        let proj = build_delete_parquet_projection(schema_descr, filter_snapshot)?;
        let spawned = parquet::arrow::async_reader::SpawnedReader::new(reader, Handle::current());
        let mut stream = ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, arrow_meta)
            .with_projection(proj)
            .build()
            .map_err(|e| LakeDiffError::Parquet(format!("{del_path}: {e}")))?;
        let mut out = Vec::new();
        while let Some(item) = stream.next().await {
            out.push(item.map_err(|e| LakeDiffError::Parquet(e.to_string()))?);
        }
        out
    } else {
        tokio::task::spawn_blocking(move || {
            let p = PathBuf::from(&del_path);
            let mut file = File::open(&p)?;
            let mut magic = [0_u8; 4];
            let n = std::io::Read::read(&mut file, &mut magic)?;
            check_parquet_magic_bytes(&magic[..n], &p)?;
            let file = File::open(&p)?;
            let arrow_meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;
            let schema_descr = arrow_meta.metadata().file_metadata().schema_descr();
            let proj = build_delete_parquet_projection(schema_descr, filter_snapshot)?;
            let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, arrow_meta)
                .with_projection(proj)
                .build()
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;
            let mut out = Vec::new();
            for b in reader {
                out.push(b.map_err(|e| LakeDiffError::Parquet(e.to_string()))?);
            }
            Ok::<_, LakeDiffError>(out)
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("delete parquet read failed: {e}")))??
    };

    let mut positions = Vec::new();
    for batch in batches {
        let file_path_col = batch.column_by_name("file_path").ok_or_else(|| {
            LakeDiffError::Parquet("delete file missing `file_path` column".to_owned())
        })?;
        let pos_col = batch
            .column_by_name("pos")
            .ok_or_else(|| LakeDiffError::Parquet("delete file missing `pos` column".to_owned()))?;
        let snap_col = if filter_snapshot {
            batch.column_by_name(INTERNAL_SNAPSHOT_ID_NAME)
        } else {
            None
        };

        let fp_arr = file_path_col
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| LakeDiffError::Parquet("delete `file_path` is not Utf8".to_owned()))?;
        let pos_arr = pos_col
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| LakeDiffError::Parquet("delete `pos` is not Int64".to_owned()))?;
        let snap_arr = snap_col.and_then(|c| c.as_any().downcast_ref::<Int64Array>());

        for i in 0..batch.num_rows() {
            if fp_arr.is_null(i) || pos_arr.is_null(i) {
                continue;
            }
            if let Some(sa) = snap_arr
                && (sa.is_null(i) || sa.value(i) > snapshot_id)
            {
                continue;
            }
            let fp_norm = normalize_path_for_match(fp_arr.value(i));
            if (fp_norm == target_norm
                || target_norm.ends_with(&format!("/{fp_norm}"))
                || fp_norm.ends_with(&format!("/{target_norm}")))
                && let Ok(pos) = u64::try_from(pos_arr.value(i))
            {
                positions.push(pos);
            }
        }
    }

    Ok(positions)
}

fn build_delete_parquet_projection(
    schema_descr: &parquet::schema::types::SchemaDescriptor,
    include_snapshot_id: bool,
) -> Result<ProjectionMask> {
    let root_fields = schema_descr.root_schema().get_fields();
    let mut indices = Vec::new();
    for target in ["file_path", "pos"] {
        let idx = root_fields
            .iter()
            .position(|f| f.name() == target)
            .ok_or_else(|| {
                LakeDiffError::Parquet(format!("delete parquet missing `{target}` column"))
            })?;
        indices.push(idx);
    }
    if include_snapshot_id
        && let Some(idx) = root_fields
            .iter()
            .position(|f| f.name() == INTERNAL_SNAPSHOT_ID_NAME)
    {
        indices.push(idx);
    }
    Ok(ProjectionMask::roots(schema_descr, indices))
}

fn normalize_path_for_match(path: &str) -> String {
    let stripped = path.trim().strip_prefix("file://").unwrap_or(path.trim());
    stripped
        .replace('\\', "/")
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect::<Vec<_>>()
        .join("/")
}

async fn get_or_compute_surviving_offsets(
    df: &ResolvedDataFile,
    snapshot_id: i64,
) -> Result<Option<Vec<u32>>> {
    let res = df
        .surviving_offsets_cache
        .get_or_try_init(|| compute_surviving_offsets_uncached(df, snapshot_id))
        .await?;
    Ok(res.clone())
}

async fn compute_surviving_offsets_uncached(
    df: &ResolvedDataFile,
    snapshot_id: i64,
) -> Result<Option<Vec<u32>>> {
    if df.partial_max.is_none_or(|pm| pm <= snapshot_id) {
        if df.deleted_positions.is_empty() {
            return Ok(None);
        }
        let total = usize::try_from(df.record_count).unwrap_or(usize::MAX);
        let mut out = Vec::with_capacity(total.saturating_sub(df.deleted_positions.len() as usize));
        for i in 0..df.record_count {
            if !df.deleted_positions.contains(i) {
                out.push(u32::try_from(i).map_err(|_| {
                    LakeDiffError::InvalidContract("row offset exceeds u32".to_owned())
                })?);
            }
        }
        return Ok(Some(out));
    }

    let total = u32::try_from(df.record_count)
        .map_err(|_| LakeDiffError::InvalidContract("record_count exceeds u32".to_owned()))?;
    let mut candidate_offsets = Vec::new();
    for i in 0..total {
        if !df.deleted_positions.contains(u64::from(i)) {
            candidate_offsets.push(i);
        }
    }
    if candidate_offsets.is_empty() {
        return Ok(Some(Vec::new()));
    }

    let snap_col_vals = read_snapshot_id_column(df, &candidate_offsets).await?;
    let mut surviving = Vec::with_capacity(candidate_offsets.len());
    for (pos, snap_opt) in candidate_offsets.into_iter().zip(snap_col_vals) {
        if let Some(s) = snap_opt
            && s <= snapshot_id
        {
            surviving.push(pos);
        }
    }
    Ok(Some(surviving))
}

async fn read_snapshot_id_column(
    df: &ResolvedDataFile,
    candidate_offsets: &[u32],
) -> Result<Vec<Option<i64>>> {
    let path = df.resolved_path.clone();
    let offsets = candidate_offsets.to_vec();

    if is_remote_uri(&path) {
        let parsed = SourceUri::parse(&path)?;
        let (store, key, _) = build_store_from_uri(&parsed)?;
        let location = ObjectPath::from(key.trim_matches('/'));
        check_remote_parquet_magic(&store, &location, &path).await?;
        let reader = ObjectStoreReader::new(store, location).with_file_size(df.file_size_bytes);
        let mut spawned =
            parquet::arrow::async_reader::SpawnedReader::new(reader.clone(), Handle::current());
        let arrow_meta = ArrowReaderMetadata::load_async(&mut spawned, ArrowReaderOptions::new())
            .await
            .map_err(|e| LakeDiffError::Parquet(format!("{path}: {e}")))?;

        let snap_root_idx = find_internal_col_root_idx(
            arrow_meta.schema(),
            INTERNAL_SNAPSHOT_ID_FIELD_ID,
            INTERNAL_SNAPSHOT_ID_NAME,
        )
        .ok_or_else(|| {
            LakeDiffError::Parquet(format!(
                "partial_max file `{path}` missing `{INTERNAL_SNAPSHOT_ID_NAME}` column"
            ))
        })?;
        let Some(plan) =
            build_row_group_selection(arrow_meta.metadata(), &offsets, &df.resolved_path)?
        else {
            return Ok(Vec::new());
        };
        let proj = ProjectionMask::roots(
            arrow_meta.metadata().file_metadata().schema_descr(),
            [snap_root_idx],
        );
        let spawned = parquet::arrow::async_reader::SpawnedReader::new(reader, Handle::current());
        let mut stream = ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, arrow_meta)
            .with_projection(proj)
            .with_row_groups(plan.selected_row_groups)
            .with_row_selection(plan.selection)
            .with_batch_size(plan.valid_offsets.len().clamp(1, 1024))
            .build()
            .map_err(|e| LakeDiffError::Parquet(format!("{path}: {e}")))?;
        let mut out = Vec::with_capacity(plan.valid_offsets.len());
        while let Some(item) = stream.next().await {
            let batch = item.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            let arr = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| {
                    LakeDiffError::Parquet(format!(
                        "`{INTERNAL_SNAPSHOT_ID_NAME}` is not Int64 in `{path}`"
                    ))
                })?;
            for i in 0..arr.len() {
                out.push(if arr.is_null(i) {
                    None
                } else {
                    Some(arr.value(i))
                });
            }
        }
        Ok(out)
    } else {
        tokio::task::spawn_blocking(move || {
            let p = PathBuf::from(&path);
            let mut file = File::open(&p)?;
            let mut magic = [0_u8; 4];
            let n = std::io::Read::read(&mut file, &mut magic)?;
            check_parquet_magic_bytes(&magic[..n], &p)?;
            let file = File::open(&p)?;
            let arrow_meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;
            let snap_root_idx = find_internal_col_root_idx(
                arrow_meta.schema(),
                INTERNAL_SNAPSHOT_ID_FIELD_ID,
                INTERNAL_SNAPSHOT_ID_NAME,
            )
            .ok_or_else(|| {
                LakeDiffError::Parquet(format!(
                    "partial_max file `{}` missing `{INTERNAL_SNAPSHOT_ID_NAME}` column",
                    p.display()
                ))
            })?;
            let Some(plan) = build_row_group_selection(arrow_meta.metadata(), &offsets, &path)?
            else {
                return Ok(Vec::new());
            };
            let proj = ProjectionMask::roots(
                arrow_meta.metadata().file_metadata().schema_descr(),
                [snap_root_idx],
            );
            let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, arrow_meta)
                .with_projection(proj)
                .with_row_groups(plan.selected_row_groups)
                .with_row_selection(plan.selection)
                .with_batch_size(plan.valid_offsets.len().clamp(1, 1024))
                .build()
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;
            let mut out = Vec::with_capacity(plan.valid_offsets.len());
            for batch_res in reader {
                let batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                let arr = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        LakeDiffError::Parquet(format!(
                            "`{INTERNAL_SNAPSHOT_ID_NAME}` is not Int64 in `{}`",
                            p.display()
                        ))
                    })?;
                for i in 0..arr.len() {
                    out.push(if arr.is_null(i) {
                        None
                    } else {
                        Some(arr.value(i))
                    });
                }
            }
            Ok(out)
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("snapshot_id read task failed: {e}")))?
    }
}

fn find_internal_col_root_idx(schema: &Schema, field_id: &str, name: &str) -> Option<usize> {
    schema
        .fields()
        .iter()
        .position(|f| f.metadata().get(PARQUET_FIELD_ID_KEY).map(String::as_str) == Some(field_id))
        .or_else(|| schema.fields().iter().position(|f| f.name() == name))
}

struct ParquetProjectionPlan {
    target_names: Vec<String>,
    /// For each requested column: `None` => missing (`initial_default`), `Some(parquet_col_name)` => read from Parquet, or `_ducklake_row_id` special flag.
    sources: Vec<ProjectedColSource>,
    parquet_root_indices: Vec<usize>,
    parquet_page_index_cols: Vec<String>,
    internal_row_id_parquet_name: Option<String>,
}

enum ProjectedColSource {
    Parquet {
        parquet_col_name: String,
        target_field: Field,
    },
    Default {
        target_field: Field,
        scalar: DefaultScalar,
    },
    RowId,
}

#[allow(clippy::too_many_arguments)]
fn plan_parquet_projection(
    parquet_schema: &Schema,
    parquet_descr: &parquet::schema::types::SchemaDescriptor,
    mapping_id: Option<i64>,
    name_mappings: &[DuckLakeNameMappingEntry],
    requested_names: &[String],
    top_columns: &[DuckLakeColumn],
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
    initial_defaults: &BTreeMap<String, DefaultScalar>,
) -> Result<ParquetProjectionPlan> {
    let file_has_field_ids = parquet_schema
        .fields()
        .iter()
        .any(|f| f.metadata().contains_key(PARQUET_FIELD_ID_KEY));
    let root_fields = parquet_descr.root_schema().get_fields();

    let mut sources = Vec::with_capacity(requested_names.len());
    let mut parquet_root_indices = Vec::new();
    let mut parquet_page_index_cols = Vec::new();
    let mut internal_row_id_parquet_name = None;

    for req_name in requested_names {
        if req_name == DUCKLAKE_ROW_ID_COL {
            if let Some(rid_idx) = find_internal_col_root_idx(
                parquet_schema,
                INTERNAL_ROW_ID_FIELD_ID,
                INTERNAL_ROW_ID_NAME,
            ) {
                let pq_name = parquet_schema.field(rid_idx).name().clone();
                if let Some(root_idx) = root_fields.iter().position(|f| f.name() == pq_name) {
                    if !parquet_root_indices.contains(&root_idx) {
                        parquet_root_indices.push(root_idx);
                    }
                    parquet_page_index_cols.push(pq_name.clone());
                    internal_row_id_parquet_name = Some(pq_name);
                }
            }
            sources.push(ProjectedColSource::RowId);
            continue;
        }

        let col = top_columns
            .iter()
            .find(|c| c.column_name == *req_name)
            .ok_or_else(|| {
                LakeDiffError::SchemaIncompatible(format!(
                    "projected column `{req_name}` not found in DuckLake schema"
                ))
            })?;
        let target_field = column_to_arrow_field(col, children_by_parent)?;

        let mapped_name = mapping_id.and_then(|mid| {
            name_mappings
                .iter()
                .find(|m| {
                    m.mapping_id == mid
                        && m.target_field_id == col.column_id
                        && m.parent_column.is_none()
                })
                .or_else(|| {
                    name_mappings
                        .iter()
                        .find(|m| m.mapping_id == mid && m.target_field_id == col.column_id)
                })
                .map(|m| m.source_name.as_str())
        });

        let pq_field_idx = if let Some(src_name) = mapped_name {
            parquet_schema
                .fields()
                .iter()
                .position(|f| f.name() == src_name)
        } else if file_has_field_ids {
            let fid_str = col.column_id.to_string();
            parquet_schema.fields().iter().position(|f| {
                f.metadata().get(PARQUET_FIELD_ID_KEY).map(String::as_str) == Some(fid_str.as_str())
            })
        } else if mapping_id.is_none() {
            parquet_schema
                .fields()
                .iter()
                .position(|f| f.name() == &col.column_name)
        } else {
            None
        };

        if let Some(idx) = pq_field_idx {
            let pq_name = parquet_schema.field(idx).name().clone();
            if let Some(root_idx) = root_fields.iter().position(|f| f.name() == pq_name) {
                if !parquet_root_indices.contains(&root_idx) {
                    parquet_root_indices.push(root_idx);
                }
                parquet_page_index_cols.push(pq_name.clone());
                sources.push(ProjectedColSource::Parquet {
                    parquet_col_name: pq_name,
                    target_field,
                });
                continue;
            }
        }

        let scalar = initial_defaults
            .get(&col.column_name)
            .cloned()
            .unwrap_or(DefaultScalar::Null);
        sources.push(ProjectedColSource::Default {
            target_field,
            scalar,
        });
    }

    Ok(ParquetProjectionPlan {
        target_names: requested_names.to_vec(),
        sources,
        parquet_root_indices,
        parquet_page_index_cols,
        internal_row_id_parquet_name,
    })
}

fn assemble_projected_batch(
    plan: &ParquetProjectionPlan,
    raw_batch: Option<&RecordBatch>,
    num_rows: usize,
    row_id_start: Option<i64>,
    row_offsets: &[u32],
) -> Result<RecordBatch> {
    let mut fields = Vec::with_capacity(plan.target_names.len());
    let mut arrays = Vec::with_capacity(plan.target_names.len());

    for src in &plan.sources {
        match src {
            ProjectedColSource::Parquet {
                parquet_col_name,
                target_field,
            } => {
                let rb = raw_batch.ok_or_else(|| {
                    LakeDiffError::External("missing raw Parquet batch for column".to_owned())
                })?;
                let col_arr = rb.column_by_name(parquet_col_name).ok_or_else(|| {
                    LakeDiffError::Parquet(format!(
                        "projected column `{parquet_col_name}` missing in decoded batch"
                    ))
                })?;
                let widened = widen_array_if_needed(Arc::clone(col_arr), target_field.data_type())?;
                let actual_field = target_field
                    .clone()
                    .with_data_type(widened.data_type().clone())
                    .with_nullable(target_field.is_nullable() || widened.null_count() > 0);
                fields.push(Arc::new(actual_field));
                arrays.push(widened);
            }
            ProjectedColSource::Default {
                target_field,
                scalar,
            } => {
                let arr = build_constant_array(target_field.data_type(), scalar, num_rows)?;
                let actual_field = target_field
                    .clone()
                    .with_nullable(target_field.is_nullable() || arr.null_count() > 0);
                fields.push(Arc::new(actual_field));
                arrays.push(arr);
            }
            ProjectedColSource::RowId => {
                let arr = extract_row_id_array(
                    raw_batch,
                    plan.internal_row_id_parquet_name.as_deref(),
                    row_id_start,
                    row_offsets,
                );
                fields.push(Arc::new(Field::new(
                    DUCKLAKE_ROW_ID_COL,
                    DataType::Int64,
                    false,
                )));
                arrays.push(Arc::new(arr) as ArrayRef);
            }
        }
    }

    let schema = Arc::new(Schema::new(fields));
    if arrays.is_empty() {
        RecordBatch::try_new_with_options(
            schema,
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(num_rows)),
        )
    } else {
        RecordBatch::try_new(schema, arrays)
    }
    .map_err(|e| LakeDiffError::Parquet(format!("failed to assemble DuckLake batch: {e}")))
}

fn extract_row_id_array(
    raw_batch: Option<&RecordBatch>,
    pq_name: Option<&str>,
    row_id_start: Option<i64>,
    row_offsets: &[u32],
) -> Int64Array {
    let internal_row_id_arr = raw_batch.and_then(|rb| {
        pq_name
            .and_then(|name| rb.column_by_name(name))
            .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
    });
    let base = row_id_start.unwrap_or(0);
    if let Some(int_arr) = internal_row_id_arr
        && int_arr.null_count() == 0
        && int_arr.len() == row_offsets.len()
    {
        return int_arr.clone();
    }
    let mut vals = Vec::with_capacity(row_offsets.len());
    for (i, &off) in row_offsets.iter().enumerate() {
        if let Some(int_arr) = internal_row_id_arr
            && i < int_arr.len()
            && !int_arr.is_null(i)
        {
            vals.push(int_arr.value(i));
        } else {
            vals.push(base + i64::from(off));
        }
    }
    Int64Array::from(vals)
}

async fn get_or_load_remote_target(
    df: &ResolvedDataFile,
) -> Result<(Arc<dyn ObjectStore>, ObjectPath)> {
    let cached = df
        .remote_target_cache
        .get_or_try_init(|| async {
            let parsed = SourceUri::parse(&df.resolved_path)?;
            let (store, key, _) = build_store_from_uri(&parsed)?;
            let location = ObjectPath::from(key.trim_matches('/'));
            check_remote_parquet_magic(&store, &location, &df.resolved_path).await?;
            Ok::<_, LakeDiffError>((store, location))
        })
        .await?;
    Ok((Arc::clone(&cached.0), cached.1.clone()))
}

async fn load_arrow_meta_for_file(
    df: &ResolvedDataFile,
    with_page_index: bool,
) -> Result<Arc<ArrowReaderMetadata>> {
    if is_remote_uri(&df.resolved_path) {
        let (store, location) = get_or_load_remote_target(df).await?;
        let reader = ObjectStoreReader::new(store, location).with_file_size(df.file_size_bytes);
        let mut spawned =
            parquet::arrow::async_reader::SpawnedReader::new(reader, Handle::current());
        let opts = if with_page_index {
            ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional)
        } else {
            ArrowReaderOptions::new()
        };
        let meta = ArrowReaderMetadata::load_async(&mut spawned, opts)
            .await
            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", df.resolved_path)))?;
        Ok(Arc::new(meta))
    } else {
        let path_str = df.resolved_path.clone();
        tokio::task::spawn_blocking(move || {
            let p = Path::new(&path_str);
            let mut magic_f = File::open(p)?;
            let mut magic = [0_u8; 4];
            let n = std::io::Read::read(&mut magic_f, &mut magic)?;
            check_parquet_magic_bytes(&magic[..n], p)?;
            drop(magic_f);
            let file = File::open(p)?;
            let opts = if with_page_index {
                ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional)
            } else {
                ArrowReaderOptions::new()
            };
            let meta = ArrowReaderMetadata::load(&file, opts)
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;
            Ok::<_, LakeDiffError>(Arc::new(meta))
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("DuckLake metadata load failed: {e}")))?
    }
}

async fn get_or_load_footer_meta(df: &ResolvedDataFile) -> Result<Arc<ArrowReaderMetadata>> {
    let cached = df
        .footer_meta_cache
        .get_or_try_init(|| load_arrow_meta_for_file(df, false))
        .await?;
    Ok(Arc::clone(cached))
}

async fn get_or_load_page_index_meta(df: &ResolvedDataFile) -> Result<Arc<ArrowReaderMetadata>> {
    let cached = df
        .page_index_meta_cache
        .get_or_try_init(|| load_arrow_meta_for_file(df, true))
        .await?;
    Ok(Arc::clone(cached))
}

fn apply_schema_hint_to_meta_with(
    base_meta: &ArrowReaderMetadata,
    phys_cols: Option<&[String]>,
    hint_fn: fn(&ParquetMetaData, &Schema, Option<&[String]>) -> Option<SchemaRef>,
) -> ArrowReaderMetadata {
    if let Some(hint) = hint_fn(base_meta.metadata(), base_meta.schema(), phys_cols)
        && let Ok(hinted) = ArrowReaderMetadata::try_new(
            Arc::clone(base_meta.metadata()),
            ArrowReaderOptions::new().with_schema(hint),
        )
    {
        return hinted;
    }
    base_meta.clone()
}

fn apply_schema_hint_to_meta(
    base_meta: &ArrowReaderMetadata,
    phys_cols: Option<&[String]>,
) -> ArrowReaderMetadata {
    apply_schema_hint_to_meta_with(base_meta, phys_cols, build_arrow_reader_schema_hint)
}

fn apply_hydration_schema_hint_to_meta(
    base_meta: &ArrowReaderMetadata,
    phys_cols: Option<&[String]>,
) -> ArrowReaderMetadata {
    apply_schema_hint_to_meta_with(base_meta, phys_cols, build_hydration_schema_hint)
}

fn projected_root_names(
    plan: &ParquetProjectionPlan,
    schema_descr: &parquet::schema::types::SchemaDescriptor,
) -> Vec<String> {
    let root_fields = schema_descr.root_schema().get_fields();
    plan.parquet_root_indices
        .iter()
        .filter_map(|&ri| root_fields.get(ri).map(|f| f.name().to_owned()))
        .collect()
}

fn resolve_rg_surviving_slice(
    surviving_opt: Option<&[u32]>,
    rg_start: u64,
    rg_rows: u64,
) -> Option<&[u32]> {
    let surviving = surviving_opt?;
    let rg_end = rg_start.saturating_add(rg_rows);
    let lo = surviving.partition_point(|&off| u64::from(off) < rg_start);
    let hi = surviving.partition_point(|&off| u64::from(off) < rg_end);
    Some(&surviving[lo..hi])
}

fn build_single_rg_selection(rg_rows: usize, local_offsets: &[usize]) -> Option<RowSelection> {
    if local_offsets.is_empty() {
        return None;
    }
    if local_offsets.len() == rg_rows
        && local_offsets.first().copied() == Some(0)
        && local_offsets.last().copied() == Some(rg_rows - 1)
    {
        return None;
    }
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    for &off in local_offsets {
        if let Some(last) = ranges.last_mut()
            && last.end == off
        {
            last.end += 1;
        } else {
            ranges.push(off..off + 1);
        }
    }
    Some(RowSelection::from_consecutive_ranges(
        ranges.into_iter(),
        rg_rows,
    ))
}

fn build_rg_window_offsets_and_selection(
    rg_start: u64,
    rg_rows_usize: usize,
    rg_surviving: Option<&[u32]>,
    win_start: usize,
    win_len: usize,
) -> Result<(Vec<u32>, Option<RowSelection>)> {
    if let Some(slice) = rg_surviving {
        let win_offsets = slice[win_start..win_start + win_len].to_vec();
        let mut local_offsets = Vec::with_capacity(win_len);
        for &off in &win_offsets {
            let local = usize::try_from(u64::from(off).saturating_sub(rg_start)).map_err(|_| {
                LakeDiffError::InvalidContract("local RG row offset exceeds usize".to_owned())
            })?;
            local_offsets.push(local);
        }
        let sel = build_single_rg_selection(rg_rows_usize, &local_offsets);
        Ok((win_offsets, sel))
    } else {
        let mut win_offsets = Vec::with_capacity(win_len);
        for i in 0..win_len {
            let off = u32::try_from(rg_start + win_start as u64 + i as u64)
                .map_err(|_| LakeDiffError::InvalidContract("row offset exceeds u32".to_owned()))?;
            win_offsets.push(off);
        }
        let sel = if win_start == 0 && win_len == rg_rows_usize {
            None
        } else {
            Some(RowSelection::from_consecutive_ranges(
                std::iter::once(win_start..win_start + win_len),
                rg_rows_usize,
            ))
        };
        Ok((win_offsets, sel))
    }
}

fn find_col_in_plan<'a>(
    plan: &'a ParquetProjectionPlan,
    source_name: &str,
) -> Option<&'a ProjectedColSource> {
    plan.target_names
        .iter()
        .position(|n| n == source_name)
        .map(|idx| &plan.sources[idx])
}

fn est_col_row_bytes_in_rg(
    pq_meta: &parquet::file::metadata::ParquetMetaData,
    rg_idx: usize,
    root_name: &str,
    rg_rows: u64,
) -> usize {
    let schema_descr = pq_meta.file_metadata().schema_descr();
    let leaf_cols = schema_descr.columns();
    let rg = pq_meta.row_group(rg_idx);
    let mut uncomp = 0_u64;
    for (leaf_idx, col_chunk) in rg.columns().iter().enumerate() {
        if leaf_cols
            .get(leaf_idx)
            .and_then(|c| c.path().parts().first())
            .is_some_and(|r| r == root_name)
        {
            uncomp =
                uncomp.saturating_add(u64::try_from(col_chunk.uncompressed_size()).unwrap_or(0));
        }
    }
    usize::try_from(uncomp / rg_rows.max(1))
        .unwrap_or(64)
        .max(16)
}

struct PathBWindowAcc {
    acc: ColumnMajorAccumulator,
    pk_hashes: Vec<u128>,
    val_acc: Vec<u128>,
    extra_canon: u64,
}

impl PathBWindowAcc {
    fn new() -> Self {
        Self {
            acc: ColumnMajorAccumulator::default(),
            pk_hashes: Vec::new(),
            val_acc: Vec::new(),
            extra_canon: 0,
        }
    }

    fn reset_window(&mut self, w: usize) {
        self.pk_hashes.resize(w, ROW_INIT_SEED);
        self.pk_hashes.fill(ROW_INIT_SEED);
        self.val_acc.resize(w, ROW_INIT_SEED);
        self.val_acc.fill(ROW_INIT_SEED);
        self.extra_canon = 0;
    }

    fn fold_default(&mut self, is_key: bool, w: usize, scalar: &DefaultScalar, seed: u128) {
        let Self {
            pk_hashes,
            val_acc,
            extra_canon,
            ..
        } = self;
        let target = if is_key {
            &mut pk_hashes[..w]
        } else {
            &mut val_acc[..w]
        };
        ColumnMajorAccumulator::fold_default_into(target, scalar, seed, extra_canon);
    }

    fn fold_single_default(
        &mut self,
        is_key: bool,
        w: usize,
        target_dt: &DataType,
        scalar: &DefaultScalar,
        seed: u128,
    ) -> Result<()> {
        let single_arr = build_constant_array(target_dt, scalar, 1)?;
        let Self {
            pk_hashes,
            val_acc,
            extra_canon,
            ..
        } = self;
        let target = if is_key {
            &mut pk_hashes[..w]
        } else {
            &mut val_acc[..w]
        };
        ColumnMajorAccumulator::fold_single_element_array_into(
            target,
            single_arr.as_ref(),
            seed,
            extra_canon,
        )
    }

    fn fold_array_slice(
        &mut self,
        is_key: bool,
        start: usize,
        arr: &dyn Array,
        seed: u128,
    ) -> Result<()> {
        let len = arr.len();
        let Self {
            acc,
            pk_hashes,
            val_acc,
            ..
        } = self;
        let target = if is_key {
            &mut pk_hashes[start..start + len]
        } else {
            &mut val_acc[start..start + len]
        };
        acc.fold_array_into(target, arr, seed)
    }

    fn finish_window_chunks(
        &mut self,
        file_idx: u32,
        win_offsets: &[u32],
    ) -> Vec<HashedBatchChunk> {
        let w = win_offsets.len();
        let mut window_canon = self
            .acc
            .take_canonicalized_float_count()
            .saturating_add(std::mem::take(&mut self.extra_canon));
        let mut chunks = Vec::with_capacity(w.div_ceil(8192).max(1));
        for chunk_start in (0..w).step_by(8192) {
            let chunk_end = (chunk_start + 8192).min(w);
            let mut records = Vec::with_capacity(chunk_end - chunk_start);
            for i in chunk_start..chunk_end {
                records.push(InFlightRecord {
                    pk_hash: self.pk_hashes[i],
                    val_hash: fold_u128_to_u64(self.val_acc[i]),
                    loc: RowLoc {
                        file_idx,
                        row_offset: win_offsets[i],
                    },
                });
            }
            chunks.push(HashedBatchChunk {
                records,
                canonicalized_float_count: std::mem::take(&mut window_canon),
            });
        }
        chunks
    }
}

#[allow(clippy::too_many_arguments)]
async fn scan_ducklake_data_file_hashed(
    df: &ResolvedDataFile,
    snapshot_id: i64,
    opts: &ScanOptions,
    max_readers: usize,
    est_row_bytes: usize,
    use_one_col: bool,
    hash_plan: &Arc<CompiledHashPlan>,
    requested_names: &[String],
    top_columns: &[DuckLakeColumn],
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
    initial_defaults: &BTreeMap<String, DefaultScalar>,
    name_mappings: &[DuckLakeNameMappingEntry],
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<()> {
    let surviving_opt = get_or_compute_surviving_offsets(df, snapshot_id).await?;
    if let Some(ref surviving) = surviving_opt
        && surviving.is_empty()
    {
        return Ok(());
    }

    let need_page_index = surviving_opt.is_some() || !opts.page_index_columns.is_empty();
    let base_meta = if need_page_index {
        get_or_load_page_index_meta(df).await?
    } else {
        get_or_load_footer_meta(df).await?
    };

    let proj_plan = plan_parquet_projection(
        base_meta.schema(),
        base_meta.metadata().file_metadata().schema_descr(),
        df.mapping_id,
        name_mappings,
        requested_names,
        top_columns,
        children_by_parent,
        initial_defaults,
    )?;

    if is_remote_uri(&df.resolved_path) {
        let (store, location) = get_or_load_remote_target(df).await?;
        scan_remote_ducklake_file_hashed(
            df,
            store,
            location,
            base_meta,
            proj_plan,
            surviving_opt,
            opts,
            max_readers,
            est_row_bytes,
            use_one_col,
            hash_plan,
            tx,
        )
        .await
    } else {
        let df_clone = df.clone();
        let opts_clone = opts.clone();
        let hash_plan_clone = Arc::clone(hash_plan);
        let tx_clone = tx.clone();

        tokio::task::spawn_blocking(move || {
            scan_local_ducklake_file_hashed(
                &df_clone,
                base_meta,
                proj_plan,
                surviving_opt,
                &opts_clone,
                max_readers,
                est_row_bytes,
                use_one_col,
                &hash_plan_clone,
                &tx_clone,
            )
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("DuckLake local hashed scan failed: {e}")))?
    }
}

fn collect_rg_active_offsets(
    pq_meta: &parquet::file::metadata::ParquetMetaData,
    surviving_opt: Option<&[u32]>,
    skip_rgs: Option<&HashSet<usize>>,
    file: &str,
) -> Result<Vec<u32>> {
    let mut offsets = Vec::new();
    let mut rg_start = 0_u64;
    for (rg_idx, rg) in pq_meta.row_groups().iter().enumerate() {
        let rg_rows = row_group_rows(rg, file)?;
        let this_start = rg_start;
        rg_start = rg_start.saturating_add(rg_rows);
        if skip_rgs.is_some_and(|s| s.contains(&rg_idx)) || rg_rows == 0 {
            continue;
        }
        if let Some(slice) = resolve_rg_surviving_slice(surviving_opt, this_start, rg_rows) {
            offsets.extend_from_slice(slice);
        } else {
            for i in 0..rg_rows {
                let off = u32::try_from(this_start + i).map_err(|_| {
                    LakeDiffError::InvalidContract("row offset exceeds u32".to_owned())
                })?;
                offsets.push(off);
            }
        }
    }
    Ok(offsets)
}

#[allow(clippy::too_many_arguments)]
fn scan_local_ducklake_file_hashed(
    df: &ResolvedDataFile,
    base_meta: Arc<ArrowReaderMetadata>,
    proj_plan: ParquetProjectionPlan,
    surviving_opt: Option<Vec<u32>>,
    opts: &ScanOptions,
    max_readers: usize,
    est_row_bytes: usize,
    use_one_col: bool,
    hash_plan: &CompiledHashPlan,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<()> {
    let p = Path::new(&df.resolved_path);
    let mut observer = opts.batch_observer.as_ref().map(|f| f.new_worker());
    let mut state = PathBWindowAcc::new();
    let skip_rgs = opts.skip_row_groups.get(&df.file_idx);

    let res = if use_one_col {
        scan_local_path_b(
            df,
            p,
            &base_meta,
            &proj_plan,
            surviving_opt.as_deref(),
            skip_rgs,
            opts,
            hash_plan,
            &mut state,
            &mut observer,
            tx,
        )
    } else {
        scan_local_path_a(
            df,
            p,
            &base_meta,
            &proj_plan,
            surviving_opt.as_deref(),
            skip_rgs,
            opts,
            max_readers,
            est_row_bytes,
            hash_plan,
            &mut state.acc,
            &mut observer,
            tx,
        )
    };

    if let Some(obs) = observer {
        obs.finish();
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn emit_local_hashed_batch(
    acc: &mut ColumnMajorAccumulator,
    hash_plan: &CompiledHashPlan,
    batch: &RecordBatch,
    file_idx: u32,
    row_origin: &RowOffsetOrigin,
    observer: &mut Option<Box<dyn WorkerBatchObserver>>,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<bool> {
    if let Some(obs) = observer.as_deref_mut() {
        obs.observe_batch(batch);
    }
    let mut records = Vec::with_capacity(batch.num_rows());
    acc.hash_batch_into_records(hash_plan, batch, file_idx, row_origin, &mut records)?;
    let canon = acc.take_canonicalized_float_count();
    Ok(tx
        .blocking_send(Ok(HashedBatchChunk {
            records,
            canonicalized_float_count: canon,
        }))
        .is_ok())
}

#[allow(clippy::too_many_arguments)]
fn scan_local_path_a(
    df: &ResolvedDataFile,
    p: &Path,
    base_meta: &ArrowReaderMetadata,
    proj_plan: &ParquetProjectionPlan,
    surviving_opt: Option<&[u32]>,
    skip_rgs: Option<&HashSet<usize>>,
    opts: &ScanOptions,
    max_readers: usize,
    est_row_bytes: usize,
    hash_plan: &CompiledHashPlan,
    acc: &mut ColumnMajorAccumulator,
    observer: &mut Option<Box<dyn WorkerBatchObserver>>,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<()> {
    let pq_meta = base_meta.metadata();
    let batch_size =
        opts.budget
            .scan_batch_size(est_row_bytes, max_readers, opts.scan_budget_bytes);

    if proj_plan.parquet_root_indices.is_empty() {
        let offsets =
            collect_rg_active_offsets(pq_meta, surviving_opt, skip_rgs, &df.resolved_path)?;
        for chunk in offsets.chunks(batch_size.max(1)) {
            if tx.is_closed() {
                break;
            }
            let batch =
                assemble_projected_batch(proj_plan, None, chunk.len(), df.row_id_start, chunk)?;
            let origin = RowOffsetOrigin::Explicit(chunk.to_vec());
            if !emit_local_hashed_batch(acc, hash_plan, &batch, df.file_idx, &origin, observer, tx)?
            {
                break;
            }
        }
        return Ok(());
    }

    let phys_names = projected_root_names(proj_plan, pq_meta.file_metadata().schema_descr());
    let hinted_meta = apply_schema_hint_to_meta(base_meta, Some(&phys_names));
    let schema_descr = hinted_meta.metadata().file_metadata().schema_descr();
    let proj = ProjectionMask::roots(schema_descr, proj_plan.parquet_root_indices.clone());

    if skip_rgs.is_none_or(HashSet::is_empty) {
        let file = File::open(p)?;
        let mut builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, hinted_meta)
            .with_projection(proj)
            .with_batch_size(batch_size);
        let explicit_offsets = if let Some(surviving) = surviving_opt {
            let Some(rg_plan) =
                build_row_group_selection(builder.metadata(), surviving, &df.resolved_path)?
            else {
                return Ok(());
            };
            builder = builder
                .with_row_groups(rg_plan.selected_row_groups)
                .with_row_selection(rg_plan.selection);
            Some(rg_plan.valid_offsets)
        } else {
            None
        };
        let reader = builder
            .build()
            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;
        let mut cursor = 0_usize;
        let mut cur_offset = 0_u32;
        for batch_res in reader {
            if tx.is_closed() {
                break;
            }
            let raw_batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            let n = raw_batch.num_rows();
            if n == 0 {
                continue;
            }
            let (row_origin, row_offs_vec) = if let Some(ref valid) = explicit_offsets {
                let end = cursor.checked_add(n).ok_or_else(|| {
                    LakeDiffError::Parquet("scanned row count overflowed selection".to_owned())
                })?;
                if end > valid.len() {
                    return Err(LakeDiffError::Parquet(format!(
                        "scanned batch yielded {end} rows, exceeding selected {}",
                        valid.len()
                    )));
                }
                let slice = valid[cursor..end].to_vec();
                cursor = end;
                (RowOffsetOrigin::Explicit(slice.clone()), slice)
            } else {
                let offs: Vec<u32> = (0..n).map(|i| cur_offset + i as u32).collect();
                let origin = RowOffsetOrigin::Contiguous(cur_offset);
                cur_offset = cur_offset.saturating_add(u32::try_from(n).unwrap_or(u32::MAX));
                (origin, offs)
            };
            let out_batch = assemble_projected_batch(
                proj_plan,
                Some(&raw_batch),
                n,
                df.row_id_start,
                &row_offs_vec,
            )?;
            if !emit_local_hashed_batch(
                acc,
                hash_plan,
                &out_batch,
                df.file_idx,
                &row_origin,
                observer,
                tx,
            )? {
                break;
            }
        }
        return Ok(());
    }

    let mut rg_start = 0_u64;
    for (rg_idx, rg) in pq_meta.row_groups().iter().enumerate() {
        let rg_rows = row_group_rows(rg, &df.resolved_path)?;
        let this_rg_start = rg_start;
        rg_start = rg_start.saturating_add(rg_rows);
        if skip_rgs.is_some_and(|s| s.contains(&rg_idx)) || rg_rows == 0 {
            continue;
        }
        if tx.is_closed() {
            break;
        }
        let rg_surviving = resolve_rg_surviving_slice(surviving_opt, this_rg_start, rg_rows);
        if rg_surviving.is_some_and(<[u32]>::is_empty) {
            continue;
        }
        let rg_rows_usize = usize::try_from(rg_rows).unwrap_or(usize::MAX);
        let file = File::open(p)?;
        let mut builder =
            ParquetRecordBatchReaderBuilder::new_with_metadata(file, hinted_meta.clone())
                .with_projection(proj.clone())
                .with_row_groups(vec![rg_idx])
                .with_batch_size(batch_size);
        if let Some(slice) = rg_surviving {
            let mut local_offs = Vec::with_capacity(slice.len());
            for &off in slice {
                local_offs.push(usize::try_from(u64::from(off) - this_rg_start).unwrap_or(0));
            }
            if let Some(sel) = build_single_rg_selection(rg_rows_usize, &local_offs) {
                builder = builder.with_row_selection(sel);
            }
        }
        let reader = builder
            .build()
            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;
        let mut cursor = 0_usize;
        let mut cur_offset = u32::try_from(this_rg_start).unwrap_or(u32::MAX);
        for batch_res in reader {
            if tx.is_closed() {
                break;
            }
            let raw_batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            let n = raw_batch.num_rows();
            if n == 0 {
                continue;
            }
            let (row_origin, row_offs_vec) = if let Some(slice) = rg_surviving {
                let end = cursor + n;
                if end > slice.len() {
                    return Err(LakeDiffError::Parquet(format!(
                        "scanned RG batch yielded {end} rows, exceeding selected {}",
                        slice.len()
                    )));
                }
                let batch_offs = slice[cursor..end].to_vec();
                cursor = end;
                (RowOffsetOrigin::Explicit(batch_offs.clone()), batch_offs)
            } else {
                let offs: Vec<u32> = (0..n).map(|i| cur_offset + i as u32).collect();
                let origin = RowOffsetOrigin::Contiguous(cur_offset);
                cur_offset = cur_offset.saturating_add(u32::try_from(n).unwrap_or(u32::MAX));
                (origin, offs)
            };
            let out_batch = assemble_projected_batch(
                proj_plan,
                Some(&raw_batch),
                n,
                df.row_id_start,
                &row_offs_vec,
            )?;
            if !emit_local_hashed_batch(
                acc,
                hash_plan,
                &out_batch,
                df.file_idx,
                &row_origin,
                observer,
                tx,
            )? {
                break;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scan_local_path_b(
    df: &ResolvedDataFile,
    p: &Path,
    base_meta: &ArrowReaderMetadata,
    proj_plan: &ParquetProjectionPlan,
    surviving_opt: Option<&[u32]>,
    skip_rgs: Option<&HashSet<usize>>,
    opts: &ScanOptions,
    hash_plan: &CompiledHashPlan,
    state: &mut PathBWindowAcc,
    observer: &mut Option<Box<dyn WorkerBatchObserver>>,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<()> {
    let pq_meta = base_meta.metadata();
    let schema_descr = pq_meta.file_metadata().schema_descr();
    let root_fields = schema_descr.root_schema().get_fields();
    let mut rg_start = 0_u64;

    for (rg_idx, rg) in pq_meta.row_groups().iter().enumerate() {
        let rg_rows = row_group_rows(rg, &df.resolved_path)?;
        let this_rg_start = rg_start;
        rg_start = rg_start.saturating_add(rg_rows);
        if skip_rgs.is_some_and(|s| s.contains(&rg_idx)) {
            continue;
        }
        if rg_rows == 0 {
            continue;
        }
        if tx.is_closed() {
            break;
        }

        let rg_surviving = resolve_rg_surviving_slice(surviving_opt, this_rg_start, rg_rows);
        let rg_active_rows = match rg_surviving {
            Some(slice) => slice.len(),
            None => usize::try_from(rg_rows).unwrap_or(usize::MAX),
        };
        if rg_active_rows == 0 {
            continue;
        }
        let rg_rows_usize = usize::try_from(rg_rows).unwrap_or(usize::MAX);

        match reserve_path_b_window(rg_active_rows, opts) {
            PathBWindowPlan::Windowed { window_rows, guard } => {
                let _guard = guard;
                if window_rows == 0 {
                    continue;
                }
                for win_start in (0..rg_active_rows).step_by(window_rows) {
                    if tx.is_closed() {
                        return Ok(());
                    }
                    let w = (rg_active_rows - win_start).min(window_rows);
                    let (win_offsets, win_selection) = build_rg_window_offsets_and_selection(
                        this_rg_start,
                        rg_rows_usize,
                        rg_surviving,
                        win_start,
                        w,
                    )?;
                    if let Some(obs) = observer.as_deref_mut() {
                        obs.observe_row_count(w);
                    }
                    state.reset_window(w);

                    let col_iter = hash_plan
                        .key_columns
                        .iter()
                        .map(|c| (true, c))
                        .chain(hash_plan.value_columns.iter().map(|c| (false, c)));

                    for (is_key, hash_col) in col_iter {
                        if tx.is_closed() {
                            return Ok(());
                        }
                        match &hash_col.source {
                            CompiledColumnSource::Default(scalar) => {
                                state.fold_default(is_key, w, scalar, hash_col.col_ordinal_seed);
                            }
                            CompiledColumnSource::Column {
                                source_name,
                                missing_fallback,
                            } => match find_col_in_plan(proj_plan, source_name) {
                                None => match missing_fallback {
                                    Some(scalar) => {
                                        state.fold_default(
                                            is_key,
                                            w,
                                            scalar,
                                            hash_col.col_ordinal_seed,
                                        );
                                    }
                                    None => {
                                        return Err(LakeDiffError::SchemaIncompatible(format!(
                                            "expected column `{source_name}` (canonical `{}`) missing from DuckLake projection",
                                            hash_col.canonical_name
                                        )));
                                    }
                                },
                                Some(ProjectedColSource::Default {
                                    target_field,
                                    scalar,
                                }) => {
                                    state.fold_single_default(
                                        is_key,
                                        w,
                                        target_field.data_type(),
                                        scalar,
                                        hash_col.col_ordinal_seed,
                                    )?;
                                    if let Some(obs) = observer.as_deref_mut() {
                                        let obs_arr = build_constant_array(
                                            target_field.data_type(),
                                            scalar,
                                            w,
                                        )?;
                                        obs.observe_column(source_name, obs_arr.as_ref());
                                    }
                                }
                                Some(ProjectedColSource::RowId) => {
                                    if let Some(pq_name) =
                                        proj_plan.internal_row_id_parquet_name.as_deref()
                                    {
                                        let root_idx = root_fields
                                            .iter()
                                            .position(|f| f.name() == pq_name)
                                            .ok_or_else(|| {
                                                LakeDiffError::Parquet(format!(
                                                    "row_id column `{pq_name}` missing in Parquet schema"
                                                ))
                                            })?;
                                        let est_col_bytes = est_col_row_bytes_in_rg(
                                            pq_meta, rg_idx, pq_name, rg_rows,
                                        );
                                        let col_batch_size = opts
                                            .budget
                                            .scan_batch_size(
                                                est_col_bytes,
                                                1,
                                                opts.scan_budget_bytes,
                                            )
                                            .clamp(1, w);
                                        let file = File::open(p)?;
                                        let hinted_meta = apply_schema_hint_to_meta(
                                            base_meta,
                                            Some(&[pq_name.to_owned()]),
                                        );
                                        let proj = ProjectionMask::roots(
                                            hinted_meta.metadata().file_metadata().schema_descr(),
                                            [root_idx],
                                        );
                                        let mut builder =
                                            ParquetRecordBatchReaderBuilder::new_with_metadata(
                                                file,
                                                hinted_meta,
                                            )
                                            .with_projection(proj)
                                            .with_row_groups(vec![rg_idx])
                                            .with_batch_size(col_batch_size);
                                        if let Some(sel) = win_selection.clone() {
                                            builder = builder.with_row_selection(sel);
                                        }
                                        let reader = builder.build().map_err(|e| {
                                            LakeDiffError::Parquet(format!("{}: {e}", p.display()))
                                        })?;
                                        let mut cursor = 0_usize;
                                        for batch_res in reader {
                                            if tx.is_closed() {
                                                return Ok(());
                                            }
                                            let raw_batch = batch_res.map_err(|e| {
                                                LakeDiffError::Parquet(e.to_string())
                                            })?;
                                            let n = raw_batch.num_rows();
                                            if n == 0 {
                                                continue;
                                            }
                                            if cursor + n > w {
                                                return Err(LakeDiffError::Parquet(format!(
                                                    "Path B row_id column yielded {} rows, exceeding window {w}",
                                                    cursor + n
                                                )));
                                            }
                                            let arr = extract_row_id_array(
                                                Some(&raw_batch),
                                                Some(pq_name),
                                                df.row_id_start,
                                                &win_offsets[cursor..cursor + n],
                                            );
                                            if let Some(obs) = observer.as_deref_mut() {
                                                obs.observe_column(source_name, &arr);
                                            }
                                            state.fold_array_slice(
                                                is_key,
                                                cursor,
                                                &arr,
                                                hash_col.col_ordinal_seed,
                                            )?;
                                            cursor += n;
                                        }
                                        if cursor != w {
                                            return Err(LakeDiffError::Parquet(format!(
                                                "Path B row_id column yielded {cursor} rows, expected {w}"
                                            )));
                                        }
                                    } else {
                                        let arr = extract_row_id_array(
                                            None,
                                            None,
                                            df.row_id_start,
                                            &win_offsets,
                                        );
                                        if let Some(obs) = observer.as_deref_mut() {
                                            obs.observe_column(source_name, &arr);
                                        }
                                        state.fold_array_slice(
                                            is_key,
                                            0,
                                            &arr,
                                            hash_col.col_ordinal_seed,
                                        )?;
                                    }
                                }
                                Some(ProjectedColSource::Parquet {
                                    parquet_col_name,
                                    target_field,
                                }) => {
                                    let root_idx = root_fields
                                        .iter()
                                        .position(|f| f.name() == parquet_col_name)
                                        .ok_or_else(|| {
                                            LakeDiffError::Parquet(format!(
                                                "projected column `{parquet_col_name}` missing in Parquet schema"
                                            ))
                                        })?;
                                    let est_col_bytes = est_col_row_bytes_in_rg(
                                        pq_meta,
                                        rg_idx,
                                        parquet_col_name,
                                        rg_rows,
                                    );
                                    let col_batch_size = opts
                                        .budget
                                        .scan_batch_size(est_col_bytes, 1, opts.scan_budget_bytes)
                                        .clamp(1, w);
                                    let file = File::open(p)?;
                                    let hinted_meta = apply_schema_hint_to_meta(
                                        base_meta,
                                        Some(std::slice::from_ref(parquet_col_name)),
                                    );
                                    let proj = ProjectionMask::roots(
                                        hinted_meta.metadata().file_metadata().schema_descr(),
                                        [root_idx],
                                    );
                                    let mut builder =
                                        ParquetRecordBatchReaderBuilder::new_with_metadata(
                                            file,
                                            hinted_meta,
                                        )
                                        .with_projection(proj)
                                        .with_row_groups(vec![rg_idx])
                                        .with_batch_size(col_batch_size);
                                    if let Some(sel) = win_selection.clone() {
                                        builder = builder.with_row_selection(sel);
                                    }
                                    let reader = builder.build().map_err(|e| {
                                        LakeDiffError::Parquet(format!("{}: {e}", p.display()))
                                    })?;
                                    let mut cursor = 0_usize;
                                    for batch_res in reader {
                                        if tx.is_closed() {
                                            return Ok(());
                                        }
                                        let raw_batch = batch_res
                                            .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                                        let n = raw_batch.num_rows();
                                        if n == 0 {
                                            continue;
                                        }
                                        if cursor + n > w {
                                            return Err(LakeDiffError::Parquet(format!(
                                                "Path B column `{parquet_col_name}` yielded {} rows, exceeding window {w}",
                                                cursor + n
                                            )));
                                        }
                                        let col_arr = raw_batch
                                            .column_by_name(parquet_col_name)
                                            .ok_or_else(|| {
                                                LakeDiffError::Parquet(format!(
                                                    "projected column `{parquet_col_name}` missing in decoded batch"
                                                ))
                                            })?;
                                        let widened = widen_array_if_needed(
                                            Arc::clone(col_arr),
                                            target_field.data_type(),
                                        )?;
                                        if let Some(obs) = observer.as_deref_mut() {
                                            obs.observe_column(source_name, widened.as_ref());
                                        }
                                        state.fold_array_slice(
                                            is_key,
                                            cursor,
                                            widened.as_ref(),
                                            hash_col.col_ordinal_seed,
                                        )?;
                                        cursor += n;
                                    }
                                    if cursor != w {
                                        return Err(LakeDiffError::Parquet(format!(
                                            "Path B column `{parquet_col_name}` yielded {cursor} rows, expected {w}"
                                        )));
                                    }
                                }
                            },
                        }
                    }

                    for chunk in state.finish_window_chunks(df.file_idx, &win_offsets) {
                        if tx.blocking_send(Ok(chunk)).is_err() {
                            return Ok(());
                        }
                    }
                }
            }
            PathBWindowPlan::FallbackBoundedMultiCol { batch_size } => {
                if proj_plan.parquet_root_indices.is_empty() {
                    let (rg_offsets, _) = build_rg_window_offsets_and_selection(
                        this_rg_start,
                        rg_rows_usize,
                        rg_surviving,
                        0,
                        rg_active_rows,
                    )?;
                    for chunk in rg_offsets.chunks(batch_size.max(1)) {
                        if tx.is_closed() {
                            return Ok(());
                        }
                        let batch = assemble_projected_batch(
                            proj_plan,
                            None,
                            chunk.len(),
                            df.row_id_start,
                            chunk,
                        )?;
                        let origin = RowOffsetOrigin::Explicit(chunk.to_vec());
                        if !emit_local_hashed_batch(
                            &mut state.acc,
                            hash_plan,
                            &batch,
                            df.file_idx,
                            &origin,
                            observer,
                            tx,
                        )? {
                            return Ok(());
                        }
                    }
                    continue;
                }

                let phys_names = projected_root_names(proj_plan, schema_descr);
                let hinted_meta = apply_schema_hint_to_meta(base_meta, Some(&phys_names));
                let hinted_descr = hinted_meta.metadata().file_metadata().schema_descr();
                let proj =
                    ProjectionMask::roots(hinted_descr, proj_plan.parquet_root_indices.clone());
                let file = File::open(p)?;
                let mut builder =
                    ParquetRecordBatchReaderBuilder::new_with_metadata(file, hinted_meta)
                        .with_projection(proj)
                        .with_row_groups(vec![rg_idx])
                        .with_batch_size(batch_size.max(1));
                if let Some(slice) = rg_surviving {
                    let mut local_offs = Vec::with_capacity(slice.len());
                    for &off in slice {
                        local_offs
                            .push(usize::try_from(u64::from(off) - this_rg_start).unwrap_or(0));
                    }
                    if let Some(sel) = build_single_rg_selection(rg_rows_usize, &local_offs) {
                        builder = builder.with_row_selection(sel);
                    }
                }
                let reader = builder
                    .build()
                    .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;
                let mut cursor = 0_usize;
                let mut cur_offset = u32::try_from(this_rg_start).unwrap_or(u32::MAX);
                for batch_res in reader {
                    if tx.is_closed() {
                        return Ok(());
                    }
                    let raw_batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                    let n = raw_batch.num_rows();
                    if n == 0 {
                        continue;
                    }
                    let (row_origin, row_offs_vec) = if let Some(slice) = rg_surviving {
                        let end = cursor + n;
                        if end > slice.len() {
                            return Err(LakeDiffError::Parquet(format!(
                                "Fallback multi-col yielded {end} rows, exceeding selected {}",
                                slice.len()
                            )));
                        }
                        let batch_offs = slice[cursor..end].to_vec();
                        cursor = end;
                        (RowOffsetOrigin::Explicit(batch_offs.clone()), batch_offs)
                    } else {
                        let offs: Vec<u32> = (0..n).map(|i| cur_offset + i as u32).collect();
                        let origin = RowOffsetOrigin::Contiguous(cur_offset);
                        cur_offset =
                            cur_offset.saturating_add(u32::try_from(n).unwrap_or(u32::MAX));
                        (origin, offs)
                    };
                    let out_batch = assemble_projected_batch(
                        proj_plan,
                        Some(&raw_batch),
                        n,
                        df.row_id_start,
                        &row_offs_vec,
                    )?;
                    if !emit_local_hashed_batch(
                        &mut state.acc,
                        hash_plan,
                        &out_batch,
                        df.file_idx,
                        &row_origin,
                        observer,
                        tx,
                    )? {
                        return Ok(());
                    }
                }
            }
        }
    }

    Ok(())
}

async fn emit_remote_hashed_batch(
    acc_slot: &mut Option<ColumnMajorAccumulator>,
    hash_plan: &Arc<CompiledHashPlan>,
    batch: RecordBatch,
    file_idx: u32,
    row_origin: RowOffsetOrigin,
    observer: &mut Option<Box<dyn WorkerBatchObserver>>,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<bool> {
    if let Some(obs) = observer.as_deref_mut() {
        obs.observe_batch(&batch);
    }
    let mut acc = acc_slot
        .take()
        .ok_or_else(|| LakeDiffError::External("missing accumulator".to_owned()))?;
    let plan = Arc::clone(hash_plan);
    let joined = tokio::task::spawn_blocking(move || {
        let mut records = Vec::with_capacity(batch.num_rows());
        let res = acc.hash_batch_into_records(&plan, &batch, file_idx, &row_origin, &mut records);
        let canon = acc.take_canonicalized_float_count();
        (
            acc,
            res.map(|()| HashedBatchChunk {
                records,
                canonicalized_float_count: canon,
            }),
        )
    })
    .await
    .map_err(|e| LakeDiffError::Io(std::io::Error::other(e)))?;

    *acc_slot = Some(joined.0);
    let chunk = joined.1?;
    Ok(tx.send(Ok(chunk)).await.is_ok())
}

#[allow(clippy::too_many_arguments)]
async fn scan_remote_ducklake_file_hashed(
    df: &ResolvedDataFile,
    store: Arc<dyn ObjectStore>,
    location: ObjectPath,
    base_meta: Arc<ArrowReaderMetadata>,
    proj_plan: ParquetProjectionPlan,
    surviving_opt: Option<Vec<u32>>,
    opts: &ScanOptions,
    max_readers: usize,
    est_row_bytes: usize,
    use_one_col: bool,
    hash_plan: &Arc<CompiledHashPlan>,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<()> {
    let mut observer = opts.batch_observer.as_ref().map(|f| f.new_worker());
    let skip_rgs = opts.skip_row_groups.get(&df.file_idx);

    let res = if use_one_col {
        scan_remote_path_b(
            df,
            &store,
            &location,
            &base_meta,
            &proj_plan,
            surviving_opt.as_deref(),
            skip_rgs,
            opts,
            hash_plan,
            &mut observer,
            tx,
        )
        .await
    } else {
        scan_remote_path_a(
            df,
            &store,
            &location,
            &base_meta,
            &proj_plan,
            surviving_opt.as_deref(),
            skip_rgs,
            opts,
            max_readers,
            est_row_bytes,
            hash_plan,
            &mut observer,
            tx,
        )
        .await
    };

    if let Some(obs) = observer {
        obs.finish();
    }
    res
}

#[allow(clippy::too_many_arguments)]
async fn scan_remote_path_a(
    df: &ResolvedDataFile,
    store: &Arc<dyn ObjectStore>,
    location: &ObjectPath,
    base_meta: &ArrowReaderMetadata,
    proj_plan: &ParquetProjectionPlan,
    surviving_opt: Option<&[u32]>,
    skip_rgs: Option<&HashSet<usize>>,
    opts: &ScanOptions,
    max_readers: usize,
    est_row_bytes: usize,
    hash_plan: &Arc<CompiledHashPlan>,
    observer: &mut Option<Box<dyn WorkerBatchObserver>>,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<()> {
    let pq_meta = base_meta.metadata();
    let batch_size =
        opts.budget
            .scan_batch_size(est_row_bytes, max_readers, opts.scan_budget_bytes);
    let mut acc_slot = Some(ColumnMajorAccumulator::default());

    if proj_plan.parquet_root_indices.is_empty() {
        let offsets =
            collect_rg_active_offsets(pq_meta, surviving_opt, skip_rgs, &df.resolved_path)?;
        for chunk in offsets.chunks(batch_size.max(1)) {
            if tx.is_closed() {
                break;
            }
            let batch =
                assemble_projected_batch(proj_plan, None, chunk.len(), df.row_id_start, chunk)?;
            let origin = RowOffsetOrigin::Explicit(chunk.to_vec());
            if !emit_remote_hashed_batch(
                &mut acc_slot,
                hash_plan,
                batch,
                df.file_idx,
                origin,
                observer,
                tx,
            )
            .await?
            {
                break;
            }
        }
        return Ok(());
    }

    let phys_names = projected_root_names(proj_plan, pq_meta.file_metadata().schema_descr());
    let hinted_meta = apply_schema_hint_to_meta(base_meta, Some(&phys_names));
    let schema_descr = hinted_meta.metadata().file_metadata().schema_descr();
    let proj = ProjectionMask::roots(schema_descr, proj_plan.parquet_root_indices.clone());
    let reader = ObjectStoreReader::new(Arc::clone(store), location.clone())
        .with_file_size(df.file_size_bytes);

    if skip_rgs.is_none_or(HashSet::is_empty) {
        let spawned = parquet::arrow::async_reader::SpawnedReader::new(reader, Handle::current());
        let mut builder = ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, hinted_meta)
            .with_projection(proj)
            .with_batch_size(batch_size);
        let explicit_offsets = if let Some(surviving) = surviving_opt {
            let Some(rg_plan) =
                build_row_group_selection(builder.metadata(), surviving, &df.resolved_path)?
            else {
                return Ok(());
            };
            builder = builder
                .with_row_groups(rg_plan.selected_row_groups)
                .with_row_selection(rg_plan.selection);
            Some(rg_plan.valid_offsets)
        } else {
            None
        };
        let mut stream = builder
            .build()
            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", df.resolved_path)))?;
        let mut cursor = 0_usize;
        let mut cur_offset = 0_u32;
        while let Some(batch_res) = stream.next().await {
            if tx.is_closed() {
                break;
            }
            let raw_batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            let n = raw_batch.num_rows();
            if n == 0 {
                continue;
            }
            let (row_origin, row_offs_vec) = if let Some(ref valid) = explicit_offsets {
                let end = cursor.checked_add(n).ok_or_else(|| {
                    LakeDiffError::Parquet("scanned row count overflowed selection".to_owned())
                })?;
                if end > valid.len() {
                    return Err(LakeDiffError::Parquet(format!(
                        "scanned batch yielded {end} rows, exceeding selected {}",
                        valid.len()
                    )));
                }
                let slice = valid[cursor..end].to_vec();
                cursor = end;
                (RowOffsetOrigin::Explicit(slice.clone()), slice)
            } else {
                let offs: Vec<u32> = (0..n).map(|i| cur_offset + i as u32).collect();
                let origin = RowOffsetOrigin::Contiguous(cur_offset);
                cur_offset = cur_offset.saturating_add(u32::try_from(n).unwrap_or(u32::MAX));
                (origin, offs)
            };
            let out_batch = assemble_projected_batch(
                proj_plan,
                Some(&raw_batch),
                n,
                df.row_id_start,
                &row_offs_vec,
            )?;
            if !emit_remote_hashed_batch(
                &mut acc_slot,
                hash_plan,
                out_batch,
                df.file_idx,
                row_origin,
                observer,
                tx,
            )
            .await?
            {
                break;
            }
        }
        return Ok(());
    }

    let mut rg_start = 0_u64;
    for (rg_idx, rg) in pq_meta.row_groups().iter().enumerate() {
        let rg_rows = row_group_rows(rg, &df.resolved_path)?;
        let this_rg_start = rg_start;
        rg_start = rg_start.saturating_add(rg_rows);
        if skip_rgs.is_some_and(|s| s.contains(&rg_idx)) || rg_rows == 0 {
            continue;
        }
        if tx.is_closed() {
            break;
        }
        let rg_surviving = resolve_rg_surviving_slice(surviving_opt, this_rg_start, rg_rows);
        if rg_surviving.is_some_and(<[u32]>::is_empty) {
            continue;
        }
        let rg_rows_usize = usize::try_from(rg_rows).unwrap_or(usize::MAX);
        let spawned =
            parquet::arrow::async_reader::SpawnedReader::new(reader.clone(), Handle::current());
        let mut builder =
            ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, hinted_meta.clone())
                .with_projection(proj.clone())
                .with_row_groups(vec![rg_idx])
                .with_batch_size(batch_size);
        if let Some(slice) = rg_surviving {
            let mut local_offs = Vec::with_capacity(slice.len());
            for &off in slice {
                local_offs.push(usize::try_from(u64::from(off) - this_rg_start).unwrap_or(0));
            }
            if let Some(sel) = build_single_rg_selection(rg_rows_usize, &local_offs) {
                builder = builder.with_row_selection(sel);
            }
        }
        let mut stream = builder
            .build()
            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", df.resolved_path)))?;
        let mut cursor = 0_usize;
        let mut cur_offset = u32::try_from(this_rg_start).unwrap_or(u32::MAX);
        while let Some(batch_res) = stream.next().await {
            if tx.is_closed() {
                break;
            }
            let raw_batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            let n = raw_batch.num_rows();
            if n == 0 {
                continue;
            }
            let (row_origin, row_offs_vec) = if let Some(slice) = rg_surviving {
                let end = cursor + n;
                if end > slice.len() {
                    return Err(LakeDiffError::Parquet(format!(
                        "scanned RG batch yielded {end} rows, exceeding selected {}",
                        slice.len()
                    )));
                }
                let batch_offs = slice[cursor..end].to_vec();
                cursor = end;
                (RowOffsetOrigin::Explicit(batch_offs.clone()), batch_offs)
            } else {
                let offs: Vec<u32> = (0..n).map(|i| cur_offset + i as u32).collect();
                let origin = RowOffsetOrigin::Contiguous(cur_offset);
                cur_offset = cur_offset.saturating_add(u32::try_from(n).unwrap_or(u32::MAX));
                (origin, offs)
            };
            let out_batch = assemble_projected_batch(
                proj_plan,
                Some(&raw_batch),
                n,
                df.row_id_start,
                &row_offs_vec,
            )?;
            if !emit_remote_hashed_batch(
                &mut acc_slot,
                hash_plan,
                out_batch,
                df.file_idx,
                row_origin,
                observer,
                tx,
            )
            .await?
            {
                break;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn scan_remote_path_b(
    df: &ResolvedDataFile,
    store: &Arc<dyn ObjectStore>,
    location: &ObjectPath,
    base_meta: &ArrowReaderMetadata,
    proj_plan: &ParquetProjectionPlan,
    surviving_opt: Option<&[u32]>,
    skip_rgs: Option<&HashSet<usize>>,
    opts: &ScanOptions,
    hash_plan: &Arc<CompiledHashPlan>,
    observer: &mut Option<Box<dyn WorkerBatchObserver>>,
    tx: &mpsc::Sender<Result<HashedBatchChunk>>,
) -> Result<()> {
    let pq_meta = base_meta.metadata();
    let schema_descr = pq_meta.file_metadata().schema_descr();
    let root_fields = schema_descr.root_schema().get_fields();
    let reader = ObjectStoreReader::new(Arc::clone(store), location.clone())
        .with_file_size(df.file_size_bytes);
    let mut state_slot = Some(PathBWindowAcc::new());
    let mut rg_start = 0_u64;

    for (rg_idx, rg) in pq_meta.row_groups().iter().enumerate() {
        let rg_rows = row_group_rows(rg, &df.resolved_path)?;
        let this_rg_start = rg_start;
        rg_start = rg_start.saturating_add(rg_rows);
        if skip_rgs.is_some_and(|s| s.contains(&rg_idx)) {
            continue;
        }
        if rg_rows == 0 {
            continue;
        }
        if tx.is_closed() {
            break;
        }

        let rg_surviving = resolve_rg_surviving_slice(surviving_opt, this_rg_start, rg_rows);
        let rg_active_rows = match rg_surviving {
            Some(slice) => slice.len(),
            None => usize::try_from(rg_rows).unwrap_or(usize::MAX),
        };
        if rg_active_rows == 0 {
            continue;
        }
        let rg_rows_usize = usize::try_from(rg_rows).unwrap_or(usize::MAX);

        match reserve_path_b_window(rg_active_rows, opts) {
            PathBWindowPlan::Windowed { window_rows, guard } => {
                let _guard = guard;
                if window_rows == 0 {
                    continue;
                }
                for win_start in (0..rg_active_rows).step_by(window_rows) {
                    if tx.is_closed() {
                        return Ok(());
                    }
                    let w = (rg_active_rows - win_start).min(window_rows);
                    let (win_offsets, win_selection) = build_rg_window_offsets_and_selection(
                        this_rg_start,
                        rg_rows_usize,
                        rg_surviving,
                        win_start,
                        w,
                    )?;
                    if let Some(obs) = observer.as_deref_mut() {
                        obs.observe_row_count(w);
                    }
                    if let Some(st) = state_slot.as_mut() {
                        st.reset_window(w);
                    }

                    let col_iter = hash_plan
                        .key_columns
                        .iter()
                        .map(|c| (true, c))
                        .chain(hash_plan.value_columns.iter().map(|c| (false, c)));

                    for (is_key, hash_col) in col_iter {
                        if tx.is_closed() {
                            return Ok(());
                        }
                        match &hash_col.source {
                            CompiledColumnSource::Default(scalar) => {
                                let mut st = state_slot.take().ok_or_else(|| {
                                    LakeDiffError::External("missing Path B state".to_owned())
                                })?;
                                let sc = scalar.clone();
                                let seed = hash_col.col_ordinal_seed;
                                let joined = tokio::task::spawn_blocking(move || {
                                    st.fold_default(is_key, w, &sc, seed);
                                    st
                                })
                                .await
                                .map_err(|e| LakeDiffError::Io(std::io::Error::other(e)))?;
                                state_slot = Some(joined);
                            }
                            CompiledColumnSource::Column {
                                source_name,
                                missing_fallback,
                            } => match find_col_in_plan(proj_plan, source_name) {
                                None => match missing_fallback {
                                    Some(scalar) => {
                                        let mut st = state_slot.take().ok_or_else(|| {
                                            LakeDiffError::External(
                                                "missing Path B state".to_owned(),
                                            )
                                        })?;
                                        let sc = scalar.clone();
                                        let seed = hash_col.col_ordinal_seed;
                                        let joined = tokio::task::spawn_blocking(move || {
                                            st.fold_default(is_key, w, &sc, seed);
                                            st
                                        })
                                        .await
                                        .map_err(|e| LakeDiffError::Io(std::io::Error::other(e)))?;
                                        state_slot = Some(joined);
                                    }
                                    None => {
                                        return Err(LakeDiffError::SchemaIncompatible(format!(
                                            "expected column `{source_name}` (canonical `{}`) missing from DuckLake projection",
                                            hash_col.canonical_name
                                        )));
                                    }
                                },
                                Some(ProjectedColSource::Default {
                                    target_field,
                                    scalar,
                                }) => {
                                    let mut st = state_slot.take().ok_or_else(|| {
                                        LakeDiffError::External("missing Path B state".to_owned())
                                    })?;
                                    let dt = target_field.data_type().clone();
                                    let sc = scalar.clone();
                                    let seed = hash_col.col_ordinal_seed;
                                    let joined = tokio::task::spawn_blocking(move || {
                                        let res = st.fold_single_default(is_key, w, &dt, &sc, seed);
                                        (st, res)
                                    })
                                    .await
                                    .map_err(|e| LakeDiffError::Io(std::io::Error::other(e)))?;
                                    state_slot = Some(joined.0);
                                    joined.1?;
                                    if let Some(obs) = observer.as_deref_mut() {
                                        let obs_arr = build_constant_array(
                                            target_field.data_type(),
                                            scalar,
                                            w,
                                        )?;
                                        obs.observe_column(source_name, obs_arr.as_ref());
                                    }
                                }
                                Some(ProjectedColSource::RowId) => {
                                    if let Some(pq_name) =
                                        proj_plan.internal_row_id_parquet_name.as_deref()
                                    {
                                        let root_idx = root_fields
                                            .iter()
                                            .position(|f| f.name() == pq_name)
                                            .ok_or_else(|| {
                                                LakeDiffError::Parquet(format!(
                                                    "row_id column `{pq_name}` missing in Parquet schema"
                                                ))
                                            })?;
                                        let est_col_bytes = est_col_row_bytes_in_rg(
                                            pq_meta, rg_idx, pq_name, rg_rows,
                                        );
                                        let col_batch_size = opts
                                            .budget
                                            .scan_batch_size(
                                                est_col_bytes,
                                                1,
                                                opts.scan_budget_bytes,
                                            )
                                            .clamp(1, w);
                                        let hinted_meta = apply_schema_hint_to_meta(
                                            base_meta,
                                            Some(&[pq_name.to_owned()]),
                                        );
                                        let proj = ProjectionMask::roots(
                                            hinted_meta.metadata().file_metadata().schema_descr(),
                                            [root_idx],
                                        );
                                        let spawned =
                                            parquet::arrow::async_reader::SpawnedReader::new(
                                                reader.clone(),
                                                Handle::current(),
                                            );
                                        let mut builder =
                                            ParquetRecordBatchStreamBuilder::new_with_metadata(
                                                spawned,
                                                hinted_meta,
                                            )
                                            .with_projection(proj)
                                            .with_row_groups(vec![rg_idx])
                                            .with_batch_size(col_batch_size);
                                        if let Some(sel) = win_selection.clone() {
                                            builder = builder.with_row_selection(sel);
                                        }
                                        let mut stream = builder.build().map_err(|e| {
                                            LakeDiffError::Parquet(format!(
                                                "{}: {e}",
                                                df.resolved_path
                                            ))
                                        })?;
                                        let mut cursor = 0_usize;
                                        while let Some(batch_res) = stream.next().await {
                                            if tx.is_closed() {
                                                return Ok(());
                                            }
                                            let raw_batch = batch_res.map_err(|e| {
                                                LakeDiffError::Parquet(e.to_string())
                                            })?;
                                            let n = raw_batch.num_rows();
                                            if n == 0 {
                                                continue;
                                            }
                                            if cursor + n > w {
                                                return Err(LakeDiffError::Parquet(format!(
                                                    "Path B row_id column yielded {} rows, exceeding window {w}",
                                                    cursor + n
                                                )));
                                            }
                                            let arr = extract_row_id_array(
                                                Some(&raw_batch),
                                                Some(pq_name),
                                                df.row_id_start,
                                                &win_offsets[cursor..cursor + n],
                                            );
                                            if let Some(obs) = observer.as_deref_mut() {
                                                obs.observe_column(source_name, &arr);
                                            }
                                            let mut st = state_slot.take().ok_or_else(|| {
                                                LakeDiffError::External(
                                                    "missing Path B state".to_owned(),
                                                )
                                            })?;
                                            let seed = hash_col.col_ordinal_seed;
                                            let start_cur = cursor;
                                            let joined = tokio::task::spawn_blocking(move || {
                                                let res = st.fold_array_slice(
                                                    is_key, start_cur, &arr, seed,
                                                );
                                                (st, res)
                                            })
                                            .await
                                            .map_err(|e| {
                                                LakeDiffError::Io(std::io::Error::other(e))
                                            })?;
                                            state_slot = Some(joined.0);
                                            joined.1?;
                                            cursor += n;
                                        }
                                        if cursor != w {
                                            return Err(LakeDiffError::Parquet(format!(
                                                "Path B row_id column yielded {cursor} rows, expected {w}"
                                            )));
                                        }
                                    } else {
                                        let arr = extract_row_id_array(
                                            None,
                                            None,
                                            df.row_id_start,
                                            &win_offsets,
                                        );
                                        if let Some(obs) = observer.as_deref_mut() {
                                            obs.observe_column(source_name, &arr);
                                        }
                                        let mut st = state_slot.take().ok_or_else(|| {
                                            LakeDiffError::External(
                                                "missing Path B state".to_owned(),
                                            )
                                        })?;
                                        let seed = hash_col.col_ordinal_seed;
                                        let joined = tokio::task::spawn_blocking(move || {
                                            let res = st.fold_array_slice(is_key, 0, &arr, seed);
                                            (st, res)
                                        })
                                        .await
                                        .map_err(|e| LakeDiffError::Io(std::io::Error::other(e)))?;
                                        state_slot = Some(joined.0);
                                        joined.1?;
                                    }
                                }
                                Some(ProjectedColSource::Parquet {
                                    parquet_col_name,
                                    target_field,
                                }) => {
                                    let root_idx = root_fields
                                        .iter()
                                        .position(|f| f.name() == parquet_col_name)
                                        .ok_or_else(|| {
                                            LakeDiffError::Parquet(format!(
                                                "projected column `{parquet_col_name}` missing in Parquet schema"
                                            ))
                                        })?;
                                    let est_col_bytes = est_col_row_bytes_in_rg(
                                        pq_meta,
                                        rg_idx,
                                        parquet_col_name,
                                        rg_rows,
                                    );
                                    let col_batch_size = opts
                                        .budget
                                        .scan_batch_size(est_col_bytes, 1, opts.scan_budget_bytes)
                                        .clamp(1, w);
                                    let hinted_meta = apply_schema_hint_to_meta(
                                        base_meta,
                                        Some(std::slice::from_ref(parquet_col_name)),
                                    );
                                    let proj = ProjectionMask::roots(
                                        hinted_meta.metadata().file_metadata().schema_descr(),
                                        [root_idx],
                                    );
                                    let spawned = parquet::arrow::async_reader::SpawnedReader::new(
                                        reader.clone(),
                                        Handle::current(),
                                    );
                                    let mut builder =
                                        ParquetRecordBatchStreamBuilder::new_with_metadata(
                                            spawned,
                                            hinted_meta,
                                        )
                                        .with_projection(proj)
                                        .with_row_groups(vec![rg_idx])
                                        .with_batch_size(col_batch_size);
                                    if let Some(sel) = win_selection.clone() {
                                        builder = builder.with_row_selection(sel);
                                    }
                                    let mut stream = builder.build().map_err(|e| {
                                        LakeDiffError::Parquet(format!("{}: {e}", df.resolved_path))
                                    })?;
                                    let mut cursor = 0_usize;
                                    while let Some(batch_res) = stream.next().await {
                                        if tx.is_closed() {
                                            return Ok(());
                                        }
                                        let raw_batch = batch_res
                                            .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                                        let n = raw_batch.num_rows();
                                        if n == 0 {
                                            continue;
                                        }
                                        if cursor + n > w {
                                            return Err(LakeDiffError::Parquet(format!(
                                                "Path B column `{parquet_col_name}` yielded {} rows, exceeding window {w}",
                                                cursor + n
                                            )));
                                        }
                                        let col_arr = raw_batch
                                            .column_by_name(parquet_col_name)
                                            .ok_or_else(|| {
                                                LakeDiffError::Parquet(format!(
                                                    "projected column `{parquet_col_name}` missing in decoded batch"
                                                ))
                                            })?;
                                        let widened = widen_array_if_needed(
                                            Arc::clone(col_arr),
                                            target_field.data_type(),
                                        )?;
                                        if let Some(obs) = observer.as_deref_mut() {
                                            obs.observe_column(source_name, widened.as_ref());
                                        }
                                        let mut st = state_slot.take().ok_or_else(|| {
                                            LakeDiffError::External(
                                                "missing Path B state".to_owned(),
                                            )
                                        })?;
                                        let seed = hash_col.col_ordinal_seed;
                                        let start_cur = cursor;
                                        let joined = tokio::task::spawn_blocking(move || {
                                            let res = st.fold_array_slice(
                                                is_key,
                                                start_cur,
                                                widened.as_ref(),
                                                seed,
                                            );
                                            (st, res)
                                        })
                                        .await
                                        .map_err(|e| LakeDiffError::Io(std::io::Error::other(e)))?;
                                        state_slot = Some(joined.0);
                                        joined.1?;
                                        cursor += n;
                                    }
                                    if cursor != w {
                                        return Err(LakeDiffError::Parquet(format!(
                                            "Path B column `{parquet_col_name}` yielded {cursor} rows, expected {w}"
                                        )));
                                    }
                                }
                            },
                        }
                    }

                    let mut st = state_slot.take().ok_or_else(|| {
                        LakeDiffError::External("missing Path B state".to_owned())
                    })?;
                    let file_idx = df.file_idx;
                    let win_offs = win_offsets;
                    let (st, chunks) = tokio::task::spawn_blocking(move || {
                        let chunks = st.finish_window_chunks(file_idx, &win_offs);
                        (st, chunks)
                    })
                    .await
                    .map_err(|e| LakeDiffError::Io(std::io::Error::other(e)))?;
                    state_slot = Some(st);
                    for chunk in chunks {
                        if tx.send(Ok(chunk)).await.is_err() {
                            return Ok(());
                        }
                    }
                }
            }
            PathBWindowPlan::FallbackBoundedMultiCol { batch_size } => {
                let mut acc_slot = state_slot.take().map(|s| s.acc);
                if proj_plan.parquet_root_indices.is_empty() {
                    let (rg_offsets, _) = build_rg_window_offsets_and_selection(
                        this_rg_start,
                        rg_rows_usize,
                        rg_surviving,
                        0,
                        rg_active_rows,
                    )?;
                    for chunk in rg_offsets.chunks(batch_size.max(1)) {
                        if tx.is_closed() {
                            return Ok(());
                        }
                        let batch = assemble_projected_batch(
                            proj_plan,
                            None,
                            chunk.len(),
                            df.row_id_start,
                            chunk,
                        )?;
                        let origin = RowOffsetOrigin::Explicit(chunk.to_vec());
                        if !emit_remote_hashed_batch(
                            &mut acc_slot,
                            hash_plan,
                            batch,
                            df.file_idx,
                            origin,
                            observer,
                            tx,
                        )
                        .await?
                        {
                            return Ok(());
                        }
                    }
                } else {
                    let phys_names = projected_root_names(proj_plan, schema_descr);
                    let hinted_meta = apply_schema_hint_to_meta(base_meta, Some(&phys_names));
                    let hinted_descr = hinted_meta.metadata().file_metadata().schema_descr();
                    let proj =
                        ProjectionMask::roots(hinted_descr, proj_plan.parquet_root_indices.clone());
                    let spawned = parquet::arrow::async_reader::SpawnedReader::new(
                        reader.clone(),
                        Handle::current(),
                    );
                    let mut builder =
                        ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, hinted_meta)
                            .with_projection(proj)
                            .with_row_groups(vec![rg_idx])
                            .with_batch_size(batch_size.max(1));
                    if let Some(slice) = rg_surviving {
                        let mut local_offs = Vec::with_capacity(slice.len());
                        for &off in slice {
                            local_offs
                                .push(usize::try_from(u64::from(off) - this_rg_start).unwrap_or(0));
                        }
                        if let Some(sel) = build_single_rg_selection(rg_rows_usize, &local_offs) {
                            builder = builder.with_row_selection(sel);
                        }
                    }
                    let mut stream = builder.build().map_err(|e| {
                        LakeDiffError::Parquet(format!("{}: {e}", df.resolved_path))
                    })?;
                    let mut cursor = 0_usize;
                    let mut cur_offset = u32::try_from(this_rg_start).unwrap_or(u32::MAX);
                    while let Some(batch_res) = stream.next().await {
                        if tx.is_closed() {
                            return Ok(());
                        }
                        let raw_batch =
                            batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                        let n = raw_batch.num_rows();
                        if n == 0 {
                            continue;
                        }
                        let (row_origin, row_offs_vec) = if let Some(slice) = rg_surviving {
                            let end = cursor + n;
                            if end > slice.len() {
                                return Err(LakeDiffError::Parquet(format!(
                                    "Fallback multi-col yielded {end} rows, exceeding selected {}",
                                    slice.len()
                                )));
                            }
                            let batch_offs = slice[cursor..end].to_vec();
                            cursor = end;
                            (RowOffsetOrigin::Explicit(batch_offs.clone()), batch_offs)
                        } else {
                            let offs: Vec<u32> = (0..n).map(|i| cur_offset + i as u32).collect();
                            let origin = RowOffsetOrigin::Contiguous(cur_offset);
                            cur_offset =
                                cur_offset.saturating_add(u32::try_from(n).unwrap_or(u32::MAX));
                            (origin, offs)
                        };
                        let out_batch = assemble_projected_batch(
                            proj_plan,
                            Some(&raw_batch),
                            n,
                            df.row_id_start,
                            &row_offs_vec,
                        )?;
                        if !emit_remote_hashed_batch(
                            &mut acc_slot,
                            hash_plan,
                            out_batch,
                            df.file_idx,
                            row_origin,
                            observer,
                            tx,
                        )
                        .await?
                        {
                            return Ok(());
                        }
                    }
                }
                if let Some(acc) = acc_slot {
                    let mut st = PathBWindowAcc::new();
                    st.acc = acc;
                    state_slot = Some(st);
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn scan_ducklake_data_file(
    df: &ResolvedDataFile,
    snapshot_id: i64,
    opts: &ScanOptions,
    max_readers: usize,
    requested_names: &[String],
    top_columns: &[DuckLakeColumn],
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
    initial_defaults: &BTreeMap<String, DefaultScalar>,
    name_mappings: &[DuckLakeNameMappingEntry],
    tx: &mpsc::Sender<Result<IndexedBatch>>,
) -> Result<()> {
    let surviving_opt = get_or_compute_surviving_offsets(df, snapshot_id).await?;
    if let Some(ref surviving) = surviving_opt
        && surviving.is_empty()
    {
        return Ok(());
    }

    let path = df.resolved_path.clone();
    if is_remote_uri(&path) {
        scan_remote_ducklake_file(
            df,
            surviving_opt,
            opts,
            max_readers,
            requested_names,
            top_columns,
            children_by_parent,
            initial_defaults,
            name_mappings,
            tx,
        )
        .await
    } else {
        let df_clone = df.clone();
        let opts_clone = opts.clone();
        let req_clone = requested_names.to_vec();
        let top_clone = top_columns.to_vec();
        let children_clone = children_by_parent.clone();
        let defaults_clone = initial_defaults.clone();
        let mappings_clone = name_mappings.to_vec();
        let tx_clone = tx.clone();

        tokio::task::spawn_blocking(move || {
            scan_local_ducklake_file(
                &df_clone,
                surviving_opt,
                &opts_clone,
                max_readers,
                &req_clone,
                &top_clone,
                &children_clone,
                &defaults_clone,
                &mappings_clone,
                &tx_clone,
            )
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("DuckLake local scan failed: {e}")))?
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_local_ducklake_file(
    df: &ResolvedDataFile,
    surviving_opt: Option<Vec<u32>>,
    opts: &ScanOptions,
    max_readers: usize,
    requested_names: &[String],
    top_columns: &[DuckLakeColumn],
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
    initial_defaults: &BTreeMap<String, DefaultScalar>,
    name_mappings: &[DuckLakeNameMappingEntry],
    tx: &mpsc::Sender<Result<IndexedBatch>>,
) -> Result<()> {
    let p = Path::new(&df.resolved_path);
    let mut magic_f = File::open(p)?;
    let mut magic = [0_u8; 4];
    let n = std::io::Read::read(&mut magic_f, &mut magic)?;
    check_parquet_magic_bytes(&magic[..n], p)?;

    let file = File::open(p)?;
    let base_meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;

    let plan = plan_parquet_projection(
        base_meta.schema(),
        base_meta.metadata().file_metadata().schema_descr(),
        df.mapping_id,
        name_mappings,
        requested_names,
        top_columns,
        children_by_parent,
        initial_defaults,
    )?;

    let total_rows = file_rows(base_meta.metadata().file_metadata(), &df.resolved_path)?;
    let total_bytes: u64 = base_meta
        .metadata()
        .row_groups()
        .iter()
        .map(|rg| u64::try_from(rg.total_byte_size()).unwrap_or(0))
        .sum();
    let est_row_bytes = usize::try_from(total_bytes / total_rows.max(1))
        .unwrap_or(64)
        .max(16);
    let batch_size = opts.budget.adaptive_batch_size(est_row_bytes, max_readers);

    if plan.parquet_root_indices.is_empty() {
        let offsets: Vec<u32> = match surviving_opt {
            Some(v) => v,
            None => (0..u32::try_from(total_rows).unwrap_or(u32::MAX)).collect(),
        };
        for chunk in offsets.chunks(batch_size.max(1)) {
            let batch = assemble_projected_batch(&plan, None, chunk.len(), df.row_id_start, chunk)?;
            if tx
                .blocking_send(Ok(IndexedBatch {
                    file_idx: df.file_idx,
                    batch,
                    row_offsets: RowOffsetOrigin::Explicit(chunk.to_vec()),
                }))
                .is_err()
            {
                break;
            }
        }
        return Ok(());
    }

    let arrow_meta =
        if plan.parquet_page_index_cols.is_empty() && opts.page_index_columns.is_empty() {
            base_meta
        } else {
            let mut mask_cols = plan.parquet_page_index_cols.clone();
            mask_cols.extend(opts.page_index_columns.iter().cloned());
            let mask = build_page_index_mask(
                base_meta.metadata().file_metadata().schema_descr(),
                &mask_cols,
            );
            let page_opts = ArrowReaderOptions::new()
                .with_page_index_policy(PageIndexPolicy::Optional)
                .with_page_index_mask(mask);
            ArrowReaderMetadata::load(&file, page_opts)
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?
        };

    let proj = ProjectionMask::roots(
        arrow_meta.metadata().file_metadata().schema_descr(),
        plan.parquet_root_indices.clone(),
    );

    let mut builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, arrow_meta)
        .with_projection(proj)
        .with_batch_size(batch_size);

    let explicit_offsets = if let Some(surviving) = surviving_opt {
        let Some(rg_plan) =
            build_row_group_selection(builder.metadata(), &surviving, &df.resolved_path)?
        else {
            return Ok(());
        };
        builder = builder
            .with_row_groups(rg_plan.selected_row_groups)
            .with_row_selection(rg_plan.selection);
        Some(rg_plan.valid_offsets)
    } else {
        None
    };

    let reader = builder
        .build()
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;

    let mut cursor = 0_usize;
    let mut cur_offset = 0_u32;
    for batch_res in reader {
        let raw_batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        let n = raw_batch.num_rows();
        if n == 0 {
            continue;
        }
        let (row_origin, row_offs_vec): (RowOffsetOrigin, Vec<u32>) = if let Some(ref valid) =
            explicit_offsets
        {
            let end = cursor.checked_add(n).ok_or_else(|| {
                LakeDiffError::Parquet("scanned row count overflowed expected selection".to_owned())
            })?;
            if end > valid.len() {
                return Err(LakeDiffError::Parquet(format!(
                    "scanned batch yielded {end} rows, exceeding selected {}",
                    valid.len()
                )));
            }
            let slice = valid[cursor..end].to_vec();
            cursor = end;
            (RowOffsetOrigin::Explicit(slice.clone()), slice)
        } else {
            let offs: Vec<u32> = (0..n).map(|i| cur_offset + i as u32).collect();
            let origin = RowOffsetOrigin::Contiguous(cur_offset);
            cur_offset = cur_offset.saturating_add(u32::try_from(n).unwrap_or(u32::MAX));
            (origin, offs)
        };

        let out_batch =
            assemble_projected_batch(&plan, Some(&raw_batch), n, df.row_id_start, &row_offs_vec)?;
        if tx
            .blocking_send(Ok(IndexedBatch {
                file_idx: df.file_idx,
                batch: out_batch,
                row_offsets: row_origin,
            }))
            .is_err()
        {
            break;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn scan_remote_ducklake_file(
    df: &ResolvedDataFile,
    surviving_opt: Option<Vec<u32>>,
    opts: &ScanOptions,
    max_readers: usize,
    requested_names: &[String],
    top_columns: &[DuckLakeColumn],
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
    initial_defaults: &BTreeMap<String, DefaultScalar>,
    name_mappings: &[DuckLakeNameMappingEntry],
    tx: &mpsc::Sender<Result<IndexedBatch>>,
) -> Result<()> {
    let parsed = SourceUri::parse(&df.resolved_path)?;
    let (store, key, _) = build_store_from_uri(&parsed)?;
    let location = ObjectPath::from(key.trim_matches('/'));
    check_remote_parquet_magic(&store, &location, &df.resolved_path).await?;

    let reader = ObjectStoreReader::new(store, location).with_file_size(df.file_size_bytes);
    let mut spawned =
        parquet::arrow::async_reader::SpawnedReader::new(reader.clone(), Handle::current());
    let base_meta = ArrowReaderMetadata::load_async(&mut spawned, ArrowReaderOptions::new())
        .await
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", df.resolved_path)))?;

    let plan = plan_parquet_projection(
        base_meta.schema(),
        base_meta.metadata().file_metadata().schema_descr(),
        df.mapping_id,
        name_mappings,
        requested_names,
        top_columns,
        children_by_parent,
        initial_defaults,
    )?;

    let total_rows = file_rows(base_meta.metadata().file_metadata(), &df.resolved_path)?;
    let total_bytes: u64 = base_meta
        .metadata()
        .row_groups()
        .iter()
        .map(|rg| u64::try_from(rg.total_byte_size()).unwrap_or(0))
        .sum();
    let est_row_bytes = usize::try_from(total_bytes / total_rows.max(1))
        .unwrap_or(64)
        .max(16);
    let batch_size = opts.budget.adaptive_batch_size(est_row_bytes, max_readers);

    if plan.parquet_root_indices.is_empty() {
        let offsets: Vec<u32> = match surviving_opt {
            Some(v) => v,
            None => (0..u32::try_from(total_rows).unwrap_or(u32::MAX)).collect(),
        };
        for chunk in offsets.chunks(batch_size.max(1)) {
            let batch = assemble_projected_batch(&plan, None, chunk.len(), df.row_id_start, chunk)?;
            if tx
                .send(Ok(IndexedBatch {
                    file_idx: df.file_idx,
                    batch,
                    row_offsets: RowOffsetOrigin::Explicit(chunk.to_vec()),
                }))
                .await
                .is_err()
            {
                break;
            }
        }
        return Ok(());
    }

    let arrow_meta =
        if plan.parquet_page_index_cols.is_empty() && opts.page_index_columns.is_empty() {
            base_meta
        } else {
            let mut mask_cols = plan.parquet_page_index_cols.clone();
            mask_cols.extend(opts.page_index_columns.iter().cloned());
            let mask = build_page_index_mask(
                base_meta.metadata().file_metadata().schema_descr(),
                &mask_cols,
            );
            let page_opts = ArrowReaderOptions::new()
                .with_page_index_policy(PageIndexPolicy::Optional)
                .with_page_index_mask(mask);
            let mut spawned2 =
                parquet::arrow::async_reader::SpawnedReader::new(reader.clone(), Handle::current());
            ArrowReaderMetadata::load_async(&mut spawned2, page_opts)
                .await
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", df.resolved_path)))?
        };

    let proj = ProjectionMask::roots(
        arrow_meta.metadata().file_metadata().schema_descr(),
        plan.parquet_root_indices.clone(),
    );

    let spawned_stream =
        parquet::arrow::async_reader::SpawnedReader::new(reader, Handle::current());
    let mut builder =
        ParquetRecordBatchStreamBuilder::new_with_metadata(spawned_stream, arrow_meta)
            .with_projection(proj)
            .with_batch_size(batch_size);

    let explicit_offsets = if let Some(surviving) = surviving_opt {
        let Some(rg_plan) =
            build_row_group_selection(builder.metadata(), &surviving, &df.resolved_path)?
        else {
            return Ok(());
        };
        builder = builder
            .with_row_groups(rg_plan.selected_row_groups)
            .with_row_selection(rg_plan.selection);
        Some(rg_plan.valid_offsets)
    } else {
        None
    };

    let mut stream = builder
        .build()
        .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", df.resolved_path)))?;

    let mut cursor = 0_usize;
    let mut cur_offset = 0_u32;
    while let Some(batch_res) = stream.next().await {
        let raw_batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        let n = raw_batch.num_rows();
        if n == 0 {
            continue;
        }
        let (row_origin, row_offs_vec): (RowOffsetOrigin, Vec<u32>) = if let Some(ref valid) =
            explicit_offsets
        {
            let end = cursor.checked_add(n).ok_or_else(|| {
                LakeDiffError::Parquet("scanned row count overflowed expected selection".to_owned())
            })?;
            if end > valid.len() {
                return Err(LakeDiffError::Parquet(format!(
                    "scanned batch yielded {end} rows, exceeding selected {}",
                    valid.len()
                )));
            }
            let slice = valid[cursor..end].to_vec();
            cursor = end;
            (RowOffsetOrigin::Explicit(slice.clone()), slice)
        } else {
            let offs: Vec<u32> = (0..n).map(|i| cur_offset + i as u32).collect();
            let origin = RowOffsetOrigin::Contiguous(cur_offset);
            cur_offset = cur_offset.saturating_add(u32::try_from(n).unwrap_or(u32::MAX));
            (origin, offs)
        };

        let out_batch =
            assemble_projected_batch(&plan, Some(&raw_batch), n, df.row_id_start, &row_offs_vec)?;
        if tx
            .send(Ok(IndexedBatch {
                file_idx: df.file_idx,
                batch: out_batch,
                row_offsets: row_origin,
            }))
            .await
            .is_err()
        {
            break;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn filter_hydration_offsets(
    df: &ResolvedDataFile,
    snapshot_id: i64,
    sorted_deduped_offsets: &[u32],
) -> Result<Vec<u32>> {
    let surviving_opt = get_or_compute_surviving_offsets(df, snapshot_id).await?;
    Ok(if let Some(ref surviving) = surviving_opt {
        let surviving_set: HashSet<u32> = surviving.iter().copied().collect();
        sorted_deduped_offsets
            .iter()
            .copied()
            .filter(|o| surviving_set.contains(o))
            .collect()
    } else {
        sorted_deduped_offsets
            .iter()
            .copied()
            .filter(|&o| !df.deleted_positions.contains(u64::from(o)))
            .collect()
    })
}

#[allow(clippy::too_many_arguments)]
async fn hydrate_ducklake_data_file(
    df: &ResolvedDataFile,
    snapshot_id: i64,
    sorted_deduped_offsets: &[u32],
    requested_names: &[String],
    top_columns: &[DuckLakeColumn],
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
    initial_defaults: &BTreeMap<String, DefaultScalar>,
    name_mappings: &[DuckLakeNameMappingEntry],
    budget: &Arc<MemoryBudget>,
) -> Result<Vec<HydratedBatch>> {
    let filtered_offsets =
        filter_hydration_offsets(df, snapshot_id, sorted_deduped_offsets).await?;
    if filtered_offsets.is_empty() {
        return Ok(Vec::new());
    }

    let base_meta = get_or_load_page_index_meta(df).await?;
    let plan = plan_parquet_projection(
        base_meta.schema(),
        base_meta.metadata().file_metadata().schema_descr(),
        df.mapping_id,
        name_mappings,
        requested_names,
        top_columns,
        children_by_parent,
        initial_defaults,
    )?;

    let Some(rg_plan) =
        build_row_group_selection(base_meta.metadata(), &filtered_offsets, &df.resolved_path)?
    else {
        return Ok(Vec::new());
    };

    if plan.parquet_root_indices.is_empty() {
        let batch = assemble_projected_batch(
            &plan,
            None,
            rg_plan.valid_offsets.len(),
            df.row_id_start,
            &rg_plan.valid_offsets,
        )?;
        return Ok(vec![HydratedBatch {
            file_idx: df.file_idx,
            row_offsets: rg_plan.valid_offsets,
            batch,
        }]);
    }

    let phys_names =
        projected_root_names(&plan, base_meta.metadata().file_metadata().schema_descr());
    let (_, est_row_bytes) =
        estimate_parquet_scan_footprint(base_meta.metadata(), Some(&phys_names));
    let max_batch = budget.adaptive_batch_size(est_row_bytes, 1).min(1024);
    let batch_size = rg_plan.valid_offsets.len().clamp(1, max_batch);
    let hinted_meta = apply_hydration_schema_hint_to_meta(&base_meta, Some(&phys_names));
    let proj = ProjectionMask::roots(
        hinted_meta.metadata().file_metadata().schema_descr(),
        plan.parquet_root_indices.clone(),
    );

    if is_remote_uri(&df.resolved_path) {
        let (store, location) = get_or_load_remote_target(df).await?;
        let reader = ObjectStoreReader::new(store, location).with_file_size(df.file_size_bytes);
        let spawned_stream =
            parquet::arrow::async_reader::SpawnedReader::new(reader, Handle::current());
        let mut stream =
            ParquetRecordBatchStreamBuilder::new_with_metadata(spawned_stream, hinted_meta)
                .with_projection(proj)
                .with_row_groups(rg_plan.selected_row_groups)
                .with_row_selection(rg_plan.selection)
                .with_batch_size(batch_size)
                .build()
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", df.resolved_path)))?;

        let mut out = Vec::new();
        let mut cursor = 0_usize;
        while let Some(batch_res) = stream.next().await {
            let raw_batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            let n = raw_batch.num_rows();
            if n == 0 {
                continue;
            }
            let end = cursor.checked_add(n).ok_or_else(|| {
                LakeDiffError::Parquet(
                    "hydrated row count overflowed expected selection".to_owned(),
                )
            })?;
            if end > rg_plan.valid_offsets.len() {
                return Err(LakeDiffError::Parquet(format!(
                    "hydrated batch yielded {end} rows, exceeding selected {}",
                    rg_plan.valid_offsets.len()
                )));
            }
            let offs_slice = rg_plan.valid_offsets[cursor..end].to_vec();
            cursor = end;
            let batch =
                assemble_projected_batch(&plan, Some(&raw_batch), n, df.row_id_start, &offs_slice)?;
            out.push(HydratedBatch {
                file_idx: df.file_idx,
                row_offsets: offs_slice,
                batch,
            });
        }
        if cursor != rg_plan.valid_offsets.len() {
            return Err(LakeDiffError::Parquet(format!(
                "hydrated {cursor} rows, expected {}",
                rg_plan.valid_offsets.len()
            )));
        }
        Ok(out)
    } else {
        let df_clone = df.clone();
        tokio::task::spawn_blocking(move || {
            let p = Path::new(&df_clone.resolved_path);
            let file = File::open(p)?;
            let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, hinted_meta)
                .with_projection(proj)
                .with_row_groups(rg_plan.selected_row_groups)
                .with_row_selection(rg_plan.selection)
                .with_batch_size(batch_size)
                .build()
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;

            let mut out = Vec::new();
            let mut cursor = 0_usize;
            for batch_res in reader {
                let raw_batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                let n = raw_batch.num_rows();
                if n == 0 {
                    continue;
                }
                let end = cursor.checked_add(n).ok_or_else(|| {
                    LakeDiffError::Parquet(
                        "hydrated row count overflowed expected selection".to_owned(),
                    )
                })?;
                if end > rg_plan.valid_offsets.len() {
                    return Err(LakeDiffError::Parquet(format!(
                        "hydrated batch yielded {end} rows, exceeding selected {}",
                        rg_plan.valid_offsets.len()
                    )));
                }
                let offs_slice = rg_plan.valid_offsets[cursor..end].to_vec();
                cursor = end;
                let batch = assemble_projected_batch(
                    &plan,
                    Some(&raw_batch),
                    n,
                    df_clone.row_id_start,
                    &offs_slice,
                )?;
                out.push(HydratedBatch {
                    file_idx: df_clone.file_idx,
                    row_offsets: offs_slice,
                    batch,
                });
            }
            if cursor != rg_plan.valid_offsets.len() {
                return Err(LakeDiffError::Parquet(format!(
                    "hydrated {cursor} rows, expected {}",
                    rg_plan.valid_offsets.len()
                )));
            }
            Ok(out)
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("DuckLake local hydration failed: {e}")))?
    }
}

enum CachedColArrays {
    Batches {
        target_field: Field,
        arrays: Vec<ArrayRef>,
    },
    Default {
        target_field: Field,
        scalar: DefaultScalar,
    },
    RowIdBatches(Vec<ArrayRef>),
}

async fn read_single_col_hydration_batches(
    df: &ResolvedDataFile,
    remote: Option<&(Arc<dyn ObjectStore>, ObjectPath)>,
    base_meta: &ArrowReaderMetadata,
    pq_col_name: &str,
    rg_plan: &crate::traits::RowGroupSelectionPlan,
    batch_size: usize,
) -> Result<Vec<RecordBatch>> {
    let hinted_meta =
        apply_hydration_schema_hint_to_meta(base_meta, Some(&[pq_col_name.to_owned()]));
    let schema_descr = hinted_meta.metadata().file_metadata().schema_descr();
    let root_idx = schema_descr
        .root_schema()
        .get_fields()
        .iter()
        .position(|f| f.name() == pq_col_name)
        .ok_or_else(|| {
            LakeDiffError::Parquet(format!(
                "projected column `{pq_col_name}` missing in Parquet schema"
            ))
        })?;
    let proj = ProjectionMask::roots(schema_descr, [root_idx]);
    let selected_rgs = rg_plan.selected_row_groups.clone();
    let selection = rg_plan.selection.clone();

    if let Some((store, location)) = remote {
        let reader = ObjectStoreReader::new(Arc::clone(store), location.clone())
            .with_file_size(df.file_size_bytes);
        let spawned = parquet::arrow::async_reader::SpawnedReader::new(reader, Handle::current());
        let mut stream = ParquetRecordBatchStreamBuilder::new_with_metadata(spawned, hinted_meta)
            .with_projection(proj)
            .with_row_groups(selected_rgs)
            .with_row_selection(selection)
            .with_batch_size(batch_size)
            .build()
            .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", df.resolved_path)))?;
        let mut out = Vec::new();
        while let Some(batch_res) = stream.next().await {
            let batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            if batch.num_rows() > 0 {
                out.push(batch);
            }
        }
        Ok(out)
    } else {
        let path_str = df.resolved_path.clone();
        tokio::task::spawn_blocking(move || {
            let p = Path::new(&path_str);
            let file = File::open(p)?;
            let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, hinted_meta)
                .with_projection(proj)
                .with_row_groups(selected_rgs)
                .with_row_selection(selection)
                .with_batch_size(batch_size)
                .build()
                .map_err(|e| LakeDiffError::Parquet(format!("{}: {e}", p.display())))?;
            let mut out = Vec::new();
            for batch_res in reader {
                let batch = batch_res.map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                if batch.num_rows() > 0 {
                    out.push(batch);
                }
            }
            Ok::<_, LakeDiffError>(out)
        })
        .await
        .map_err(|e| LakeDiffError::External(format!("DuckLake cached hydration failed: {e}")))?
    }
}

#[allow(clippy::too_many_arguments)]
async fn hydrate_ducklake_data_file_cached(
    df: &ResolvedDataFile,
    snapshot_id: i64,
    sorted_deduped_offsets: &[u32],
    requested_names: &[String],
    top_columns: &[DuckLakeColumn],
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
    initial_defaults: &BTreeMap<String, DefaultScalar>,
    name_mappings: &[DuckLakeNameMappingEntry],
    budget: &Arc<MemoryBudget>,
) -> Result<Vec<HydratedBatch>> {
    let filtered_offsets =
        filter_hydration_offsets(df, snapshot_id, sorted_deduped_offsets).await?;
    if filtered_offsets.is_empty() {
        return Ok(Vec::new());
    }

    let base_meta = get_or_load_page_index_meta(df).await?;
    let plan = plan_parquet_projection(
        base_meta.schema(),
        base_meta.metadata().file_metadata().schema_descr(),
        df.mapping_id,
        name_mappings,
        requested_names,
        top_columns,
        children_by_parent,
        initial_defaults,
    )?;

    let Some(full_rg_plan) =
        build_row_group_selection(base_meta.metadata(), &filtered_offsets, &df.resolved_path)?
    else {
        return Ok(Vec::new());
    };

    if plan.parquet_root_indices.is_empty() {
        let batch = assemble_projected_batch(
            &plan,
            None,
            full_rg_plan.valid_offsets.len(),
            df.row_id_start,
            &full_rg_plan.valid_offsets,
        )?;
        return Ok(vec![HydratedBatch {
            file_idx: df.file_idx,
            row_offsets: full_rg_plan.valid_offsets,
            batch,
        }]);
    }

    let remote_target = if is_remote_uri(&df.resolved_path) {
        Some(get_or_load_remote_target(df).await?)
    } else {
        None
    };

    let phys_names =
        projected_root_names(&plan, base_meta.metadata().file_metadata().schema_descr());
    let (_, est_row_bytes) =
        estimate_parquet_scan_footprint(base_meta.metadata(), Some(&phys_names));
    let mut chunk_size = budget.adaptive_hydration_chunk_size(est_row_bytes, requested_names.len());
    if est_row_bytes >= 4096 {
        chunk_size = chunk_size.min(16);
    }
    chunk_size = chunk_size.max(1);

    let mut out = Vec::new();
    for chunk_offsets in full_rg_plan.valid_offsets.chunks(chunk_size) {
        let Some(chunk_rg_plan) =
            build_row_group_selection(base_meta.metadata(), chunk_offsets, &df.resolved_path)?
        else {
            continue;
        };
        let m = chunk_rg_plan.valid_offsets.len();
        let mut col_data: Vec<CachedColArrays> = Vec::with_capacity(plan.sources.len());
        let mut any_page_split = false;

        for src in &plan.sources {
            match src {
                ProjectedColSource::Parquet {
                    parquet_col_name,
                    target_field,
                } => {
                    let raw_batches = read_single_col_hydration_batches(
                        df,
                        remote_target.as_ref(),
                        &base_meta,
                        parquet_col_name,
                        &chunk_rg_plan,
                        m,
                    )
                    .await?;
                    let mut arrays = Vec::with_capacity(raw_batches.len());
                    let mut total = 0_usize;
                    for rb in raw_batches {
                        let col_arr = rb.column_by_name(parquet_col_name).ok_or_else(|| {
                            LakeDiffError::Parquet(format!(
                                "projected column `{parquet_col_name}` missing in decoded batch"
                            ))
                        })?;
                        let widened =
                            widen_array_if_needed(Arc::clone(col_arr), target_field.data_type())?;
                        total += widened.len();
                        arrays.push(widened);
                    }
                    if total != m {
                        return Err(LakeDiffError::Parquet(format!(
                            "hydrated {total} rows for `{parquet_col_name}`, expected {m}"
                        )));
                    }
                    if arrays.len() != 1 || arrays[0].len() != m {
                        any_page_split = true;
                    }
                    col_data.push(CachedColArrays::Batches {
                        target_field: target_field.clone(),
                        arrays,
                    });
                }
                ProjectedColSource::Default {
                    target_field,
                    scalar,
                } => {
                    col_data.push(CachedColArrays::Default {
                        target_field: target_field.clone(),
                        scalar: scalar.clone(),
                    });
                }
                ProjectedColSource::RowId => {
                    if let Some(pq_name) = plan.internal_row_id_parquet_name.as_deref() {
                        let raw_batches = read_single_col_hydration_batches(
                            df,
                            remote_target.as_ref(),
                            &base_meta,
                            pq_name,
                            &chunk_rg_plan,
                            m,
                        )
                        .await?;
                        let mut arrays = Vec::with_capacity(raw_batches.len());
                        let mut cursor = 0_usize;
                        for rb in raw_batches {
                            let n = rb.num_rows();
                            if cursor + n > m {
                                return Err(LakeDiffError::Parquet(format!(
                                    "hydrated {} rows for `{pq_name}`, exceeding {m}",
                                    cursor + n
                                )));
                            }
                            let arr = extract_row_id_array(
                                Some(&rb),
                                Some(pq_name),
                                df.row_id_start,
                                &chunk_rg_plan.valid_offsets[cursor..cursor + n],
                            );
                            cursor += n;
                            arrays.push(Arc::new(arr) as ArrayRef);
                        }
                        if cursor != m {
                            return Err(LakeDiffError::Parquet(format!(
                                "hydrated {cursor} rows for `{pq_name}`, expected {m}"
                            )));
                        }
                        if arrays.len() != 1 || arrays[0].len() != m {
                            any_page_split = true;
                        }
                        col_data.push(CachedColArrays::RowIdBatches(arrays));
                    } else {
                        let arr = extract_row_id_array(
                            None,
                            None,
                            df.row_id_start,
                            &chunk_rg_plan.valid_offsets,
                        );
                        col_data.push(CachedColArrays::RowIdBatches(vec![
                            Arc::new(arr) as ArrayRef
                        ]));
                    }
                }
            }
        }

        if !any_page_split {
            let mut fields = Vec::with_capacity(col_data.len());
            let mut arrays = Vec::with_capacity(col_data.len());
            for col in col_data {
                match col {
                    CachedColArrays::Batches {
                        target_field,
                        arrays: mut col_arrs,
                    } => {
                        let arr = col_arrs.swap_remove(0);
                        let actual_field = target_field
                            .clone()
                            .with_data_type(arr.data_type().clone())
                            .with_nullable(target_field.is_nullable() || arr.null_count() > 0);
                        fields.push(Arc::new(actual_field));
                        arrays.push(arr);
                    }
                    CachedColArrays::Default {
                        target_field,
                        scalar,
                    } => {
                        let arr = build_constant_array(target_field.data_type(), &scalar, m)?;
                        let actual_field = target_field
                            .clone()
                            .with_nullable(target_field.is_nullable() || arr.null_count() > 0);
                        fields.push(Arc::new(actual_field));
                        arrays.push(arr);
                    }
                    CachedColArrays::RowIdBatches(mut col_arrs) => {
                        fields.push(Arc::new(Field::new(
                            DUCKLAKE_ROW_ID_COL,
                            DataType::Int64,
                            false,
                        )));
                        arrays.push(col_arrs.swap_remove(0));
                    }
                }
            }
            let schema = Arc::new(Schema::new(fields));
            let batch = if arrays.is_empty() {
                RecordBatch::try_new_with_options(
                    schema,
                    arrays,
                    &RecordBatchOptions::new().with_row_count(Some(m)),
                )
            } else {
                RecordBatch::try_new(schema, arrays)
            }
            .map_err(|e| {
                LakeDiffError::Parquet(format!("failed to assemble DuckLake batch: {e}"))
            })?;
            out.push(HydratedBatch {
                file_idx: df.file_idx,
                row_offsets: chunk_rg_plan.valid_offsets,
                batch,
            });
        } else {
            // 1-row fallback on page split (zero arrow-select)
            let mut batch_cursors: Vec<(usize, usize)> = vec![(0, 0); col_data.len()];
            let mut single_defaults: Vec<Option<(Field, ArrayRef)>> = vec![None; col_data.len()];
            for (c_idx, col) in col_data.iter().enumerate() {
                if let CachedColArrays::Default {
                    target_field,
                    scalar,
                } = col
                {
                    let arr = build_constant_array(target_field.data_type(), scalar, 1)?;
                    let actual_field = target_field
                        .clone()
                        .with_nullable(target_field.is_nullable() || arr.null_count() > 0);
                    single_defaults[c_idx] = Some((actual_field, arr));
                }
            }

            for &row_off in &chunk_rg_plan.valid_offsets {
                let mut fields = Vec::with_capacity(col_data.len());
                let mut arrays = Vec::with_capacity(col_data.len());
                for (c_idx, col) in col_data.iter().enumerate() {
                    match col {
                        CachedColArrays::Batches {
                            target_field,
                            arrays: col_arrs,
                        } => {
                            let (b_idx, row_in_b) = &mut batch_cursors[c_idx];
                            while *b_idx < col_arrs.len() && *row_in_b >= col_arrs[*b_idx].len() {
                                *b_idx += 1;
                                *row_in_b = 0;
                            }
                            let src_arr = col_arrs.get(*b_idx).ok_or_else(|| {
                                LakeDiffError::Parquet("page-split cursor out of bounds".to_owned())
                            })?;
                            let elem = src_arr.slice(*row_in_b, 1);
                            *row_in_b += 1;
                            let actual_field = target_field
                                .clone()
                                .with_data_type(elem.data_type().clone())
                                .with_nullable(target_field.is_nullable() || elem.null_count() > 0);
                            fields.push(Arc::new(actual_field));
                            arrays.push(elem);
                        }
                        CachedColArrays::Default { .. } => {
                            let (actual_field, arr) =
                                single_defaults[c_idx].as_ref().ok_or_else(|| {
                                    LakeDiffError::External(
                                        "missing prebuilt constant default".to_owned(),
                                    )
                                })?;
                            fields.push(Arc::new(actual_field.clone()));
                            arrays.push(Arc::clone(arr));
                        }
                        CachedColArrays::RowIdBatches(col_arrs) => {
                            let (b_idx, row_in_b) = &mut batch_cursors[c_idx];
                            while *b_idx < col_arrs.len() && *row_in_b >= col_arrs[*b_idx].len() {
                                *b_idx += 1;
                                *row_in_b = 0;
                            }
                            let src_arr = col_arrs.get(*b_idx).ok_or_else(|| {
                                LakeDiffError::Parquet("page-split cursor out of bounds".to_owned())
                            })?;
                            let elem = src_arr.slice(*row_in_b, 1);
                            *row_in_b += 1;
                            fields.push(Arc::new(Field::new(
                                DUCKLAKE_ROW_ID_COL,
                                DataType::Int64,
                                false,
                            )));
                            arrays.push(elem);
                        }
                    }
                }
                let schema = Arc::new(Schema::new(fields));
                let batch = if arrays.is_empty() {
                    RecordBatch::try_new_with_options(
                        schema,
                        arrays,
                        &RecordBatchOptions::new().with_row_count(Some(1)),
                    )
                } else {
                    RecordBatch::try_new(schema, arrays)
                }
                .map_err(|e| {
                    LakeDiffError::Parquet(format!("failed to assemble 1-row DuckLake batch: {e}"))
                })?;
                out.push(HydratedBatch {
                    file_idx: df.file_idx,
                    row_offsets: vec![row_off],
                    batch,
                });
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;
    use crate::{ScanPathOverride, decode_inlined_row_id, encode_inlined_row_loc, open_source};
    use arrow_array::{
        BooleanArray, Date32Array, Decimal128Array, Decimal256Array, FixedSizeBinaryArray,
        Float32Array, Float64Array, Int32Array, IntervalMonthDayNanoArray, ListArray, MapArray,
        StructArray, Time64MicrosecondArray, TimestampMicrosecondArray, UInt64Array,
    };
    use lakediff_core::MemoryBudget;
    use parquet::arrow::ArrowWriter;

    fn write_parquet_with_field_ids(path: &Path, batch: &RecordBatch) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    fn create_ducklake_v1_0_schema(conn: &rusqlite::Connection) {
        conn.execute_batch(
            "CREATE TABLE ducklake_metadata(key VARCHAR NOT NULL, value VARCHAR NOT NULL, scope VARCHAR, scope_id BIGINT);
             CREATE TABLE ducklake_snapshot(snapshot_id BIGINT PRIMARY KEY, snapshot_time VARCHAR, schema_version BIGINT, next_catalog_id BIGINT, next_file_id BIGINT);
             CREATE TABLE ducklake_schema(schema_id BIGINT PRIMARY KEY, schema_uuid VARCHAR, begin_snapshot BIGINT, end_snapshot BIGINT, schema_name VARCHAR, path VARCHAR, path_is_relative BIGINT);
             CREATE TABLE ducklake_table(table_id BIGINT PRIMARY KEY, table_uuid VARCHAR, begin_snapshot BIGINT, end_snapshot BIGINT, schema_id BIGINT, table_name VARCHAR, path VARCHAR, path_is_relative BIGINT);
             CREATE TABLE ducklake_column(column_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, table_id BIGINT, column_order BIGINT, column_name VARCHAR, column_type VARCHAR, initial_default VARCHAR, default_value VARCHAR, nulls_allowed BIGINT, parent_column BIGINT);
             CREATE TABLE ducklake_data_file(data_file_id BIGINT PRIMARY KEY, table_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, file_order BIGINT, path VARCHAR, path_is_relative BIGINT, file_format VARCHAR, record_count BIGINT, file_size_bytes BIGINT, footer_size BIGINT, row_id_start BIGINT, partition_id BIGINT, encryption_key VARCHAR, mapping_id BIGINT, partial_max BIGINT);
             CREATE TABLE ducklake_delete_file(delete_file_id BIGINT PRIMARY KEY, table_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, data_file_id BIGINT, path VARCHAR, path_is_relative BIGINT, format VARCHAR, delete_count BIGINT, file_size_bytes BIGINT, footer_size BIGINT, encryption_key VARCHAR, partial_max BIGINT);
             CREATE TABLE ducklake_file_column_stats(data_file_id BIGINT, table_id BIGINT, column_id BIGINT, column_size_bytes BIGINT, value_count BIGINT, null_count BIGINT, min_value VARCHAR, max_value VARCHAR, contains_nan BIGINT, extra_stats VARCHAR);
             CREATE TABLE ducklake_inlined_data_tables(table_id BIGINT, table_name VARCHAR, schema_version BIGINT);
             CREATE TABLE ducklake_schema_versions(begin_snapshot BIGINT, schema_version BIGINT, table_id BIGINT);",
        )
        .unwrap();
    }

    fn create_ducklake_v1_1_schema(conn: &rusqlite::Connection) {
        conn.execute_batch(
            "CREATE TABLE ducklake_metadata(key VARCHAR NOT NULL, value VARCHAR NOT NULL, scope VARCHAR, scope_id BIGINT);
             CREATE TABLE ducklake_snapshot(snapshot_id BIGINT PRIMARY KEY, snapshot_time VARCHAR, schema_version BIGINT, next_catalog_id BIGINT, next_file_id BIGINT);
             CREATE TABLE ducklake_schema(schema_id BIGINT PRIMARY KEY, schema_uuid VARCHAR, begin_snapshot BIGINT, end_snapshot BIGINT, schema_name VARCHAR, path VARCHAR, path_is_relative BIGINT, parent_schema_id BIGINT);
             CREATE TABLE ducklake_table(table_id BIGINT PRIMARY KEY, table_uuid VARCHAR, begin_snapshot BIGINT, end_snapshot BIGINT, schema_id BIGINT, table_name VARCHAR, path VARCHAR, path_is_relative BIGINT);
             CREATE TABLE ducklake_column(column_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, table_id BIGINT, column_order BIGINT, column_name VARCHAR, column_type VARCHAR, initial_default VARCHAR, default_value VARCHAR, nulls_allowed BIGINT, parent_column BIGINT, default_value_type VARCHAR, default_value_dialect VARCHAR);
             CREATE TABLE ducklake_data_file(data_file_id BIGINT PRIMARY KEY, table_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, file_order BIGINT, path VARCHAR, path_is_relative BIGINT, file_format VARCHAR, record_count BIGINT, file_size_bytes BIGINT, footer_size BIGINT, row_id_start BIGINT, partition_id BIGINT, encryption_key VARCHAR, mapping_id BIGINT, partial_max BIGINT, row_group_count BIGINT);
             CREATE TABLE ducklake_delete_file(delete_file_id BIGINT PRIMARY KEY, table_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, data_file_id BIGINT, path VARCHAR, path_is_relative BIGINT, format VARCHAR, delete_count BIGINT, file_size_bytes BIGINT, footer_size BIGINT, encryption_key VARCHAR, partial_max BIGINT, row_group_count BIGINT);
             CREATE TABLE ducklake_file_column_stats(data_file_id BIGINT, table_id BIGINT, column_id BIGINT, column_size_bytes BIGINT, value_count BIGINT, null_count BIGINT, min_value VARCHAR, max_value VARCHAR, contains_nan BIGINT, extra_stats VARCHAR, min_is_exact BIGINT, max_is_exact BIGINT);
             CREATE TABLE ducklake_inlined_data_tables(table_id BIGINT, table_name VARCHAR, schema_version BIGINT);
             CREATE TABLE ducklake_schema_versions(begin_snapshot BIGINT, schema_version BIGINT, table_id BIGINT);",
        )
        .unwrap();
    }

    async fn collect_indexed_batches(
        src: &dyn LakeSource,
        projected: Option<Vec<String>>,
    ) -> Vec<IndexedBatch> {
        let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.projected_columns = projected;
        let mut rx = src.open_indexed_scan(opts).unwrap();
        let mut out = Vec::new();
        while let Some(item) = rx.recv().await {
            out.push(item.unwrap());
        }
        out
    }

    #[tokio::test]
    async fn ducklake_v1_0_sqlite_catalog_time_travel_inlined_and_row_id() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("cat10.sqlite");
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(data_dir.join("main/items")).unwrap();

        // Write a Parquet file with PARQUET:field_id metadata for id(1), name(2)
        let pq_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_KEY.to_owned(),
                "1".to_owned(),
            )])),
            Field::new("name", DataType::Utf8, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_KEY.to_owned(),
                "2".to_owned(),
            )])),
        ]));
        let pq_batch = RecordBatch::try_new(
            Arc::clone(&pq_schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 11, 12])),
                Arc::new(StringArray::from(vec!["p10", "p11", "p12"])),
            ],
        )
        .unwrap();
        let pq_path = data_dir.join("main/items/part-0.parquet");
        write_parquet_with_field_ids(&pq_path, &pq_batch);

        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_0_schema(&conn);
            conn.execute_batch(&format!(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.0', NULL, NULL), ('data_path', '{}', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10), (2, '2026-01-02 00:00:00+00', 2, 20, 20);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'items', 'items/', 1);
                 INSERT INTO ducklake_column VALUES
                   (1, 0, NULL, 1, 1, 'id', 'int64', NULL, NULL, 0, NULL),
                   (2, 0, NULL, 1, 2, 'name', 'varchar', NULL, NULL, 1, NULL),
                   (3, 2, NULL, 1, 3, 'status', 'varchar', 'active', '''active''', 1, NULL);
                 INSERT INTO ducklake_data_file VALUES (10, 1, 1, NULL, 0, 'part-0.parquet', 1, 'parquet', 3, 1024, 128, 100, NULL, NULL, NULL, NULL);
                 INSERT INTO ducklake_file_column_stats VALUES (10, 1, 1, 24, 3, 0, '10', '12', 0, NULL);
                 INSERT INTO ducklake_schema_versions VALUES (0, 1, 1);
                 INSERT INTO ducklake_inlined_data_tables VALUES (1, 'ducklake_inlined_data_1_1', 1);
                 CREATE TABLE ducklake_inlined_data_1_1(row_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, id BIGINT, name VARCHAR);
                 INSERT INTO ducklake_inlined_data_1_1 VALUES (0, 1, NULL, 1, 'inl0'), (1, 1, 2, 2, 'inl1_deleted_at_2');
                 CREATE TABLE ducklake_inlined_delete_1(file_id BIGINT, row_id BIGINT, begin_snapshot BIGINT);
                 INSERT INTO ducklake_inlined_delete_1 VALUES (10, 1, 2);",
                data_dir.display()
            ))
            .unwrap();
        }

        // Snapshot 1: 3 parquet rows + 2 inlined rows = 5 rows, schema has [id, name].
        let uri1 = format!("ducklake:sqlite:{}@1", db_path.display());
        let src1 = open_source(&uri1).await.unwrap();
        let meta1 = src1.snapshot_meta().await.unwrap();
        assert_eq!(meta1.total_rows, 5);
        assert_eq!(meta1.arrow_schema.as_ref().unwrap().fields().len(), 2);

        // Snapshot 2 via @timestamp: parquet row offset 1 deleted, inlined row 1 ended, column `status` defaulted to 'active' -> 3 active rows.
        let uri2 = format!("ducklake:{}@2026-01-02T12:00:00Z", db_path.display());
        let src2 = open_source(&uri2).await.unwrap();
        let meta2 = src2.snapshot_meta().await.unwrap();
        assert_eq!(meta2.total_rows, 3);
        let schema2 = meta2.arrow_schema.as_ref().unwrap();
        // _ducklake_row_id must NOT pollute arrow_schema!
        assert!(schema2.field_with_name(DUCKLAKE_ROW_ID_COL).is_err());
        assert_eq!(schema2.fields().len(), 3);

        // File with deletes must NOT mark stats as Exact in snapshot_meta!
        assert_ne!(
            meta2.files[0].row_groups[0].columns[0].status,
            StatsStatus::Exact
        );

        let batches = collect_indexed_batches(
            src2.as_ref(),
            Some(vec![
                "id".to_owned(),
                "status".to_owned(),
                DUCKLAKE_ROW_ID_COL.to_owned(),
            ]),
        )
        .await;
        let mut rows: Vec<(i64, String, i64)> = Vec::new();
        for ib in &batches {
            let ids = ib
                .batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let sts = ib
                .batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let rids = ib
                .batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for i in 0..ib.batch.num_rows() {
                rows.push((ids.value(i), sts.value(i).to_owned(), rids.value(i)));
            }
        }
        rows.sort_by_key(|r| r.0);
        assert_eq!(
            rows,
            vec![
                (1, "active".to_owned(), 0),
                (10, "active".to_owned(), 100),
                (12, "active".to_owned(), 102),
            ]
        );

        // Hydrate a Parquet row (file_idx 0, offset 2 -> id 12) and verify deleted offset 1 is excluded.
        let hydrated = src2
            .hydrate_rows(
                &[HydrationRequest {
                    file_idx: 0,
                    row_offsets: vec![1, 2],
                }],
                &[
                    "id".to_owned(),
                    "status".to_owned(),
                    DUCKLAKE_ROW_ID_COL.to_owned(),
                ],
            )
            .await
            .unwrap();
        assert_eq!(hydrated.len(), 1);
        assert_eq!(hydrated[0].row_offsets, vec![2]);
        let h_ids = hydrated[0]
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(h_ids.value(0), 12);
    }

    #[tokio::test]
    async fn ducklake_sole_table_non_main_schema_and_multi_table_error() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("schemas.sqlite");

        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('data_path', '', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1, NULL), (1, 's1', 0, NULL, 'analytics', 'analytics/', 1, NULL);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 1, 'metrics', 'metrics/', 1);
                 INSERT INTO ducklake_column VALUES (1, 0, NULL, 1, 1, 'k', 'int64', NULL, NULL, 0, NULL, NULL, NULL);",
            )
            .unwrap();
        }

        // Sole active user table is `analytics.metrics` (NOT in `main`) -> must auto-discover!
        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();
        let dmeta = src.ducklake_diff_metadata().unwrap();
        assert_eq!(dmeta.schema_name, "analytics");
        assert_eq!(dmeta.table_name, "metrics");

        // Add a second active table `main.events` -> omitting `#table` must return InvalidUri listing both!
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "INSERT INTO ducklake_table VALUES (2, 't2', 0, NULL, 0, 'events', 'events/', 1);
                 INSERT INTO ducklake_column VALUES (2, 0, NULL, 2, 1, 'id', 'int64', NULL, NULL, 0, NULL, NULL, NULL);",
            )
            .unwrap();
        }

        let err = match open_source(&format!("ducklake:sqlite:{}", db_path.display())).await {
            Ok(_) => panic!("expected InvalidUri when multiple tables exist without selector"),
            Err(e) => e,
        };
        assert!(matches!(err, LakeDiffError::InvalidUri { .. }));
        let msg = err.to_string();
        assert!(msg.contains("analytics.metrics") && msg.contains("main.events"));

        let explicit = open_source(&format!(
            "ducklake:sqlite:{}#analytics.metrics",
            db_path.display()
        ))
        .await
        .unwrap();
        assert_eq!(explicit.ducklake_diff_metadata().unwrap().table_id, 1);
    }

    #[tokio::test]
    async fn ducklake_inlined_63bit_row_id_packing_and_hydration_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("big_rowid.sqlite");

        let big_rid: u64 = (1_u64 << 33) + 42; // hi = 2, lo = 42
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(&format!(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('data_path', '', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1, NULL);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'items', 'items/', 1);
                 INSERT INTO ducklake_column VALUES
                   (1, 0, NULL, 1, 1, 'id', 'int64', NULL, NULL, 0, NULL, NULL, NULL),
                   (2, 0, NULL, 1, 2, 'label', 'varchar', NULL, NULL, 1, NULL, NULL, NULL);
                 INSERT INTO ducklake_schema_versions VALUES (0, 1, 1);
                 INSERT INTO ducklake_inlined_data_tables VALUES (1, 'ducklake_inlined_data_1_1', 1);
                 CREATE TABLE ducklake_inlined_data_1_1(_ducklake_row_id BIGINT, _ducklake_begin_snapshot BIGINT, _ducklake_end_snapshot BIGINT, id BIGINT, label VARCHAR);
                 INSERT INTO ducklake_inlined_data_1_1 VALUES
                   (1, 1, NULL, 100, 'low1'),
                   (42, 1, NULL, 200, 'low42'),
                   ({big_rid}, 1, NULL, 300, 'high63');"
            ))
            .unwrap();
        }

        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();
        let batches = collect_indexed_batches(src.as_ref(), None).await;
        assert_eq!(batches.len(), 2);

        let mut seen: Vec<(u64, i64, String)> = Vec::new();
        let mut big_loc: Option<(u32, u32)> = None;
        for ib in &batches {
            assert!(is_inlined_file_idx(ib.file_idx));
            let ids = ib
                .batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let labels = ib
                .batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..ib.batch.num_rows() {
                let off = ib.row_offsets.row_offset(i);
                let decoded_rid = decode_inlined_row_id(ib.file_idx, off).unwrap();
                if decoded_rid == big_rid {
                    big_loc = Some((ib.file_idx, off));
                }
                seen.push((decoded_rid, ids.value(i), labels.value(i).to_owned()));
            }
        }
        assert_eq!(
            seen,
            vec![
                (1, 100, "low1".to_owned()),
                (42, 200, "low42".to_owned()),
                (big_rid, 300, "high63".to_owned()),
            ]
        );
        let (expected_fidx, expected_off) = encode_inlined_row_loc(big_rid).unwrap();
        assert_eq!(big_loc, Some((expected_fidx, expected_off)));
        assert_eq!(expected_fidx, INLINED_FILE_IDX_BIT | 2);
        assert_eq!(expected_off, 42);

        let hydrated = src
            .hydrate_rows(
                &[HydrationRequest {
                    file_idx: expected_fidx,
                    row_offsets: vec![expected_off],
                }],
                &[
                    "id".to_owned(),
                    "label".to_owned(),
                    DUCKLAKE_ROW_ID_COL.to_owned(),
                ],
            )
            .await
            .unwrap();
        assert_eq!(hydrated.len(), 1);
        assert_eq!(hydrated[0].file_idx, expected_fidx);
        assert_eq!(hydrated[0].row_offsets, vec![42]);
        assert_eq!(
            hydrated[0]
                .batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
            300
        );
        assert_eq!(
            hydrated[0]
                .batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "high63"
        );
        assert_eq!(
            hydrated[0]
                .batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
            big_rid as i64
        );
    }

    #[tokio::test]
    async fn ducklake_all_inlined_types_and_literal_null_default() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("types.sqlite");

        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('data_path', '', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 20, 20);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1, NULL);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'types_tbl', 'types_tbl/', 1);
                 INSERT INTO ducklake_column VALUES
                   (1, 0, NULL, 1, 1, 'c_bool', 'boolean', NULL, NULL, 1, NULL, NULL, NULL),
                   (2, 0, NULL, 1, 2, 'c_i128', 'int128', NULL, NULL, 1, NULL, NULL, NULL),
                   (3, 0, NULL, 1, 3, 'c_u64', 'uint64', NULL, NULL, 1, NULL, NULL, NULL),
                   (4, 0, NULL, 1, 4, 'c_f32', 'float32', NULL, NULL, 1, NULL, NULL, NULL),
                   (5, 0, NULL, 1, 5, 'c_f64', 'float64', NULL, NULL, 1, NULL, NULL, NULL),
                   (6, 0, NULL, 1, 6, 'c_dec', 'decimal(18,4)', NULL, NULL, 1, NULL, NULL, NULL),
                   (7, 0, NULL, 1, 7, 'c_uuid', 'uuid', NULL, NULL, 1, NULL, NULL, NULL),
                   (8, 0, NULL, 1, 8, 'c_date', 'date', NULL, NULL, 1, NULL, NULL, NULL),
                   (9, 0, NULL, 1, 9, 'c_timetz', 'timetz', NULL, NULL, 1, NULL, NULL, NULL),
                   (10, 0, NULL, 1, 10, 'c_tstz', 'timestamptz', NULL, NULL, 1, NULL, NULL, NULL),
                   (11, 0, NULL, 1, 11, 'c_iv', 'interval', NULL, NULL, 1, NULL, NULL, NULL),
                   (12, 0, NULL, 1, 12, 'c_list', 'list', NULL, NULL, 1, NULL, NULL, NULL),
                   (13, 0, NULL, 1, 13, 'element', 'varchar', NULL, NULL, 1, 12, NULL, NULL),
                   (14, 0, NULL, 1, 14, 'c_struct', 'struct', NULL, NULL, 1, NULL, NULL, NULL),
                   (15, 0, NULL, 1, 15, 'x', 'varchar', NULL, NULL, 1, 14, NULL, NULL),
                   (16, 0, NULL, 1, 16, 'c_map', 'map', NULL, NULL, 1, NULL, NULL, NULL),
                   (17, 0, NULL, 1, 17, 'key', 'int32', NULL, NULL, 0, 16, NULL, NULL),
                   (18, 0, NULL, 1, 18, 'value', 'varchar', NULL, NULL, 1, 16, NULL, NULL),
                   (19, 1, NULL, 1, 19, 'c_null_def', 'int32', NULL, 'NULL', 1, NULL, 'literal', NULL),
                   (20, 1, NULL, 1, 20, 'c_lit_null', 'varchar', 'NULL', '''NULL''', 1, NULL, 'expression', NULL);
                 INSERT INTO ducklake_schema_versions VALUES (0, 1, 1);
                 INSERT INTO ducklake_inlined_data_tables VALUES (1, 'ducklake_inlined_data_1_1', 1);
                 CREATE TABLE ducklake_inlined_data_1_1(
                   _ducklake_row_id BIGINT, _ducklake_begin_snapshot BIGINT, _ducklake_end_snapshot BIGINT,
                   c_bool BIGINT, c_i128 TEXT, c_u64 TEXT, c_f32 TEXT, c_f64 TEXT, c_dec TEXT,
                   c_uuid TEXT, c_date TEXT, c_timetz TEXT, c_tstz TEXT, c_iv TEXT,
                   c_list TEXT, c_struct TEXT, c_map TEXT
                 );
                 INSERT INTO ducklake_inlined_data_1_1 VALUES (
                   0, 1, NULL,
                   1, '170141183460469231731687303715884105727', '18446744073709551615',
                   'nan', 'inf', '123.4500',
                   '550e8400-e29b-41d4-a716-446655440000', '2026-01-01', '12:34:56.789+02',
                   '1970-01-01 01:00:00+01', '1 year 2 months 3 days 00:00:05.5',
                   '[''a, b'', ''NULL'', NULL]', '{''x'': ''hello''}', '{1=one, 2=''two, three''}'
                 );"
            )
            .unwrap();
        }

        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();
        let dmeta = src.ducklake_diff_metadata().unwrap();
        assert_eq!(
            dmeta.initial_defaults.get("c_null_def"),
            Some(&DefaultScalar::Null)
        );
        assert_eq!(
            dmeta.initial_defaults.get("c_lit_null"),
            Some(&DefaultScalar::String("NULL".to_owned()))
        );

        let batches = collect_indexed_batches(src.as_ref(), None).await;
        assert_eq!(batches.len(), 1);
        let b = &batches[0].batch;
        assert_eq!(b.num_rows(), 1);
        assert!(
            b.column_by_name("c_bool")
                .unwrap()
                .as_any()
                .downcast_ref::<BooleanArray>()
                .unwrap()
                .value(0)
        );
        assert_eq!(
            b.column_by_name("c_i128")
                .unwrap()
                .as_any()
                .downcast_ref::<Decimal256Array>()
                .unwrap()
                .value_as_string(0),
            "170141183460469231731687303715884105727"
        );
        assert_eq!(
            b.column_by_name("c_u64")
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .value(0),
            u64::MAX
        );
        assert!(
            b.column_by_name("c_f32")
                .unwrap()
                .as_any()
                .downcast_ref::<Float32Array>()
                .unwrap()
                .value(0)
                .is_nan()
        );
        assert!(
            b.column_by_name("c_f64")
                .unwrap()
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .value(0)
                .is_infinite()
        );
        assert_eq!(
            b.column_by_name("c_dec")
                .unwrap()
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(0),
            1234500
        );
        assert_eq!(
            b.column_by_name("c_uuid")
                .unwrap()
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .unwrap()
                .value(0)
                .len(),
            16
        );
        assert_eq!(
            b.column_by_name("c_date")
                .unwrap()
                .as_any()
                .downcast_ref::<Date32Array>()
                .unwrap()
                .value(0),
            20454
        );
        assert_eq!(
            b.column_by_name("c_timetz")
                .unwrap()
                .as_any()
                .downcast_ref::<Time64MicrosecondArray>()
                .unwrap()
                .value(0),
            (10 * 3600 + 34 * 60 + 56) * 1_000_000 + 789_000
        );
        assert_eq!(
            b.column_by_name("c_tstz")
                .unwrap()
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .unwrap()
                .value(0),
            0
        );
        assert_eq!(
            b.column_by_name("c_iv")
                .unwrap()
                .as_any()
                .downcast_ref::<IntervalMonthDayNanoArray>()
                .unwrap()
                .value(0),
            arrow_buffer::IntervalMonthDayNano::new(14, 3, 5_500_000_000)
        );
        assert_eq!(
            b.column_by_name("c_list")
                .unwrap()
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap()
                .value(0)
                .len(),
            3
        );
        assert_eq!(
            b.column_by_name("c_struct")
                .unwrap()
                .as_any()
                .downcast_ref::<StructArray>()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            b.column_by_name("c_map")
                .unwrap()
                .as_any()
                .downcast_ref::<MapArray>()
                .unwrap()
                .value(0)
                .len(),
            2
        );
        assert!(
            b.column_by_name("c_null_def")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .is_null(0)
        );
        assert_eq!(
            b.column_by_name("c_lit_null")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "NULL"
        );
    }

    #[tokio::test]
    async fn ducklake_rejects_encrypted_native_duckdb_and_postgres() {
        let dir = tempfile::tempdir().unwrap();

        // 1. encrypted = 'true'
        let enc_db = dir.path().join("enc.sqlite");
        {
            let conn = rusqlite::Connection::open(&enc_db).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('encrypted', 'true', NULL, NULL);",
            )
            .unwrap();
        }
        let err1 = match open_source(&format!("ducklake:sqlite:{}", enc_db.display())).await {
            Ok(_) => panic!("expected Unsupported for encrypted catalog"),
            Err(e) => e,
        };
        assert!(matches!(err1, LakeDiffError::Unsupported(_)));

        // 2. encryption_key on ducklake_data_file
        let enc_file_db = dir.path().join("enc_file.sqlite");
        {
            let conn = rusqlite::Connection::open(&enc_file_db).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('data_path', '', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1, NULL);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'items', 'items/', 1);
                 INSERT INTO ducklake_column VALUES (1, 0, NULL, 1, 1, 'id', 'int64', NULL, NULL, 0, NULL, NULL, NULL);
                 INSERT INTO ducklake_data_file VALUES (10, 1, 1, NULL, 0, 'enc.parquet', 1, 'parquet', 1, 100, 10, 0, NULL, 'YWJjZA==', NULL, NULL, 1);",
            )
            .unwrap();
        }
        let err2 = match open_source(&format!("ducklake:sqlite:{}", enc_file_db.display())).await {
            Ok(_) => panic!("expected EncryptedParquet"),
            Err(e) => e,
        };
        assert!(matches!(err2, LakeDiffError::EncryptedParquet { .. }));

        // 3. Native .ducklake DUCK magic -> Unsupported
        let duck_cat = dir.path().join("native.ducklake");
        let mut header = [0_u8; 16];
        header[8..12].copy_from_slice(b"DUCK");
        std::fs::write(&duck_cat, header).unwrap();
        let err3 = match open_source(&format!("ducklake:{}", duck_cat.display())).await {
            Ok(_) => panic!("expected Unsupported for .ducklake DUCK magic"),
            Err(e) => e,
        };
        assert!(matches!(err3, LakeDiffError::Unsupported(_)));

        // 4. PostgreSQL DuckLake URI -> Unsupported
        let err4 = match open_source("ducklake:postgres://user:pass@localhost:5432/lake").await {
            Ok(_) => panic!("expected Unsupported for postgres"),
            Err(e) => e,
        };
        assert!(matches!(err4, LakeDiffError::Unsupported(_)));
    }

    #[tokio::test]
    async fn ducklake_live_duckdb_generated_sqlite_catalog_1_1_features() {
        let duckdb_bin = ["/opt/homebrew/bin/duckdb", "/usr/local/bin/duckdb"]
            .into_iter()
            .map(PathBuf::from)
            .find(|p| p.is_file());
        let Some(duckdb) = duckdb_bin else {
            return;
        };

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("live.sqlite");
        let data_path = dir.path().join("lake_data");
        std::fs::create_dir_all(&data_path).unwrap();

        // Use DuckDB CLI in test setup ONLY to create a SQLite-backed DuckLake 1.1 catalog
        // with inlining, Puffin DVs, partial_max (merge_adjacent_files), initial_default, rename, drop+readd.
        let sql = format!(
            "INSTALL ducklake; LOAD ducklake; INSTALL sqlite; LOAD sqlite;
             ATTACH 'ducklake:sqlite:{db}' AS dl (DATA_PATH '{dp}', DATA_INLINING_ROW_LIMIT 10);
             CREATE TABLE dl.main.orders(id BIGINT, amount DOUBLE, note VARCHAR);
             INSERT INTO dl.main.orders VALUES (1, 10.5, 'inl1'), (2, 20.5, 'inl2');
             ALTER TABLE dl.main.orders ADD COLUMN tag VARCHAR DEFAULT 'NULL';
             INSERT INTO dl.main.orders SELECT i, i * 1.5, 'pq', 't' FROM range(10, 30) t(i);
             CALL dl.set_option('write_deletion_vectors', true);
             CALL dl.set_option('rewrite_delete_threshold', 0.0);
             DELETE FROM dl.main.orders WHERE id = 1;
             DELETE FROM dl.main.orders WHERE id = 12;
             UPDATE dl.main.orders SET amount = 99.9 WHERE id = 15;
             CALL dl.merge_adjacent_files();
             ALTER TABLE dl.main.orders RENAME COLUMN note TO memo;
             ALTER TABLE dl.main.orders ADD COLUMN flag INT DEFAULT 7;",
            db = db_path.display(),
            dp = data_path.display()
        );

        let out = std::process::Command::new(&duckdb)
            .arg("-c")
            .arg(&sql)
            .output()
            .unwrap();
        if !out.status.success() {
            // If ducklake/sqlite extension isn't installed offline in this test environment, skip gracefully.
            return;
        }

        // Compare DuckLakeSource against live DuckDB SQL output at the latest snapshot.
        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();
        let meta = src.snapshot_meta().await.unwrap();
        assert_eq!(meta.total_rows, 20); // 2 inlined + 20 parquet - 2 deleted = 20

        let batches = collect_indexed_batches(src.as_ref(), None).await;
        let total: usize = batches.iter().map(|b| b.batch.num_rows()).sum();
        assert_eq!(total, 20);

        let mut seen_ids = Vec::new();
        for ib in &batches {
            let ids = ib
                .batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let flags = ib
                .batch
                .column_by_name("flag")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let tags = ib
                .batch
                .column_by_name("tag")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            assert!(ib.batch.column_by_name("memo").is_some());
            for i in 0..ib.batch.num_rows() {
                seen_ids.push((ids.value(i), flags.value(i), tags.value(i).to_owned()));
            }
        }
        seen_ids.sort_by_key(|x| x.0);
        assert!(!seen_ids.iter().any(|x| x.0 == 1 || x.0 == 12));
        assert!(
            seen_ids
                .iter()
                .any(|x| x.0 == 2 && x.1 == 7 && x.2 == "NULL")
        );
        assert!(seen_ids.iter().any(|x| x.0 == 15 && x.1 == 7));
    }

    #[tokio::test]
    async fn ducklake_mapping_id_partial_max_merged_deletes_and_drop_readd() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("evo.sqlite");
        let data_dir = dir.path().join("data");
        let tbl_dir = data_dir.join("main/items");
        std::fs::create_dir_all(&tbl_dir).unwrap();

        // File 10: mapping_id=1 (no field_id metadata in Parquet; src_id -> id, src_name -> name)
        // AND partial_max=2 with _ducklake_internal_snapshot_id = [1, 1, 2, 2].
        let f10_schema = Arc::new(Schema::new(vec![
            Field::new("src_id", DataType::Int64, false),
            Field::new("src_name", DataType::Utf8, true),
            Field::new(INTERNAL_SNAPSHOT_ID_NAME, DataType::Int64, false),
        ]));
        let f10_batch = RecordBatch::try_new(
            f10_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
                Arc::new(Int64Array::from(vec![1, 1, 2, 2])),
            ],
        )
        .unwrap();
        write_parquet_with_field_ids(&tbl_dir.join("mapped.parquet"), &f10_batch);

        // File 11: has PARQUET:field_id metadata where col_id=2 (`reuse`) was DROPPED at snap 2
        // and RE-ADDED as col_id=3 (`reuse`) with initial_default='reborn'.
        let f11_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_KEY.to_owned(),
                "1".to_owned(),
            )])),
            Field::new("reuse", DataType::Utf8, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_KEY.to_owned(),
                "2".to_owned(),
            )])),
        ]));
        let f11_batch = RecordBatch::try_new(
            f11_schema,
            vec![
                Arc::new(Int64Array::from(vec![100, 101])),
                Arc::new(StringArray::from(vec!["old_x", "old_y"])),
            ],
        )
        .unwrap();
        write_parquet_with_field_ids(&tbl_dir.join("evolved.parquet"), &f11_batch);

        // Parquet delete file deleting row pos=0 of mapped.parquet (src_id=1) at snap 1.
        let del_schema = Arc::new(Schema::new(vec![
            Field::new("file_path", DataType::Utf8, false),
            Field::new("pos", DataType::Int64, false),
        ]));
        let del_batch = RecordBatch::try_new(
            del_schema,
            vec![
                Arc::new(StringArray::from(vec!["main/items/mapped.parquet"])),
                Arc::new(Int64Array::from(vec![0])),
            ],
        )
        .unwrap();
        write_parquet_with_field_ids(&tbl_dir.join("del.parquet"), &del_batch);

        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(&format!(
                "CREATE TABLE ducklake_column_mapping(mapping_id BIGINT, table_id BIGINT, \"type\" VARCHAR);
                 CREATE TABLE ducklake_name_mapping(mapping_id BIGINT, column_id BIGINT, source_name VARCHAR, target_field_id BIGINT, parent_column BIGINT, is_partition BIGINT);
                 INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('data_path', '{}', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10), (2, '2026-01-02 00:00:00+00', 2, 20, 20);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1, NULL);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'items', 'items/', 1);
                 INSERT INTO ducklake_column VALUES
                   (1, 0, NULL, 1, 1, 'id', 'int64', NULL, NULL, 0, NULL, NULL, NULL),
                   (2, 0, 2, 1, 2, 'reuse', 'varchar', 'init2', '''init2''', 1, NULL, 'expression', NULL),
                   (3, 2, NULL, 1, 3, 'reuse', 'varchar', 'reborn', '''reborn''', 1, NULL, 'expression', NULL);
                 INSERT INTO ducklake_column_mapping VALUES (7, 1, 'map_by_name');
                 INSERT INTO ducklake_name_mapping VALUES
                   (7, 1, 'src_id', 1, NULL, 0),
                   (7, 2, 'src_name', 3, NULL, 0);
                 INSERT INTO ducklake_data_file VALUES
                   (10, 1, 1, NULL, 0, 'mapped.parquet', 1, 'parquet', 4, 1024, 128, 0, NULL, NULL, 7, 2, 1),
                   (11, 1, 1, NULL, 1, 'evolved.parquet', 1, 'parquet', 2, 1024, 128, 10, NULL, NULL, NULL, NULL, 1);
                 INSERT INTO ducklake_delete_file VALUES
                   (20, 1, 1, NULL, 10, 'del.parquet', 1, 'parquet', 1, 256, 64, NULL, NULL, 1);
                 CREATE TABLE ducklake_inlined_delete_1(file_id BIGINT, row_id BIGINT, begin_snapshot BIGINT);
                 INSERT INTO ducklake_inlined_delete_1 VALUES (11, 1, 2);",
                data_dir.display()
            ))
            .unwrap();
        }

        // At snapshot 1:
        // - mapped.parquet has snap<=1 rows [1, 2], minus parquet delete pos=0 (id=1) => id=[2], reuse=["b"] (mapped from src_name!)
        // - evolved.parquet has [100, 101], reuse=["old_x", "old_y"] (column_id=2)
        let src1 = open_source(&format!("ducklake:sqlite:{}@1", db_path.display()))
            .await
            .unwrap();
        let meta1 = src1.snapshot_meta().await.unwrap();
        assert_eq!(meta1.total_rows, 3);
        let dmeta1 = src1.ducklake_diff_metadata().unwrap();

        // At snapshot 2:
        // - mapped.parquet has snap<=2 rows [1,2,3,4] minus pos=0 => id=[2,3,4], reuse=["b","c","d"] (target_field_id=3 mapped to src_name!)
        // - evolved.parquet has pos=1 deleted via inlined_delete => id=[100], reuse=["reborn"] (NOT "old_x" because col_id=2 was dropped and col_id=3 is new!)
        let src2 = open_source(&format!("ducklake:sqlite:{}@2", db_path.display()))
            .await
            .unwrap();
        let meta2 = src2.snapshot_meta().await.unwrap();
        assert_eq!(meta2.total_rows, 4);
        let dmeta2 = src2.ducklake_diff_metadata().unwrap();

        // File 10 had identical delete_file at snap 1 and snap 2 -> identical delete_fingerprint.
        assert_eq!(
            dmeta1.files[0].delete_fingerprint,
            dmeta2.files[0].delete_fingerprint
        );
        // File 11 gained an inlined delete at snap 2 -> different delete_fingerprint.
        assert_ne!(
            dmeta1.files[1].delete_fingerprint,
            dmeta2.files[1].delete_fingerprint
        );

        let batches2 = collect_indexed_batches(src2.as_ref(), None).await;
        let mut got2: Vec<(i64, String)> = Vec::new();
        for ib in &batches2 {
            let ids = ib
                .batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let reuses = ib
                .batch
                .column_by_name("reuse")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..ib.batch.num_rows() {
                got2.push((ids.value(i), reuses.value(i).to_owned()));
            }
        }
        got2.sort_by_key(|x| x.0);
        assert_eq!(
            got2,
            vec![
                (2, "b".to_owned()),
                (3, "c".to_owned()),
                (4, "d".to_owned()),
                (100, "reborn".to_owned()),
            ]
        );
    }

    #[tokio::test]
    async fn ducklake_multi_version_inlined_skip_file_indices_no_collision() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("multi_inl.sqlite");
        let high_rid: u64 = (1_u64 << 32) + 42;
        let high_rid_v2: u64 = (1_u64 << 32) + 7;

        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(&format!(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('data_path', '', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10), (2, '2026-01-02 00:00:00+00', 2, 20, 20);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1, NULL);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'items', 'items/', 1);
                 INSERT INTO ducklake_column VALUES
                   (1, 0, NULL, 1, 1, 'id', 'int64', NULL, NULL, 0, NULL, NULL, NULL),
                   (2, 0, NULL, 1, 2, 'name', 'varchar', NULL, NULL, 1, NULL, NULL, NULL);
                 INSERT INTO ducklake_schema_versions VALUES (0, 1, 1), (2, 2, 1);
                 INSERT INTO ducklake_inlined_data_tables VALUES
                   (1, 'ducklake_inlined_data_1_1', 1),
                   (1, 'ducklake_inlined_data_1_2', 2);
                 CREATE TABLE ducklake_inlined_data_1_1(_ducklake_row_id BIGINT, _ducklake_begin_snapshot BIGINT, _ducklake_end_snapshot BIGINT, id BIGINT, name VARCHAR);
                 CREATE TABLE ducklake_inlined_data_1_2(_ducklake_row_id BIGINT, _ducklake_begin_snapshot BIGINT, _ducklake_end_snapshot BIGINT, id BIGINT, name VARCHAR);
                 INSERT INTO ducklake_inlined_data_1_1 VALUES
                   (1, 1, NULL, 101, 'v1_low'),
                   ({high_rid}, 1, NULL, 100, 'v1_high');
                 INSERT INTO ducklake_inlined_data_1_2 VALUES
                   (5, 2, NULL, 200, 'v2_low'),
                   ({high_rid_v2}, 2, NULL, 201, 'v2_high');"
            ))
            .unwrap();
        }

        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();
        let dmeta = src.ducklake_diff_metadata().unwrap();
        assert_eq!(dmeta.inlined_tables.len(), 2);
        assert_eq!(dmeta.inlined_tables[0].file_idx, INLINED_FILE_IDX_BIT);
        assert_eq!(dmeta.inlined_tables[1].file_idx, INLINED_FILE_IDX_BIT | 1);

        // (a) Skip inlined_tables[0] (0x8000_0000): must still emit all rows from inlined_tables[1],
        // including row_id=5 whose tagged_file_idx is 0x8000_0000.
        let mut opts_a = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_a.skip_file_indices.insert(INLINED_FILE_IDX_BIT);
        let mut rx_a = src.open_indexed_scan(opts_a).unwrap();
        let mut got_a = Vec::new();
        while let Some(item) = rx_a.recv().await {
            let ib = item.unwrap();
            let ids = ib
                .batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for i in 0..ib.batch.num_rows() {
                got_a.push(ids.value(i));
            }
        }
        got_a.sort_unstable();
        assert_eq!(got_a, vec![200, 201]);

        // (b) Skip inlined_tables[1] (0x8000_0001): must still emit all rows from inlined_tables[0],
        // including row_id=(1<<32)+42 whose tagged_file_idx is 0x8000_0001.
        let mut opts_b = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_b.skip_file_indices.insert(INLINED_FILE_IDX_BIT | 1);
        let mut rx_b = src.open_indexed_scan(opts_b).unwrap();
        let mut got_b = Vec::new();
        while let Some(item) = rx_b.recv().await {
            let ib = item.unwrap();
            let ids = ib
                .batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for i in 0..ib.batch.num_rows() {
                got_b.push(ids.value(i));
            }
        }
        got_b.sort_unstable();
        assert_eq!(got_b, vec![100, 101]);
    }

    #[tokio::test]
    async fn ducklake_name_mapping_drop_and_readd_same_name_uses_initial_default() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("drop_readd_map.sqlite");
        let data_dir = dir.path().join("data");
        let tbl_dir = data_dir.join("main/items");
        std::fs::create_dir_all(&tbl_dir).unwrap();

        // Parquet file has NO PARQUET:field_id metadata, with columns `id` and `old_col`.
        let pq_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("old_col", DataType::Utf8, true),
        ]));
        let pq_batch = RecordBatch::try_new(
            pq_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["stale_val1", "stale_val2"])),
            ],
        )
        .unwrap();
        write_parquet_with_field_ids(&tbl_dir.join("mapped.parquet"), &pq_batch);

        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(&format!(
                "CREATE TABLE ducklake_column_mapping(mapping_id BIGINT, table_id BIGINT, \"type\" VARCHAR);
                 CREATE TABLE ducklake_name_mapping(mapping_id BIGINT, column_id BIGINT, source_name VARCHAR, target_field_id BIGINT, parent_column BIGINT, is_partition BIGINT);
                 INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('data_path', '{}', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10), (2, '2026-01-02 00:00:00+00', 2, 20, 20);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1, NULL);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'items', 'items/', 1);
                 INSERT INTO ducklake_column VALUES
                   (1, 0, NULL, 1, 1, 'id', 'int64', NULL, NULL, 0, NULL, NULL, NULL),
                   (2, 0, 2, 1, 2, 'old_col', 'varchar', NULL, NULL, 1, NULL, NULL, NULL),
                   (3, 2, NULL, 1, 3, 'old_col', 'varchar', 'new_def', '''new_def''', 1, NULL, 'expression', NULL);
                 INSERT INTO ducklake_column_mapping VALUES (7, 1, 'map_by_name');
                 INSERT INTO ducklake_name_mapping VALUES
                   (7, 1, 'id', 1, NULL, 0),
                   (7, 2, 'old_col', 2, NULL, 0);
                 INSERT INTO ducklake_data_file VALUES
                   (10, 1, 1, NULL, 0, 'mapped.parquet', 1, 'parquet', 2, 1024, 128, 0, NULL, NULL, 7, NULL, 1);",
                data_dir.display()
            ))
            .unwrap();
        }

        // Snapshot 1: column_id=2 ('old_col') is mapped by mapping_id=7 -> reads stale values.
        let src1 = open_source(&format!("ducklake:sqlite:{}@1", db_path.display()))
            .await
            .unwrap();
        let batches1 = collect_indexed_batches(src1.as_ref(), None).await;
        let mut got1 = Vec::new();
        for ib in &batches1 {
            let ids = ib
                .batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let vals = ib
                .batch
                .column_by_name("old_col")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..ib.batch.num_rows() {
                got1.push((ids.value(i), vals.value(i).to_owned()));
            }
        }
        got1.sort_by_key(|x| x.0);
        assert_eq!(
            got1,
            vec![(1, "stale_val1".to_owned()), (2, "stale_val2".to_owned())]
        );

        // Snapshot 2: column_id=2 dropped, column_id=3 ('old_col') added with initial_default='new_def'.
        // Must NOT fall back to Parquet column name 'old_col' and leak stale_val1/stale_val2!
        let src2 = open_source(&format!("ducklake:sqlite:{}@2", db_path.display()))
            .await
            .unwrap();
        let batches2 = collect_indexed_batches(src2.as_ref(), None).await;
        let mut got2 = Vec::new();
        for ib in &batches2 {
            let ids = ib
                .batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let vals = ib
                .batch
                .column_by_name("old_col")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..ib.batch.num_rows() {
                got2.push((ids.value(i), vals.value(i).to_owned()));
            }
        }
        got2.sort_by_key(|x| x.0);
        assert_eq!(
            got2,
            vec![(1, "new_def".to_owned()), (2, "new_def".to_owned())]
        );

        let hydrated = src2
            .hydrate_rows(
                &[HydrationRequest {
                    file_idx: 0,
                    row_offsets: vec![0, 1],
                }],
                &["id".to_owned(), "old_col".to_owned()],
            )
            .await
            .unwrap();
        assert_eq!(hydrated.len(), 1);
        let h_vals = hydrated[0]
            .batch
            .column_by_name("old_col")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(h_vals.value(0), "new_def");
        assert_eq!(h_vals.value(1), "new_def");
    }

    async fn collect_hashed_scan(
        src: &dyn LakeSource,
        opts: ScanOptions,
        plan: Arc<CompiledHashPlan>,
    ) -> (Vec<(RowLoc, u128, u64)>, u64, Vec<u64>) {
        let mut rx = src.open_hashed_scan(opts, plan).unwrap();
        let mut records = Vec::new();
        let mut total_canon = 0_u64;
        let mut per_chunk_canons = Vec::new();
        while let Some(item) = rx.recv().await {
            let chunk = item.unwrap();
            total_canon = total_canon.saturating_add(chunk.canonicalized_float_count);
            per_chunk_canons.push(chunk.canonicalized_float_count);
            for rec in chunk.records {
                records.push((rec.loc, rec.pk_hash, rec.val_hash));
            }
        }
        records.sort_by_key(|(loc, _, _)| (loc.file_idx, loc.row_offset));
        (records, total_canon, per_chunk_canons)
    }

    #[tokio::test]
    async fn ducklake_default_path_b_parity_all_types_and_errors() {
        use arrow_buffer::i256;
        use arrow_schema::{IntervalUnit, TimeUnit};
        use lakediff_core::canonical::TzKind;
        use lakediff_core::hasher::ColumnarHasher;

        let acc_len = 7_usize;
        let seed = 0x9e37_79b9_7f4a_7c15_u128;

        let list_float_dt =
            DataType::List(Arc::new(Field::new("element", DataType::Float64, true)));
        let struct_dt = DataType::Struct(
            vec![
                Field::new("a", DataType::Int32, true),
                Field::new("f", DataType::Float64, true),
            ]
            .into(),
        );
        let map_dt = DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(
                    vec![
                        Field::new("key", DataType::Utf8, false),
                        Field::new("value", DataType::Float32, true),
                    ]
                    .into(),
                ),
                false,
            )),
            false,
        );

        let valid_cases: Vec<(DataType, DefaultScalar, u64)> = vec![
            (DataType::Int64, DefaultScalar::Null, 0),
            (DataType::Float64, DefaultScalar::Null, 0),
            (DataType::Utf8, DefaultScalar::Null, 0),
            (DataType::Decimal128(10, 2), DefaultScalar::Null, 0),
            (
                DataType::Timestamp(TimeUnit::Microsecond, None),
                DefaultScalar::Null,
                0,
            ),
            (list_float_dt.clone(), DefaultScalar::Null, 0),
            (struct_dt.clone(), DefaultScalar::Null, 0),
            (DataType::Null, DefaultScalar::Int(42), 0),
            (DataType::Boolean, DefaultScalar::Bool(true), 0),
            (DataType::Boolean, DefaultScalar::Bool(false), 0),
            (DataType::Int8, DefaultScalar::Int(-12), 0),
            (DataType::Int16, DefaultScalar::Int(1234), 0),
            (DataType::Int32, DefaultScalar::Int(-567_890), 0),
            (DataType::Int64, DefaultScalar::Int(9_000_000_000), 0),
            (DataType::UInt8, DefaultScalar::UInt(250), 0),
            (DataType::UInt16, DefaultScalar::UInt(65_000), 0),
            (DataType::UInt32, DefaultScalar::UInt(3_000_000_000), 0),
            (
                DataType::UInt64,
                DefaultScalar::UInt(u128::from(u64::MAX)),
                0,
            ),
            (DataType::Float32, DefaultScalar::Float32(1.5), 0),
            (DataType::Float32, DefaultScalar::Float32(-0.0), 1),
            (DataType::Float32, DefaultScalar::Float32(f32::NAN), 1),
            (DataType::Float64, DefaultScalar::Float64(2.5), 0),
            (DataType::Float64, DefaultScalar::Float64(-0.0), 1),
            (DataType::Float64, DefaultScalar::Float64(f64::NAN), 1),
            (
                DataType::Decimal128(18, 4),
                DefaultScalar::decimal128(1_234_500, 4),
                0,
            ),
            (
                DataType::Decimal256(38, 6),
                DefaultScalar::Decimal {
                    unscaled: i256::from_i128(987_654_321),
                    scale: 6,
                },
                0,
            ),
            (DataType::Utf8, DefaultScalar::String("hello".to_owned()), 0),
            (
                DataType::Binary,
                DefaultScalar::Binary(vec![1, 2, 3, 255]),
                0,
            ),
            (
                DataType::FixedSizeBinary(16),
                DefaultScalar::Binary(vec![0xab; 16]),
                0,
            ),
            (DataType::Date32, DefaultScalar::DateDays(20_454), 0),
            (
                DataType::Time64(TimeUnit::Microsecond),
                DefaultScalar::Int(12_345_678),
                0,
            ),
            (
                DataType::Timestamp(TimeUnit::Second, None),
                DefaultScalar::TimestampNs {
                    nanos: 1_700_000_000_000_000_000,
                    tz: TzKind::LocalNaive,
                },
                0,
            ),
            (
                DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
                DefaultScalar::TimestampNs {
                    nanos: 1_700_000_000_123_000_000,
                    tz: TzKind::UtcInstant,
                },
                0,
            ),
            (
                DataType::Timestamp(TimeUnit::Microsecond, Some("+02:00".into())),
                DefaultScalar::TimestampNs {
                    nanos: 1_700_000_000_123_456_000,
                    tz: TzKind::UtcInstant,
                },
                0,
            ),
            (
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                DefaultScalar::TimestampNs {
                    nanos: 1_700_000_000_123_456_789,
                    tz: TzKind::LocalNaive,
                },
                0,
            ),
            (
                DataType::Interval(IntervalUnit::MonthDayNano),
                DefaultScalar::String("1 year 2 months 3 days 00:00:05.5".to_owned()),
                0,
            ),
            (
                list_float_dt.clone(),
                DefaultScalar::List(vec![
                    DefaultScalar::Float64(-0.0),
                    DefaultScalar::Float64(f64::NAN),
                    DefaultScalar::Float64(1.25),
                ]),
                2,
            ),
            (
                struct_dt.clone(),
                DefaultScalar::Struct(vec![
                    ("a".to_owned(), DefaultScalar::Int(7)),
                    ("f".to_owned(), DefaultScalar::Float64(-0.0)),
                ]),
                1,
            ),
            (
                map_dt.clone(),
                DefaultScalar::Map(vec![(
                    DefaultScalar::String("k".to_owned()),
                    DefaultScalar::Float32(f32::NAN),
                )]),
                1,
            ),
        ];

        for (dt, scalar, per_row_canon) in &valid_cases {
            let mut acc_a = vec![ROW_INIT_SEED; acc_len];
            let mut acc_b = vec![ROW_INIT_SEED; acc_len];
            let mut acc_def = vec![ROW_INIT_SEED; acc_len];

            let arr_a = build_constant_array(dt, scalar, acc_len).unwrap();
            let mut col_acc_a = ColumnMajorAccumulator::default();
            col_acc_a
                .fold_array_into(&mut acc_a, arr_a.as_ref(), seed)
                .unwrap();
            let canon_a = col_acc_a.take_canonicalized_float_count();

            let arr_b = build_constant_array(dt, scalar, 1).unwrap();
            let mut canon_b = 0_u64;
            ColumnMajorAccumulator::fold_single_element_array_into(
                &mut acc_b,
                arr_b.as_ref(),
                seed,
                &mut canon_b,
            )
            .unwrap();

            let mut canon_def = 0_u64;
            ColumnMajorAccumulator::fold_default_into(&mut acc_def, scalar, seed, &mut canon_def);

            assert_eq!(acc_a, acc_b, "hash mismatch for ({dt:?}, {scalar:?})");
            assert_eq!(canon_a, canon_b, "canon mismatch for ({dt:?}, {scalar:?})");
            assert_eq!(
                canon_b,
                per_row_canon * (acc_len as u64),
                "canon scaling mismatch for ({dt:?}, {scalar:?})"
            );

            // Decimal/Timestamp/Interval/Binary scalars also match fold_default_into directly
            // when the Arrow target type represents the exact same canonical domain.
            if !matches!(
                dt,
                DataType::Null
                    | DataType::Decimal128(_, _)
                    | DataType::Decimal256(_, _)
                    | DataType::Time64(_)
                    | DataType::Interval(_)
                    | DataType::List(_)
                    | DataType::Struct(_)
                    | DataType::Map(_, _)
            ) {
                assert_eq!(
                    acc_b, acc_def,
                    "fold_default_into mismatch for ({dt:?}, {scalar:?})"
                );
                assert_eq!(canon_b, canon_def);
            }
        }

        let error_cases: Vec<(DataType, DefaultScalar)> = vec![
            (DataType::Int8, DefaultScalar::Int(200)),
            (DataType::Int16, DefaultScalar::Int(40_000)),
            (
                DataType::Int32,
                DefaultScalar::Int(i128::from(i32::MAX) + 1),
            ),
            (
                DataType::Int64,
                DefaultScalar::Int(i128::from(i64::MAX) + 1),
            ),
            (DataType::UInt8, DefaultScalar::UInt(256)),
            (DataType::UInt16, DefaultScalar::UInt(70_000)),
            (
                DataType::UInt32,
                DefaultScalar::UInt(u128::from(u32::MAX) + 1),
            ),
            (
                DataType::UInt64,
                DefaultScalar::UInt(u128::from(u64::MAX) + 1),
            ),
            (
                DataType::Decimal128(18, 4),
                DefaultScalar::Decimal {
                    unscaled: i256::MAX,
                    scale: 4,
                },
            ),
            (
                DataType::FixedSizeBinary(16),
                DefaultScalar::Binary(vec![1, 2, 3]),
            ),
            (DataType::Date32, DefaultScalar::DateDays(i64::MAX)),
            (
                DataType::Time64(TimeUnit::Microsecond),
                DefaultScalar::Int(i128::MAX),
            ),
            (
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                DefaultScalar::TimestampNs {
                    nanos: i128::MAX,
                    tz: TzKind::LocalNaive,
                },
            ),
            (
                DataType::Interval(IntervalUnit::MonthDayNano),
                DefaultScalar::String("not_an_interval".to_owned()),
            ),
            (DataType::Int32, DefaultScalar::String("oops".to_owned())),
            (DataType::Boolean, DefaultScalar::Int(1)),
            (DataType::Utf8, DefaultScalar::Bool(true)),
        ];

        for (dt, scalar) in &error_cases {
            let err_1 = build_constant_array(dt, scalar, 1).unwrap_err();
            let err_n = build_constant_array(dt, scalar, acc_len).unwrap_err();
            assert_eq!(
                std::mem::discriminant(&err_1),
                std::mem::discriminant(&err_n),
                "error variant mismatch for ({dt:?}, {scalar:?})"
            );
        }

        // End-to-end DuckLakeSource::open_hashed_scan Path A vs Path B parity with evolved Default columns
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("default_parity.sqlite");
        let data_dir = dir.path().join("data");
        let tbl_dir = data_dir.join("main/items");
        std::fs::create_dir_all(&tbl_dir).unwrap();

        let pq_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_KEY.to_owned(),
                "1".to_owned(),
            )])),
            Field::new("val", DataType::Float64, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_KEY.to_owned(),
                "2".to_owned(),
            )])),
        ]));
        let pq_batch = RecordBatch::try_new(
            pq_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(Float64Array::from(vec![
                    Some(1.0),
                    Some(-0.0),
                    None,
                    Some(f64::NAN),
                    Some(4.5),
                ])),
            ],
        )
        .unwrap();
        write_parquet_with_field_ids(&tbl_dir.join("part-0.parquet"), &pq_batch);

        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(&format!(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('data_path', '{}', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1, NULL);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'items', 'items/', 1);
                 INSERT INTO ducklake_column VALUES
                   (1, 0, NULL, 1, 1, 'id', 'int64', NULL, NULL, 0, NULL, NULL, NULL),
                   (2, 0, NULL, 1, 2, 'val', 'float64', NULL, NULL, 1, NULL, NULL, NULL),
                   (3, 1, NULL, 1, 3, 'def_neg_zero', 'float64', '-0.0', '-0.0', 1, NULL, 'literal', NULL),
                   (4, 1, NULL, 1, 4, 'def_nan', 'float32', 'nan', 'nan', 1, NULL, 'literal', NULL),
                   (5, 1, NULL, 1, 5, 'def_str', 'varchar', 'init', '''init''', 1, NULL, 'expression', NULL),
                   (6, 1, NULL, 1, 6, 'def_dec', 'decimal(10,2)', '12.34', '12.34', 1, NULL, 'literal', NULL),
                   (7, 1, NULL, 1, 7, 'def_null', 'int32', NULL, 'NULL', 1, NULL, 'literal', NULL);
                 INSERT INTO ducklake_data_file VALUES
                   (10, 1, 1, NULL, 0, 'part-0.parquet', 1, 'parquet', 5, 1024, 128, 100, NULL, NULL, NULL, NULL, 1);",
                data_dir.display()
            ))
            .unwrap();
        }

        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();

        let value_cols = vec![
            "val".to_owned(),
            "def_neg_zero".to_owned(),
            "def_nan".to_owned(),
            "def_str".to_owned(),
            "def_dec".to_owned(),
            "def_null".to_owned(),
        ];
        let hash_plan = Arc::new(CompiledHashPlan::for_snapshot(
            &["id".to_owned(), DUCKLAKE_ROW_ID_COL.to_owned()],
            &value_cols,
        ));
        let mut proj_cols = vec!["id".to_owned(), DUCKLAKE_ROW_ID_COL.to_owned()];
        proj_cols.extend(value_cols.clone());

        let mut opts_a = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_a.projected_columns = Some(proj_cols.clone());
        opts_a.force_path = ScanPathOverride::ForceNormal;
        let (recs_a, canon_a, chunks_a) =
            collect_hashed_scan(src.as_ref(), opts_a, Arc::clone(&hash_plan)).await;

        let mut opts_b = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_b.projected_columns = Some(proj_cols.clone());
        opts_b.force_path = ScanPathOverride::ForceOneCol;
        let (recs_b, canon_b, chunks_b) =
            collect_hashed_scan(src.as_ref(), opts_b, Arc::clone(&hash_plan)).await;

        let mut opts_win = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_win.projected_columns = Some(proj_cols.clone());
        opts_win.force_path = ScanPathOverride::ForceOneCol;
        opts_win.max_window_rows = Some(2);
        let (recs_win, canon_win, chunks_win) =
            collect_hashed_scan(src.as_ref(), opts_win, Arc::clone(&hash_plan)).await;

        // Tiny budget exhausts StatePool down to FallbackBoundedMultiCol
        let tiny_budget = Arc::new(MemoryBudget::new(1024));
        let _hold = tiny_budget.try_reserve_state(tiny_budget.state_limit());
        let mut opts_fb = ScanOptions::with_budget(Arc::clone(&tiny_budget));
        opts_fb.projected_columns = Some(proj_cols.clone());
        opts_fb.force_path = ScanPathOverride::ForceOneCol;
        let (recs_fb, canon_fb, _) =
            collect_hashed_scan(src.as_ref(), opts_fb, Arc::clone(&hash_plan)).await;

        // 2 physical canonicalized floats (-0.0, NaN) + 5 * 2 default canonicalized floats = 12
        assert_eq!(canon_a, 12);
        assert_eq!(canon_b, 12);
        assert_eq!(canon_win, 12);
        assert_eq!(canon_fb, 12);
        assert_eq!(chunks_a.iter().sum::<u64>(), 12);
        assert_eq!(chunks_b.iter().sum::<u64>(), 12);
        assert_eq!(chunks_win.iter().sum::<u64>(), 12);
        assert!(chunks_win.len() >= 3);
        assert_eq!(recs_a, recs_b);
        assert_eq!(recs_a, recs_win);
        assert_eq!(recs_a, recs_fb);

        // Verify parity against direct ColumnarHasher on open_indexed_scan
        let indexed = collect_indexed_batches(src.as_ref(), Some(proj_cols)).await;
        let mut hasher = ColumnarHasher::new();
        let mut expected = Vec::new();
        for ib in &indexed {
            let schema = ib.batch.schema();
            let k_idx = [
                schema.index_of("id").unwrap(),
                schema.index_of(DUCKLAKE_ROW_ID_COL).unwrap(),
            ];
            let v_idx: Vec<usize> = value_cols
                .iter()
                .map(|c| schema.index_of(c).unwrap())
                .collect();
            let v_refs: Vec<&str> = value_cols.iter().map(String::as_str).collect();
            let pks = hasher
                .hash_columns(&ib.batch, &k_idx, &["id", DUCKLAKE_ROW_ID_COL])
                .unwrap()
                .to_vec();
            let vals = hasher
                .hash_columns_u64(&ib.batch, &v_idx, &v_refs)
                .unwrap()
                .to_vec();
            for i in 0..ib.batch.num_rows() {
                expected.push((
                    RowLoc {
                        file_idx: ib.file_idx,
                        row_offset: ib.row_offsets.row_offset(i),
                    },
                    pks[i],
                    vals[i],
                ));
            }
        }
        expected.sort_by_key(|(loc, _, _)| (loc.file_idx, loc.row_offset));
        assert_eq!(recs_a, expected);

        // End-to-end error parity: overflowing Int8 default ('200') fails identically in Path A and Path B.
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "INSERT INTO ducklake_column VALUES
                   (8, 1, NULL, 1, 8, 'bad_i8', 'int8', '200', '200', 1, NULL, 'literal', NULL);",
            )
            .unwrap();
        }
        let err_src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();
        let err_plan = Arc::new(CompiledHashPlan::for_snapshot(
            &["id".to_owned()],
            &["bad_i8".to_owned()],
        ));
        let err_proj = Some(vec!["id".to_owned(), "bad_i8".to_owned()]);

        let mut err_opts_a = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        err_opts_a.projected_columns = err_proj.clone();
        err_opts_a.force_path = ScanPathOverride::ForceNormal;
        let mut rx_err_a = err_src
            .open_hashed_scan(err_opts_a, Arc::clone(&err_plan))
            .unwrap();
        let res_err_a = rx_err_a.recv().await.unwrap().unwrap_err();

        let mut err_opts_b = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        err_opts_b.projected_columns = err_proj;
        err_opts_b.force_path = ScanPathOverride::ForceOneCol;
        let mut rx_err_b = err_src.open_hashed_scan(err_opts_b, err_plan).unwrap();
        let res_err_b = rx_err_b.recv().await.unwrap().unwrap_err();

        assert_eq!(
            std::mem::discriminant(&res_err_a),
            std::mem::discriminant(&res_err_b)
        );
        assert!(res_err_a.to_string().contains("overflows Int8"));
        assert!(res_err_b.to_string().contains("overflows Int8"));
    }

    #[tokio::test]
    async fn ducklake_hashed_scan_zero_row_rg_skip_row_groups_and_rowid_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("multi_rg.sqlite");
        let data_dir = dir.path().join("data");
        let tbl_dir = data_dir.join("main/items");
        std::fs::create_dir_all(&tbl_dir).unwrap();

        // Write a 3-RG Parquet file: RG0 = 2 rows, RG1 = 0 rows, RG2 = 3 rows.
        // Include _ducklake_internal_row_id with wrong type (Utf8) to force row-by-row synthetic fallback!
        let pq_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_KEY.to_owned(),
                "1".to_owned(),
            )])),
            Field::new(INTERNAL_ROW_ID_NAME, DataType::Utf8, true),
        ]));
        let pq_path = tbl_dir.join("multi.parquet");
        {
            let file = File::create(&pq_path).unwrap();
            let mut writer = ArrowWriter::try_new(file, Arc::clone(&pq_schema), None).unwrap();
            let b0 = RecordBatch::try_new(
                Arc::clone(&pq_schema),
                vec![
                    Arc::new(Int64Array::from(vec![10, 11])),
                    Arc::new(StringArray::from(vec!["bad0", "bad1"])),
                ],
            )
            .unwrap();
            writer.write(&b0).unwrap();
            writer.flush().unwrap();

            // RG1: 0 rows
            let b1 = RecordBatch::new_empty(Arc::clone(&pq_schema));
            writer.write(&b1).unwrap();
            writer.flush().unwrap();

            // RG2: 3 rows
            let b2 = RecordBatch::try_new(
                Arc::clone(&pq_schema),
                vec![
                    Arc::new(Int64Array::from(vec![12, 13, 14])),
                    Arc::new(StringArray::from(vec!["bad2", "bad3", "bad4"])),
                ],
            )
            .unwrap();
            writer.write(&b2).unwrap();
            writer.close().unwrap();
        }

        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(&format!(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('data_path', '{}', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1, NULL);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'items', 'items/', 1);
                 INSERT INTO ducklake_column VALUES
                   (1, 0, NULL, 1, 1, 'id', 'int64', NULL, NULL, 0, NULL, NULL, NULL);
                 INSERT INTO ducklake_data_file VALUES
                   (10, 1, 1, NULL, 0, 'multi.parquet', 1, 'parquet', 5, 1024, 128, 500, NULL, NULL, NULL, NULL, 3);",
                data_dir.display()
            ))
            .unwrap();
        }

        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();

        // Inherit LakeSource::exact_key_bounds default -> Ok(Vec::new())
        assert!(src.exact_key_bounds("id").await.unwrap().is_empty());

        let hash_plan = Arc::new(CompiledHashPlan::for_snapshot(
            &[DUCKLAKE_ROW_ID_COL.to_owned()],
            &["id".to_owned()],
        ));
        let proj = Some(vec![DUCKLAKE_ROW_ID_COL.to_owned(), "id".to_owned()]);

        let mut opts_a = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_a.projected_columns = proj.clone();
        opts_a.skip_row_groups.insert(0, HashSet::from([0]));
        opts_a.force_path = ScanPathOverride::ForceNormal;
        let (recs_a, _, _) =
            collect_hashed_scan(src.as_ref(), opts_a, Arc::clone(&hash_plan)).await;

        let mut opts_b = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts_b.projected_columns = proj;
        opts_b.skip_row_groups.insert(0, HashSet::from([0]));
        opts_b.force_path = ScanPathOverride::ForceOneCol;
        let (recs_b, _, _) =
            collect_hashed_scan(src.as_ref(), opts_b, Arc::clone(&hash_plan)).await;

        assert_eq!(recs_a.len(), 3);
        assert_eq!(
            recs_a
                .iter()
                .map(|(loc, _, _)| loc.row_offset)
                .collect::<Vec<_>>(),
            vec![2, 3, 4]
        );
        assert_eq!(recs_a, recs_b);
    }

    #[tokio::test]
    async fn ducklake_hydrate_columns_cached_page_split_and_schema_hint_parity() {
        use parquet::file::properties::WriterProperties;

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("hydrate_cached.sqlite");
        let data_dir = dir.path().join("data");
        let tbl_dir = data_dir.join("main/blobs");
        std::fs::create_dir_all(&tbl_dir).unwrap();

        // Write a wide multi-page Parquet file so page splits occur across columns.
        let pq_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_KEY.to_owned(),
                "1".to_owned(),
            )])),
            Field::new("blob", DataType::Utf8, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_KEY.to_owned(),
                "2".to_owned(),
            )])),
        ]));
        let ids: Vec<i64> = (0..12).collect();
        let blobs: Vec<String> = (0..12)
            .map(|i| format!("row_{i:02}_{}", "x".repeat(5000)))
            .collect();
        let pq_batch = RecordBatch::try_new(
            Arc::clone(&pq_schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(blobs)),
            ],
        )
        .unwrap();
        let pq_path = tbl_dir.join("wide.parquet");
        {
            let file = File::create(&pq_path).unwrap();
            let props = WriterProperties::builder()
                .set_data_page_size_limit(8 * 1024)
                .set_write_batch_size(2)
                .build();
            let mut writer =
                ArrowWriter::try_new(file, Arc::clone(&pq_schema), Some(props)).unwrap();
            writer.write(&pq_batch).unwrap();
            writer.close().unwrap();
        }

        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_1_schema(&conn);
            conn.execute_batch(&format!(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.1', NULL, NULL), ('data_path', '{}', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1, NULL);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'blobs', 'blobs/', 1);
                 INSERT INTO ducklake_column VALUES
                   (1, 0, NULL, 1, 1, 'id', 'int64', NULL, NULL, 0, NULL, NULL, NULL),
                   (2, 0, NULL, 1, 2, 'blob', 'varchar', NULL, NULL, 1, NULL, NULL, NULL),
                   (3, 1, NULL, 1, 3, 'tag', 'varchar', 'def_tag', '''def_tag''', 1, NULL, 'expression', NULL);
                 INSERT INTO ducklake_data_file VALUES
                   (10, 1, 1, NULL, 0, 'wide.parquet', 1, 'parquet', 12, 65536, 256, 1000, NULL, NULL, NULL, NULL, 1);",
                data_dir.display()
            ))
            .unwrap();
        }

        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();

        let fp = src.scan_footprint(None).await.unwrap();
        assert!(fp.est_row_bytes >= 4096);
        assert!(fp.max_rg_proj_data_bytes > 0);
        assert!(fp.max_col_proj_bytes > 0);

        let reqs = vec![HydrationRequest {
            file_idx: 0,
            row_offsets: vec![0, 3, 5, 7, 11],
        }];
        let cols = vec![
            "id".to_owned(),
            "blob".to_owned(),
            "tag".to_owned(),
            DUCKLAKE_ROW_ID_COL.to_owned(),
        ];
        let budget = MemoryBudget::default();

        let std_batches = src
            .hydrate_rows_with_budget(&reqs, &cols, &budget)
            .await
            .unwrap();
        let cached_batches = src
            .hydrate_columns_cached(&reqs, &cols, &budget)
            .await
            .unwrap();

        let flatten = |batches: &[HydratedBatch]| -> Vec<(u32, i64, String, String, i64)> {
            let mut rows = Vec::new();
            let mut hasher = lakediff_core::hasher::ColumnarHasher::new();
            for hb in batches {
                let b = &hb.batch;
                let ids = b
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let tags = b
                    .column_by_name("tag")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                let rids = b
                    .column_by_name(DUCKLAKE_ROW_ID_COL)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let blob_hashes = hasher.hash_columns(b, &[1], &["blob"]).unwrap().to_vec();
                for i in 0..b.num_rows() {
                    rows.push((
                        hb.row_offsets[i],
                        ids.value(i),
                        format!("{:032x}", blob_hashes[i]),
                        tags.value(i).to_owned(),
                        rids.value(i),
                    ));
                }
            }
            rows
        };

        let std_rows = flatten(&std_batches);
        let cached_rows = flatten(&cached_batches);
        assert_eq!(std_rows, cached_rows);
        assert_eq!(
            std_rows.iter().map(|r| (r.0, r.1, r.4)).collect::<Vec<_>>(),
            vec![
                (0, 0, 1000),
                (3, 3, 1003),
                (5, 5, 1005),
                (7, 7, 1007),
                (11, 11, 1011),
            ]
        );
    }

    /// Build a one-file DuckLake catalog (3 Parquet rows + 1 inlined row), apply `mutation`,
    /// and return what `open_source` + `snapshot_meta` report.
    async fn open_ducklake_with_mutation(mutation: &str) -> Result<u64> {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("nullcat.sqlite");
        let data_dir = dir.path().join("data");
        let pq_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_KEY.to_owned(),
                "1".to_owned(),
            )])),
        ]));
        let pq_batch = RecordBatch::try_new(
            Arc::clone(&pq_schema),
            vec![Arc::new(Int64Array::from(vec![10, 11, 12]))],
        )
        .unwrap();
        write_parquet_with_field_ids(&data_dir.join("main/items/part-0.parquet"), &pq_batch);

        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            create_ducklake_v1_0_schema(&conn);
            conn.execute_batch(&format!(
                "INSERT INTO ducklake_metadata VALUES ('version', '1.0', NULL, NULL), ('data_path', '{}', NULL, NULL);
                 INSERT INTO ducklake_snapshot VALUES (1, '2026-01-01 00:00:00+00', 1, 10, 10);
                 INSERT INTO ducklake_schema VALUES (0, 's0', 0, NULL, 'main', 'main/', 1);
                 INSERT INTO ducklake_table VALUES (1, 't1', 0, NULL, 0, 'items', 'items/', 1);
                 INSERT INTO ducklake_column VALUES (1, 0, NULL, 1, 1, 'id', 'int64', NULL, NULL, 0, NULL);
                 INSERT INTO ducklake_data_file VALUES (10, 1, 1, NULL, 0, 'part-0.parquet', 1, 'parquet', 3, 1024, 128, 100, NULL, NULL, NULL, NULL);
                 INSERT INTO ducklake_schema_versions VALUES (0, 1, 1);
                 INSERT INTO ducklake_inlined_data_tables VALUES (1, 'ducklake_inlined_data_1_1', 1);
                 CREATE TABLE ducklake_inlined_data_1_1(row_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, id BIGINT);
                 INSERT INTO ducklake_inlined_data_1_1 VALUES (0, 1, NULL, 1);
                 CREATE TABLE ducklake_inlined_delete_1(file_id BIGINT, row_id BIGINT, begin_snapshot BIGINT);
                 {mutation}",
                data_dir.display()
            ))
            .unwrap();
        }
        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display())).await?;
        Ok(src.snapshot_meta().await?.total_rows)
    }

    #[tokio::test]
    async fn ducklake_null_required_catalog_columns_fail_closed() {
        // Baseline: the valid catalog reads 3 Parquet rows + 1 inlined row.
        assert_eq!(open_ducklake_with_mutation("").await.unwrap(), 4);

        // Each mutation NULLs a column the DuckLake spec always populates. Reading on would
        // silently drop or misplace rows, so each must be an error naming table and column.
        let cases = [
            (
                "UPDATE ducklake_data_file SET record_count = NULL;",
                "ducklake_data_file.record_count",
            ),
            (
                "UPDATE ducklake_data_file SET data_file_id = NULL;",
                "ducklake_data_file.data_file_id",
            ),
            (
                "UPDATE ducklake_inlined_data_tables SET table_name = NULL;",
                "ducklake_inlined_data_tables.table_name",
            ),
            (
                "INSERT INTO ducklake_inlined_delete_1 VALUES (10, NULL, 1);",
                "ducklake_inlined_delete_1.row_id",
            ),
            (
                "INSERT INTO ducklake_inlined_delete_1 VALUES (NULL, 0, 1);",
                "ducklake_inlined_delete_1.file_id",
            ),
            (
                "INSERT INTO ducklake_delete_file VALUES (20, 1, 1, NULL, NULL, 'del.parquet', 1, 'parquet', 1, 10, 10, NULL, NULL);",
                "ducklake_delete_file.data_file_id",
            ),
            (
                "UPDATE ducklake_snapshot SET schema_version = NULL;",
                "ducklake_snapshot.schema_version",
            ),
            (
                "UPDATE ducklake_column SET column_name = NULL;",
                "ducklake_column.column_name",
            ),
        ];
        let mut failures = Vec::new();
        for (mutation, column) in cases {
            match open_ducklake_with_mutation(mutation).await {
                Ok(rows) => failures.push(format!("`{mutation}` read as {rows} rows")),
                Err(e) => {
                    let msg = e.to_string();
                    if !(msg.contains(column) && msg.contains("NULL")) {
                        failures.push(format!("`{mutation}` error does not name {column}: {msg}"));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
