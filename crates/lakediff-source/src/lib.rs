pub mod delta;
pub mod ducklake;
pub mod parquet_local;
pub mod parquet_remote;
pub mod puffin;
pub mod row_counts;
pub mod traits;
pub mod uri;

use lakediff_core::Result;

pub use delta::DeltaSource;
pub use ducklake::DuckLakeSource;
pub use parquet_local::LocalParquetSource;
pub use parquet_remote::{ObjectStoreReader, RemoteParquetSource};
pub use puffin::{decode_deletion_vector_v1, decode_puffin_dvs};
pub use traits::{
    BatchObserverFactory, ChunkHashOutcome, ColumnStatsMeta, DuckLakeDataFileDiffMeta,
    DuckLakeDiffMetadata, DuckLakeFileColumnStat, DuckLakeInlinedTableDiffMeta, ExactKeyInterval,
    FileContentIdentity, FileMeta, HashedBatchChunk, HydratedBatch, HydrationRequest,
    INLINED_FILE_IDX_BIT, IndexedBatch, KeyTimeUnit, LakeSource, LeafChunkDescriptor,
    PathBWindowPlan, RowGroupChunkDescriptor, RowGroupKeyBounds, RowGroupMeta, RowOffsetOrigin,
    ScanOptions, ScanPathOverride, StatsStatus, StoreKind, TableScanFootprint, TableSnapshotMeta,
    WorkerBatchObserver, decode_inlined_file_idx, decode_inlined_row_id, encode_inlined_file_idx,
    encode_inlined_row_loc, is_inlined_file_idx, reserve_path_b_window, should_use_one_col_path,
};
pub use uri::{
    DuckLakeCatalogUri, SnapshotSelector, SourceUri, parse_delta_uri, resolve_local_parquet_files,
    resolve_snapshot_shorthand,
};

/// Open a `LakeSource` from a local path, remote URI (`file://`, `s3://`, `r2://`, `gs://`,
/// `az://`, `http(s)://`), Delta Lake URI (`delta://` or directory with `_delta_log`), or
/// DuckLake catalog URI (`ducklake:`, `sqlite:`, `.ducklake`/`.sqlite`).
pub async fn open_source(uri: &str) -> Result<Box<dyn LakeSource>> {
    if let Some((target, version)) = parse_delta_uri(uri)? {
        let source = DeltaSource::open(uri.to_owned(), &target, version).await?;
        return Ok(Box::new(source));
    }
    let parsed = SourceUri::parse(uri)?;
    match &parsed {
        SourceUri::LocalPath(path) => {
            let source = LocalParquetSource::new(parsed.to_string(), path)?;
            Ok(Box::new(source))
        }
        SourceUri::S3 { .. }
        | SourceUri::R2 { .. }
        | SourceUri::Gcs { .. }
        | SourceUri::Azure { .. }
        | SourceUri::Http { .. } => {
            let source = RemoteParquetSource::from_uri(&parsed)?;
            Ok(Box::new(source))
        }
        SourceUri::DuckLake {
            catalog,
            snapshot,
            table,
        } => {
            let source =
                DuckLakeSource::open(parsed.to_string(), catalog, snapshot, table.as_deref())
                    .await?;
            Ok(Box::new(source))
        }
    }
}

/// Open a dataset composed of an explicit list of Parquet files (manifest-pinned file sets).
///
/// Every entry must be a local path (or `file://`) or every entry must be an object URI in the
/// same bucket/container. Entries are verified to exist (fail closed), de-duplicated (duplicates
/// are an error), and sorted; nothing else in the containing directory/prefix is scanned.
pub async fn open_source_files(
    uri_display: String,
    files: &[String],
) -> Result<Box<dyn LakeSource>> {
    if files.is_empty() {
        return Err(lakediff_core::LakeDiffError::InvalidUri {
            uri: uri_display,
            reason: "explicit file list is empty".to_owned(),
        });
    }
    let parsed: Vec<SourceUri> = files
        .iter()
        .map(|f| SourceUri::parse(f))
        .collect::<Result<_>>()?;
    if parsed.iter().all(|u| matches!(u, SourceUri::LocalPath(_))) {
        let paths: Vec<std::path::PathBuf> = parsed
            .into_iter()
            .filter_map(|u| match u {
                SourceUri::LocalPath(p) => Some(p),
                _ => None,
            })
            .collect();
        return Ok(Box::new(LocalParquetSource::from_files(
            uri_display,
            &paths,
        )?));
    }
    if parsed
        .iter()
        .any(|u| matches!(u, SourceUri::LocalPath(_) | SourceUri::DuckLake { .. }))
    {
        return Err(lakediff_core::LakeDiffError::InvalidUri {
            uri: uri_display,
            reason: "explicit file lists cannot mix local paths, DuckLake catalogs, and object-store URIs"
                .to_owned(),
        });
    }
    Ok(Box::new(RemoteParquetSource::from_explicit_uris(
        uri_display,
        &parsed,
    )?))
}

/// Read an `@filelist` file: one path/URI per line, `#` comments and blank lines ignored, and
/// relative local entries resolved against the list file's directory.
pub fn read_file_list(list_path: &std::path::Path) -> Result<Vec<String>> {
    let content = std::fs::read_to_string(list_path).map_err(|e| {
        lakediff_core::LakeDiffError::InvalidUri {
            uri: list_path.display().to_string(),
            reason: format!("cannot read file list: {e}"),
        }
    })?;
    let base = list_path.parent().map(std::path::Path::to_path_buf);
    let mut out = Vec::new();
    for line in content.lines() {
        let entry = line.trim();
        if entry.is_empty() || entry.starts_with('#') {
            continue;
        }
        let is_uri = entry.contains("://");
        let p = std::path::Path::new(entry);
        if !is_uri
            && p.is_relative()
            && let Some(b) = &base
            && !b.as_os_str().is_empty()
        {
            out.push(b.join(p).to_string_lossy().into_owned());
        } else {
            out.push(entry.to_owned());
        }
    }
    if out.is_empty() {
        return Err(lakediff_core::LakeDiffError::InvalidUri {
            uri: list_path.display().to_string(),
            reason: "file list contains no entries".to_owned(),
        });
    }
    Ok(out)
}

/// Open `spec`: either a normal URI, or `@path/to/list.txt` naming an explicit file list.
pub async fn open_source_spec(spec: &str) -> Result<Box<dyn LakeSource>> {
    if let Some(list) = spec.strip_prefix('@') {
        let files = read_file_list(std::path::Path::new(list))?;
        return open_source_files(spec.to_owned(), &files).await;
    }
    open_source(spec).await
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::fs::File;
    use std::path::Path;
    use std::sync::Arc;

    use arrow_array::types::Int32Type;
    use arrow_array::{
        Array, DictionaryArray, Float64Array, Int64Array, LargeStringArray, RecordBatch,
        StringArray, StringViewArray,
    };
    use arrow_schema::{DataType, Field, Schema};
    use lakediff_core::{LakeDiffError, MemoryBudget};
    use object_store::memory::InMemory;
    use object_store::path::Path as ObjectPath;
    use object_store::{ObjectStoreExt, PutPayload};
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    use super::*;

    fn read_str(arr: &dyn Array, row: usize) -> String {
        if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
            a.value(row).to_owned()
        } else if let Some(a) = arr.as_any().downcast_ref::<StringViewArray>() {
            a.value(row).to_owned()
        } else if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
            a.value(row).to_owned()
        } else if let Some(dict) = arr.as_any().downcast_ref::<DictionaryArray<Int32Type>>() {
            let key = usize::try_from(dict.keys().value(row)).unwrap();
            read_str(dict.values().as_ref(), key)
        } else {
            panic!("unexpected string array type: {:?}", arr.data_type());
        }
    }

    fn write_parquet_file(path: &Path, batch: &RecordBatch, page_stats: bool) {
        let file = File::create(path).unwrap();
        let stats_mode = if page_stats {
            EnabledStatistics::Page
        } else {
            EnabledStatistics::Chunk
        };
        let props = WriterProperties::builder()
            .set_statistics_enabled(stats_mode)
            .build();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    async fn collect_batches(
        mut rx: tokio::sync::mpsc::Receiver<Result<RecordBatch>>,
    ) -> Vec<RecordBatch> {
        let mut out = Vec::new();
        while let Some(item) = rx.recv().await {
            out.push(item.unwrap());
        }
        out
    }

    #[tokio::test]
    async fn local_single_file_and_multi_file_directory_scan() {
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("user.email", DataType::Utf8, false),
        ]));

        let b1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["a@x.com", "b@x.com"])),
            ],
        )
        .unwrap();
        let b2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![3])),
                Arc::new(StringArray::from(vec!["c@x.com"])),
            ],
        )
        .unwrap();

        let p1 = dir.path().join("part-000.parquet");
        let p2 = dir.path().join("part-001.parquet");
        write_parquet_file(&p1, &b1, false);
        write_parquet_file(&p2, &b2, false);

        // Single-file scan
        let single_src = open_source(p1.to_str().unwrap()).await.unwrap();
        let single_meta = single_src.snapshot_meta().await.unwrap();
        assert_eq!(single_meta.total_files, 1);
        assert_eq!(single_meta.total_rows, 2);
        let single_batches = collect_batches(
            single_src
                .open_scan(ScanOptions::with_budget(Arc::new(MemoryBudget::default())))
                .unwrap(),
        )
        .await;
        let single_rows: usize = single_batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(single_rows, 2);

        // Multi-file directory scan with literal '.' column projection
        let dir_src = open_source(dir.path().to_str().unwrap()).await.unwrap();
        let dir_meta = dir_src.snapshot_meta().await.unwrap();
        assert_eq!(dir_meta.total_files, 2);
        assert_eq!(dir_meta.total_rows, 3);

        let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.projected_columns = Some(vec!["user.email".to_owned()]);
        let projected_batches = collect_batches(dir_src.open_scan(opts).unwrap()).await;
        let projected_rows: usize = projected_batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(projected_rows, 3);
        for batch in &projected_batches {
            assert_eq!(batch.num_columns(), 1);
            assert_eq!(batch.schema().field(0).name(), "user.email");
        }
    }

    #[tokio::test]
    async fn encrypted_pare_file_returns_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("encrypted.parquet");
        std::fs::write(&path, b"PAREencryptedpayload").unwrap();

        let src = open_source(path.to_str().unwrap()).await.unwrap();
        let meta_err = src.snapshot_meta().await.unwrap_err();
        assert!(matches!(meta_err, LakeDiffError::EncryptedParquet { .. }));

        let mut rx = src
            .open_scan(ScanOptions::with_budget(Arc::new(MemoryBudget::default())))
            .unwrap();
        let scan_err = rx.recv().await.unwrap().unwrap_err();
        assert!(matches!(scan_err, LakeDiffError::EncryptedParquet { .. }));
    }

    #[tokio::test]
    async fn float_nan_column_gets_nan_contaminated_status() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("floats.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float64Array::from(vec![1.5, f64::NAN, 3.5])),
            ],
        )
        .unwrap();
        write_parquet_file(&path, &batch, true);

        let src = open_source(path.to_str().unwrap()).await.unwrap();
        let meta = src.snapshot_meta().await.unwrap();
        let score_stats = &meta.files[0].row_groups[0].columns[1];
        assert_eq!(score_stats.name, "score");
        assert_eq!(score_stats.status, StatsStatus::NanContaminated);
        assert!(!score_stats.min_is_exact);
        assert!(!score_stats.max_is_exact);
    }

    #[tokio::test]
    async fn remote_in_memory_store_scan_and_projection() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("remote.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("meta.tag", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(StringArray::from(vec!["x", "y"])),
            ],
        )
        .unwrap();
        write_parquet_file(&path, &batch, false);
        let bytes = std::fs::read(&path).unwrap();

        let store = Arc::new(InMemory::new());
        let loc = ObjectPath::from("prefix/remote.parquet");
        store.put(&loc, PutPayload::from(bytes)).await.unwrap();

        let src = RemoteParquetSource::with_store(
            "mem://prefix/remote.parquet".to_owned(),
            store,
            "prefix/remote.parquet".to_owned(),
        );
        let meta = src.snapshot_meta().await.unwrap();
        assert_eq!(meta.total_rows, 2);

        let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.projected_columns = Some(vec!["meta.tag".to_owned()]);
        let batches = collect_batches(src.open_scan(opts).unwrap()).await;
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_columns(), 1);
        assert_eq!(batches[0].schema().field(0).name(), "meta.tag");
    }

    fn write_multi_rg_parquet(path: &Path, ids: &[i64], vals: &[&str], max_rg_rows: usize) {
        let file = File::create(path).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        let props = WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_max_row_group_row_count(Some(max_rg_rows))
            .build();
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
        for chunk_start in (0..ids.len()).step_by(max_rg_rows) {
            let chunk_end = (chunk_start + max_rg_rows).min(ids.len());
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids[chunk_start..chunk_end].to_vec())),
                    Arc::new(StringArray::from(vals[chunk_start..chunk_end].to_vec())),
                ],
            )
            .unwrap();
            writer.write(&batch).unwrap();
        }
        writer.close().unwrap();
    }

    #[tokio::test]
    async fn local_and_remote_indexed_scan_skip_and_hydration() {
        let dir = tempfile::tempdir().unwrap();
        let p0 = dir.path().join("part-0.parquet");
        let p1 = dir.path().join("part-1.parquet");

        // 3 row groups of 10 rows each in part-0, 2 row groups of 10 rows in part-1.
        let ids0: Vec<i64> = (100..130).collect();
        let vals0_owned: Vec<String> = ids0.iter().map(|i| format!("v{i}")).collect();
        let vals0: Vec<&str> = vals0_owned.iter().map(String::as_str).collect();
        write_multi_rg_parquet(&p0, &ids0, &vals0, 10);

        let ids1: Vec<i64> = (200..220).collect();
        let vals1_owned: Vec<String> = ids1.iter().map(|i| format!("v{i}")).collect();
        let vals1: Vec<&str> = vals1_owned.iter().map(String::as_str).collect();
        write_multi_rg_parquet(&p1, &ids1, &vals1, 10);

        let local_src = open_source(dir.path().to_str().unwrap()).await.unwrap();
        assert!(local_src.ducklake_diff_metadata().is_none());

        // Skip file_idx 0 in indexed scan.
        let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.skip_file_indices.insert(0);
        let mut rx = local_src.open_indexed_scan(opts).unwrap();
        let mut scanned_ids = Vec::new();
        while let Some(item) = rx.recv().await {
            let ib = item.unwrap();
            assert_eq!(ib.file_idx, 1);
            let col = ib
                .batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for i in 0..ib.batch.num_rows() {
                let off = ib.row_offsets.row_offset(i);
                assert_eq!(col.value(i), 200 + i64::from(off));
                scanned_ids.push(col.value(i));
            }
        }
        assert_eq!(scanned_ids.len(), 20);

        // Sparse hydration across skipped row group (RG0 & RG2, skipping RG1), unsorted + dup + OOB offsets.
        let hydrated = local_src
            .hydrate_rows(
                &[
                    HydrationRequest {
                        file_idx: 0,
                        row_offsets: vec![25, 2, 2, 999, 24],
                    },
                    HydrationRequest {
                        file_idx: 1,
                        row_offsets: vec![15],
                    },
                ],
                &["val".to_owned(), "id".to_owned()],
            )
            .await
            .unwrap();
        let mut got: Vec<(u32, u32, i64, String)> = Vec::new();
        for hb in &hydrated {
            assert_eq!(hb.row_offsets.len(), hb.batch.num_rows());
            let ids = hb
                .batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let vals = hb.batch.column_by_name("val").unwrap();
            for i in 0..hb.batch.num_rows() {
                got.push((
                    hb.file_idx,
                    hb.row_offsets[i],
                    ids.value(i),
                    read_str(vals.as_ref(), i),
                ));
            }
        }
        assert_eq!(
            got,
            vec![
                (0, 2, 102, "v102".to_owned()),
                (0, 24, 124, "v124".to_owned()),
                (0, 25, 125, "v125".to_owned()),
                (1, 15, 215, "v215".to_owned()),
            ]
        );

        // Reject tagged INLINED_FILE_IDX_BIT on Parquet sources.
        let tagged_err = local_src
            .hydrate_rows(
                &[HydrationRequest {
                    file_idx: INLINED_FILE_IDX_BIT,
                    row_offsets: vec![0],
                }],
                &["id".to_owned()],
            )
            .await
            .unwrap_err();
        assert!(matches!(tagged_err, LakeDiffError::InvalidContract(_)));

        // Mirror same hydration test on RemoteParquetSource (InMemory).
        let store = Arc::new(InMemory::new());
        store
            .put(
                &ObjectPath::from("multi/part-0.parquet"),
                PutPayload::from(std::fs::read(&p0).unwrap()),
            )
            .await
            .unwrap();
        store
            .put(
                &ObjectPath::from("multi/part-1.parquet"),
                PutPayload::from(std::fs::read(&p1).unwrap()),
            )
            .await
            .unwrap();
        let remote_src =
            RemoteParquetSource::with_store("mem://multi".to_owned(), store, "multi".to_owned());

        let rem_hydrated = remote_src
            .hydrate_rows(
                &[HydrationRequest {
                    file_idx: 0,
                    row_offsets: vec![25, 2, 2, 999, 24],
                }],
                &["id".to_owned()],
            )
            .await
            .unwrap();
        let rem_offsets: Vec<u32> = rem_hydrated
            .iter()
            .flat_map(|b| b.row_offsets.iter().copied())
            .collect();
        assert_eq!(rem_offsets, vec![2, 24, 25]);

        let rem_tagged_err = remote_src
            .hydrate_rows(
                &[HydrationRequest {
                    file_idx: INLINED_FILE_IDX_BIT,
                    row_offsets: vec![0],
                }],
                &["id".to_owned()],
            )
            .await
            .unwrap_err();
        assert!(matches!(rem_tagged_err, LakeDiffError::InvalidContract(_)));
    }

    /// Writes 1000 rows of a two-element list column, then flips the footer's file and
    /// row-group `num_rows` (thrift i64 `1000`) to `-1000`. The list column keeps
    /// `num_values = 2000`, so only the row counts change.
    fn write_parquet_with_negative_num_rows(path: &Path) {
        use arrow_array::ListArray;
        use arrow_array::types::Int64Type;

        let rows: Vec<Option<Vec<Option<i64>>>> = (0..1000)
            .map(|i| Some(vec![Some(i), Some(i + 1)]))
            .collect();
        let list = ListArray::from_iter_primitive::<Int64Type, _, _>(rows);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "xs",
            list.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(list)]).unwrap();
        write_parquet_file(path, &batch, false);

        let mut bytes = std::fs::read(path).unwrap();
        let n = bytes.len();
        let footer_len =
            usize::try_from(u32::from_le_bytes(bytes[n - 8..n - 4].try_into().unwrap())).unwrap();
        let footer = n - 8 - footer_len..n - 8;
        // Compact-protocol field header (delta 1, i64) + zigzag varint: 1000 -> D0 0F, -1000 -> CF 0F.
        let mut patched = 0;
        let mut i = footer.start;
        while i + 3 <= footer.end {
            if bytes[i..i + 3] == [0x16, 0xD0, 0x0F] {
                bytes[i + 1] = 0xCF;
                patched += 1;
                i += 3;
            } else {
                i += 1;
            }
        }
        assert_eq!(
            patched, 2,
            "expected file + row-group num_rows in the footer"
        );
        std::fs::write(path, bytes).unwrap();
    }

    #[tokio::test]
    async fn local_parquet_negative_footer_num_rows_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("neg.parquet");
        write_parquet_with_negative_num_rows(&path);
        let uri = path.to_str().unwrap();

        let mut failures = Vec::new();
        match open_source(uri).await {
            Err(e) => assert!(
                e.to_string().contains("num_rows is -1000"),
                "open_source: {e}"
            ),
            Ok(src) => {
                match src.snapshot_meta().await {
                    Ok(m) => failures.push(format!("snapshot_meta: total_rows = {}", m.total_rows)),
                    Err(e) if e.to_string().contains("num_rows is -1000") => {}
                    Err(e) => failures.push(format!("snapshot_meta: unexpected error {e}")),
                }
                let scan =
                    src.open_scan(ScanOptions::with_budget(Arc::new(MemoryBudget::default())));
                match scan {
                    Err(e) if e.to_string().contains("num_rows is -1000") => {}
                    Err(e) => failures.push(format!("open_scan: unexpected error {e}")),
                    Ok(mut rx) => {
                        let mut rows = 0;
                        let mut err = None;
                        while let Some(item) = rx.recv().await {
                            match item {
                                Ok(b) => rows += b.num_rows(),
                                Err(e) => {
                                    err = Some(e.to_string());
                                    break;
                                }
                            }
                        }
                        match err {
                            Some(e) if e.contains("num_rows is -1000") => {}
                            Some(e) => failures.push(format!("open_scan: unexpected error {e}")),
                            None => failures.push(format!("open_scan: read {rows} rows")),
                        }
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[tokio::test]
    async fn remote_parquet_negative_footer_num_rows_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("neg.parquet");
        write_parquet_with_negative_num_rows(&path);
        let bytes = std::fs::read(&path).unwrap();
        let store = Arc::new(InMemory::new());
        store
            .put(&ObjectPath::from("p/neg.parquet"), PutPayload::from(bytes))
            .await
            .unwrap();
        let src = || {
            RemoteParquetSource::with_store(
                "mem://p/neg.parquet".to_owned(),
                Arc::clone(&store) as Arc<dyn object_store::ObjectStore>,
                "p/neg.parquet".to_owned(),
            )
        };

        // A plain scan on a fresh source (no snapshot_meta first) must reject the footer too.
        let mut failures = Vec::new();
        match src().open_scan(ScanOptions::with_budget(Arc::new(MemoryBudget::default()))) {
            Err(e) if e.to_string().contains("num_rows is -1000") => {}
            Err(e) => failures.push(format!("open_scan: unexpected error {e}")),
            Ok(mut rx) => {
                let mut rows = 0;
                let mut err = None;
                while let Some(item) = rx.recv().await {
                    match item {
                        Ok(b) => rows += b.num_rows(),
                        Err(e) => {
                            err = Some(e.to_string());
                            break;
                        }
                    }
                }
                match err {
                    Some(e) if e.contains("num_rows is -1000") => {}
                    Some(e) => failures.push(format!("open_scan: unexpected error {e}")),
                    None => failures.push(format!("open_scan: read {rows} rows")),
                }
            }
        }
        match src().snapshot_meta().await {
            Err(e) if e.to_string().contains("num_rows is -1000") => {}
            Err(e) => failures.push(format!("snapshot_meta: unexpected error {e}")),
            Ok(m) => failures.push(format!("snapshot_meta: total_rows = {}", m.total_rows)),
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
