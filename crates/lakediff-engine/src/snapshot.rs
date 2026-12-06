use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use arrow_schema::Schema;
use lakediff_core::canonical::is_variant_field;
use lakediff_core::hasher::CompiledHashPlan;
use lakediff_core::schema::{key_fingerprint, schema_fingerprint};
use lakediff_core::snap::{SnapRecord, SnapWriter};
use lakediff_core::{LakeDiffError, MemoryBudget, Result, StateBudgetGuard};
use lakediff_source::{LakeSource, ScanOptions, ScanPathOverride, should_use_one_col_path};

use crate::report::{ExitOutcome, SnapshotReport};

pub(crate) const DUCKLAKE_ROW_ID_COL: &str = "_ducklake_row_id";

/// Options controlling `.snap` baseline generation.
#[derive(Debug, Clone)]
pub struct SnapshotOptions {
    pub output_path: PathBuf,
    pub key_columns: Vec<String>,
    pub ignore_columns: Vec<String>,
    pub budget: Arc<MemoryBudget>,
}

impl SnapshotOptions {
    #[must_use]
    pub fn new(output_path: impl Into<PathBuf>, budget: Arc<MemoryBudget>) -> Self {
        Self {
            output_path: output_path.into(),
            key_columns: Vec::new(),
            ignore_columns: Vec::new(),
            budget,
        }
    }
}

/// Stream `source` and write a pre-bucketed `24 B/row` `LKDFSNAP` v1 `.snap` baseline file.
pub async fn write_snapshot(
    source: &dyn LakeSource,
    opts: &SnapshotOptions,
) -> Result<SnapshotReport> {
    lakediff_core::output::ensure_output_outside_inputs(
        &opts.output_path,
        &source.local_input_paths(),
    )?;
    let meta = source.snapshot_meta().await?;
    let is_ducklake_row_id = source
        .ducklake_diff_metadata()
        .is_some_and(|m| m.supports_row_id_key);

    let effective_keys = if opts.key_columns.is_empty() {
        if is_ducklake_row_id {
            vec![DUCKLAKE_ROW_ID_COL.to_owned()]
        } else {
            return Err(LakeDiffError::InvalidContract(
                "snapshot requires --key <columns> for non-DuckLake sources".to_owned(),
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

    let raw_schema = meta
        .arrow_schema
        .as_deref()
        .cloned()
        .unwrap_or_else(Schema::empty);

    for k in &effective_keys {
        if k == DUCKLAKE_ROW_ID_COL && is_ducklake_row_id {
            continue;
        }
        if raw_schema.index_of(k).is_err() {
            return Err(LakeDiffError::InvalidContract(format!(
                "key column `{k}` not found in source schema"
            )));
        }
    }

    let value_cols: Vec<String> = raw_schema
        .fields()
        .iter()
        .map(|f| f.name())
        .filter(|name| !ignored.contains(name.as_str()) && !key_set.contains(name.as_str()))
        .cloned()
        .collect();

    let mut projected = Vec::with_capacity(effective_keys.len() + value_cols.len());
    projected.extend(effective_keys.iter().cloned());
    projected.extend(value_cols.iter().cloned());

    let schema_fp = schema_fingerprint(&raw_schema, &opts.ignore_columns, &BTreeMap::new());
    let key_fp = key_fingerprint(&effective_keys);

    let mut scan_opts = ScanOptions::with_budget(Arc::clone(&opts.budget));
    scan_opts.projected_columns = Some(projected);

    let fp = source
        .scan_footprint(scan_opts.projected_columns.as_deref())
        .await?;
    let use_path_b = should_use_one_col_path(fp, &scan_opts);

    // Reserve Path B window headroom before creating SnapWriter so its internal
    // spill buffer allocation leaves `path_b_reserve_bytes()` free in StatePool,
    // then release it right before opening the scan.
    let mut path_b_guard = StateBudgetGuard::new(Arc::clone(&opts.budget));
    if use_path_b {
        scan_opts.force_path = ScanPathOverride::ForceOneCol;
        scan_opts.max_concurrent_readers = Some(1);
        scan_opts.reader_concurrency_divisor = 1;
        let _ = path_b_guard.try_reserve(opts.budget.path_b_reserve_bytes());
    } else {
        scan_opts.force_path = ScanPathOverride::ForceNormal;
    }

    let has_variant = raw_schema
        .fields()
        .iter()
        .any(|f| !ignored.contains(f.name().as_str()) && is_variant_field(f));

    let hash_plan = Arc::new(CompiledHashPlan::for_snapshot(&effective_keys, &value_cols));
    let writer = SnapWriter::new(
        &opts.output_path,
        schema_fp,
        key_fp,
        Some(Arc::clone(&opts.budget)),
    )?
    .with_variant(has_variant);
    path_b_guard.release_all();

    let mut rx = source.open_hashed_scan(scan_opts, hash_plan)?;
    let mut batcher = writer.local_batcher();
    let mut canonicalized_float_count: u64 = 0;

    while let Some(chunk_res) = rx.recv().await {
        let chunk = chunk_res?;
        canonicalized_float_count =
            canonicalized_float_count.saturating_add(chunk.canonicalized_float_count);
        for rec in chunk.records {
            batcher.push(SnapRecord {
                pk_hash: rec.pk_hash,
                val_hash: rec.val_hash,
            })?;
        }
    }

    batcher.flush()?;
    drop(batcher);
    let header = writer.finish()?;

    Ok(SnapshotReport {
        output_path: opts.output_path.display().to_string(),
        source_uri: meta.uri,
        key_columns: effective_keys,
        row_count: header.row_count,
        file_count: meta.total_files,
        schema_fingerprint: format!("0x{:032x}", header.schema_fingerprint),
        key_fingerprint: format!("0x{:032x}", header.key_fingerprint),
        canonicalized_float_count,
        memory_limit_resolved_bytes: opts.budget.total_bytes(),
        memory_limit_source: String::new(),
        findings: Vec::new(),
        outcome: ExitOutcome::Clean,
    })
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::fs::File;
    use std::path::Path;

    use arrow_array::{Float64Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use lakediff_core::snap::SnapReader;
    use lakediff_source::open_source;
    use parquet::arrow::ArrowWriter;

    use super::*;

    fn write_parquet(path: &Path, batch: &RecordBatch) {
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    #[tokio::test]
    async fn write_snapshot_roundtrip_and_missing_key_error() {
        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("data.parquet");
        let snap_path = dir.path().join("base.snap");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, false),
            Field::new("label", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float64Array::from(vec![-0.0, f64::NAN, 3.5])),
                Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])),
            ],
        )
        .unwrap();
        write_parquet(&data_path, &batch);

        let src = open_source(data_path.to_str().unwrap()).await.unwrap();

        let err = write_snapshot(
            src.as_ref(),
            &SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::default())),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, LakeDiffError::InvalidContract(_)));

        let mut opts = SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::new(1024 * 1024)));
        opts.key_columns = vec!["id".to_owned()];
        let report = write_snapshot(src.as_ref(), &opts).await.unwrap();

        assert_eq!(report.row_count, 3);
        assert_eq!(report.canonicalized_float_count, 2); // -0.0 and NaN
        assert_eq!(report.outcome, ExitOutcome::Clean);

        let reader = SnapReader::open(&snap_path).unwrap();
        assert_eq!(reader.header().row_count, 3);
    }

    #[tokio::test]
    async fn write_snapshot_path_b_wide_row_and_float_delta_parity() {
        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("wide.parquet");
        let snap_path_b = dir.path().join("wide_b.snap");

        // Distinct 5000-byte payloads keep est_row_bytes >= 4096 despite dictionary/compression,
        // triggering Path B under ScanPathOverride::Auto.
        let p0 = format!("0_{}", "a".repeat(5000));
        let p1 = format!("1_{}", "b".repeat(5000));
        let p2 = format!("2_{}", "c".repeat(5000));
        let p3 = format!("3_{}", "d".repeat(5000));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, false),
            Field::new("payload", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
                Arc::new(Float64Array::from(vec![-0.0, f64::NAN, 1.5, -0.0])),
                Arc::new(StringArray::from(vec![
                    p0.as_str(),
                    p1.as_str(),
                    p2.as_str(),
                    p3.as_str(),
                ])),
            ],
        )
        .unwrap();
        let file = File::create(&data_path).unwrap();
        let props = parquet::file::properties::WriterProperties::builder()
            .set_max_row_group_row_count(Some(2))
            .build();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let src = open_source(data_path.to_str().unwrap()).await.unwrap();
        let fp = src.scan_footprint(None).await.unwrap();
        let budget = Arc::new(MemoryBudget::new(1024 * 1024));
        assert!(should_use_one_col_path(
            fp,
            &ScanOptions::with_budget(Arc::clone(&budget))
        ));

        let mut opts = SnapshotOptions::new(&snap_path_b, Arc::clone(&budget));
        opts.key_columns = vec!["id".to_owned()];
        let report = write_snapshot(src.as_ref(), &opts).await.unwrap();

        assert_eq!(report.row_count, 4);
        assert_eq!(report.canonicalized_float_count, 3);
        assert_eq!(report.outcome, ExitOutcome::Clean);
        assert_eq!(budget.state_used(), 0);

        let reader = SnapReader::open(&snap_path_b).unwrap();
        assert_eq!(reader.header().row_count, 4);
        assert_eq!(reader.header().version, lakediff_core::snap::SNAP_VERSION);
    }

    #[tokio::test]
    async fn write_snapshot_uses_variant_version_only_when_non_ignored_variant_present() {
        use std::collections::HashMap;

        use arrow_array::StructArray;
        use arrow_schema::Fields;
        use lakediff_core::snap::{SNAP_VERSION, SNAP_VERSION_VARIANT};

        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("variant.parquet");
        let snap_variant = dir.path().join("with_variant.snap");
        let snap_ignored = dir.path().join("ignored_variant.snap");

        let mut variant_meta = HashMap::new();
        variant_meta.insert(
            "ARROW:extension:name".to_owned(),
            "arrow.parquet.variant".to_owned(),
        );
        let payload_field = Field::new(
            "payload",
            DataType::Struct(Fields::from(vec![
                Field::new("metadata", DataType::Binary, false),
                Field::new("value", DataType::Binary, false),
            ])),
            false,
        )
        .with_metadata(variant_meta);

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            payload_field,
        ]));
        let meta_col = Arc::new(arrow_array::BinaryArray::from_vec(vec![
            b"\x01\x00\x00".as_slice(),
            b"\x01\x00\x00".as_slice(),
        ]));
        let val_col = Arc::new(arrow_array::BinaryArray::from_vec(vec![b"\x00", b"\x00"]));
        let payload_arr = StructArray::from(vec![
            (
                Arc::new(Field::new("metadata", DataType::Binary, false)),
                meta_col as arrow_array::ArrayRef,
            ),
            (
                Arc::new(Field::new("value", DataType::Binary, false)),
                val_col as arrow_array::ArrayRef,
            ),
        ]);
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(payload_arr),
            ],
        )
        .unwrap();
        write_parquet(&data_path, &batch);

        let src = open_source(data_path.to_str().unwrap()).await.unwrap();

        let mut opts =
            SnapshotOptions::new(&snap_variant, Arc::new(MemoryBudget::new(1024 * 1024)));
        opts.key_columns = vec!["id".to_owned()];
        write_snapshot(src.as_ref(), &opts).await.unwrap();
        let err = SnapReader::open(&snap_variant).unwrap_err();
        assert!(matches!(
            err,
            LakeDiffError::UnsupportedSnapVersion {
                found: SNAP_VERSION_VARIANT,
                expected: SNAP_VERSION,
                ..
            }
        ));

        let mut opts_ign =
            SnapshotOptions::new(&snap_ignored, Arc::new(MemoryBudget::new(1024 * 1024)));
        opts_ign.key_columns = vec!["id".to_owned()];
        opts_ign.ignore_columns = vec!["payload".to_owned()];
        write_snapshot(src.as_ref(), &opts_ign).await.unwrap();
        let reader_ign = SnapReader::open(&snap_ignored).unwrap();
        assert_eq!(reader_ign.header().version, SNAP_VERSION);
    }
}
