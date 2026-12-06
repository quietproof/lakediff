use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use lakediff_core::{LakeDiffError, MemoryBudget};
use lakediff_engine::report::{ExitOutcome, SuiteTableStatus};
use lakediff_engine::{
    DiffOptions, SnapshotOptions, SuiteConfig, SuiteRunOptions, run_suite, tier2_diff,
    write_snapshot,
};
use lakediff_source::open_source;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

fn write_parquet(path: &Path, batch: &RecordBatch) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directory");
    }
    let file = File::create(path).expect("create parquet file");
    let mut writer =
        ArrowWriter::try_new(file, batch.schema(), None).expect("create parquet arrow writer");
    writer.write(batch).expect("write record batch");
    writer.close().expect("close parquet writer");
}

#[tokio::test]
async fn suite_multi_table_clean_modified_missing_and_contract() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let left_root = dir.path().join("left");
    let right_root = dir.path().join("right");
    let diff_dir = dir.path().join("diffs");

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("amount", DataType::Int64, true),
        Field::new("name", DataType::Utf8, false),
    ]));

    // 1. Clean table (identical on left and right, passes contract)
    let clean_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(Int64Array::from(vec![Some(10), Some(20), Some(30)])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
        ],
    )
    .expect("build clean batch");
    write_parquet(&left_root.join("clean.parquet"), &clean_batch);
    write_parquet(&right_root.join("clean.parquet"), &clean_batch);

    // 2. Modified table (1 removed, 1 modified, 1 added) + contract violation (negative & null amount)
    let mod_left = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(Int64Array::from(vec![Some(100), Some(200), Some(300)])),
            Arc::new(StringArray::from(vec!["x", "y", "z"])),
        ],
    )
    .expect("build mod_left batch");
    let mod_right = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 4])),
            Arc::new(Int64Array::from(vec![Some(100), None, Some(-5)])),
            Arc::new(StringArray::from(vec!["x", "y_changed", "w"])),
        ],
    )
    .expect("build mod_right batch");
    write_parquet(&left_root.join("orders.parquet"), &mod_left);
    write_parquet(&right_root.join("orders.parquet"), &mod_right);

    // 3. Missing table (present in left, missing in right)
    write_parquet(&left_root.join("missing.parquet"), &clean_batch);

    let contract_path = dir.path().join("orders_contract.toml");
    fs::write(
        &contract_path,
        r#"
[columns.amount]
not_null = true
min = 0
"#,
    )
    .expect("write contract.toml");

    let config_path = dir.path().join("suite.toml");
    let config_toml = format!(
        r#"
[defaults]
schema_mode = "strict"
on_dup = "error"

[[tables]]
name = "clean_tbl"
path = "clean.parquet"
key = ["id"]

[[tables]]
name = "orders_tbl"
path = "orders.parquet"
key = ["id"]
contract = '{}'

[[tables]]
name = "missing_tbl"
path = "missing.parquet"
key = ["id"]
"#,
        contract_path.display()
    );
    fs::write(&config_path, &config_toml).expect("write suite.toml");

    let config = SuiteConfig::from_file(&config_path).expect("parse suite config");
    let budget = Arc::new(MemoryBudget::default());
    let opts = SuiteRunOptions {
        config_path: config_path.clone(),
        memory_limit_override: None,
        strict_override: false,
        fail_fast: false,
        write_diff_dir: Some(diff_dir.clone()),
        budget: Arc::clone(&budget),
        resolved_limit_bytes: budget.total_bytes(),
        resolved_limit_source: "default".to_owned(),
        write_dirty_keys_dir: None,
        dirty_keys_format: lakediff_engine::dirty_keys::DirtyKeysFormat::Parquet,
        jobs: 1,
        per_table_memory_limit: None,
        as_of: None,
    };

    let rep = run_suite(
        left_root.to_str().expect("left_root utf8"),
        right_root.to_str().expect("right_root utf8"),
        &config,
        &opts,
    )
    .await
    .expect("run_suite succeeds");

    assert_eq!(rep.outcome, ExitOutcome::Finding);
    assert_eq!(rep.tables_total, 3);
    assert_eq!(rep.tables_clean, 1);
    assert_eq!(rep.tables_with_findings, 2);
    assert_eq!(rep.tables_errored, 0);
    assert_eq!(rep.total_added, 1);
    assert_eq!(rep.total_removed, 1);
    assert_eq!(rep.total_modified, 1);
    assert_eq!(rep.total_within_tolerance, 0);

    let clean_tbl = &rep.tables[0];
    assert_eq!(clean_tbl.name, "clean_tbl");
    assert_eq!(clean_tbl.status, SuiteTableStatus::Clean);
    assert_eq!(clean_tbl.outcome, ExitOutcome::Clean);
    assert_eq!(
        (clean_tbl.added, clean_tbl.removed, clean_tbl.modified),
        (0, 0, 0)
    );

    let orders_tbl = &rep.tables[1];
    assert_eq!(orders_tbl.name, "orders_tbl");
    assert_eq!(orders_tbl.status, SuiteTableStatus::Finding);
    assert_eq!(orders_tbl.outcome, ExitOutcome::Finding);
    assert_eq!(
        (orders_tbl.added, orders_tbl.removed, orders_tbl.modified),
        (1, 1, 1)
    );
    assert_eq!(orders_tbl.contract_passed, Some(false));
    let check_rep = orders_tbl
        .check_report
        .as_ref()
        .expect("orders check report present");
    assert_eq!(check_rep.outcome, ExitOutcome::Finding);
    assert!(
        check_rep
            .rules
            .iter()
            .any(|r| !r.passed && r.failed_count > 0)
    );
    assert!(diff_dir.join("orders_tbl.parquet").exists());

    let missing_tbl = &rep.tables[2];
    assert_eq!(missing_tbl.name, "missing_tbl");
    assert_eq!(missing_tbl.status, SuiteTableStatus::MissingRight);
    assert_eq!(missing_tbl.outcome, ExitOutcome::Finding);
    assert!(
        rep.findings
            .iter()
            .any(|f| f.rule_id == "suite.missing_right")
    );
}

#[tokio::test]
async fn write_diff_parquet_typed_columns_and_spill() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let left_path = dir.path().join("left.parquet");
    let right_path = dir.path().join("right.parquet");
    let export_path = dir.path().join("diff_out.parquet");

    // > MAX_IN_MEM_ATTR_PAIRS (65,536) modified rows plus added and removed rows,
    // exercising SequentialFrameLog spill and chunked Parquet export streaming.
    let mod_count = 66_000i64;
    let rem_ids = [900_001i64, 900_002i64];
    let add_ids = [950_001i64, 950_002i64];

    let mut l_ids = Vec::with_capacity(mod_count as usize + rem_ids.len());
    let mut l_scores = Vec::with_capacity(mod_count as usize + rem_ids.len());
    let mut l_active = Vec::with_capacity(mod_count as usize + rem_ids.len());
    let mut l_labels = Vec::with_capacity(mod_count as usize + rem_ids.len());

    let mut r_ids = Vec::with_capacity(mod_count as usize + add_ids.len());
    let mut r_scores = Vec::with_capacity(mod_count as usize + add_ids.len());
    let mut r_active = Vec::with_capacity(mod_count as usize + add_ids.len());
    let mut r_labels = Vec::with_capacity(mod_count as usize + add_ids.len());

    for i in 0..mod_count {
        l_ids.push(i);
        l_scores.push(Some(i as f64 * 0.5));
        l_active.push(Some(i % 2 == 0));
        l_labels.push(Some(format!("lbl_{i}")));

        r_ids.push(i);
        // On row 0 modify both score and active; on other rows modify only score.
        r_scores.push(Some(i as f64 * 0.5 + 1.5));
        r_active.push(Some(if i == 0 { false } else { i % 2 == 0 }));
        r_labels.push(Some(format!("lbl_{i}")));
    }

    for (idx, &id) in rem_ids.iter().enumerate() {
        l_ids.push(id);
        l_scores.push(Some(10.25 + idx as f64));
        l_active.push(Some(true));
        l_labels.push(Some(format!("removed_{id}")));
    }

    for (idx, &id) in add_ids.iter().enumerate() {
        r_ids.push(id);
        r_scores.push(Some(99.75 + idx as f64));
        r_active.push(Some(false));
        r_labels.push(Some(format!("added_{id}")));
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Float64, true),
        Field::new("active", DataType::Boolean, true),
        Field::new("label", DataType::Utf8, true),
    ]));

    write_parquet(
        &left_path,
        &RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(l_ids)),
                Arc::new(Float64Array::from(l_scores)),
                Arc::new(BooleanArray::from(l_active)),
                Arc::new(StringArray::from(l_labels)),
            ],
        )
        .expect("build left batch"),
    );
    write_parquet(
        &right_path,
        &RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(r_ids)),
                Arc::new(Float64Array::from(r_scores)),
                Arc::new(BooleanArray::from(r_active)),
                Arc::new(StringArray::from(r_labels)),
            ],
        )
        .expect("build right batch"),
    );

    let l_src = open_source(left_path.to_str().expect("left utf8"))
        .await
        .expect("open left");
    let r_src = open_source(right_path.to_str().expect("right utf8"))
        .await
        .expect("open right");

    let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::new(1024 * 1024)));
    opts.key_columns = vec!["id".to_owned()];
    opts.force_spill = true;
    opts.write_diff = Some(export_path.clone());

    let rep = tier2_diff(Some(l_src.as_ref()), r_src.as_ref(), &opts)
        .await
        .expect("tier2_diff with write_diff succeeds");

    assert!(rep.spill_triggered);
    assert_eq!(rep.added, 2);
    assert_eq!(rep.removed, 2);
    assert_eq!(rep.modified, mod_count as u64);
    assert_eq!(rep.exported_diff_rows, mod_count as u64 + 4);
    assert_eq!(
        rep.exported_diff_path.as_deref(),
        Some(export_path.to_string_lossy().as_ref())
    );
    assert_eq!(rep.outcome, ExitOutcome::Finding);

    let file = File::open(&export_path).expect("open exported parquet");
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).expect("read exported parquet metadata");
    let exported_schema = builder.schema().clone();

    assert_eq!(
        exported_schema
            .field_with_name("_diff_kind")
            .expect("_diff_kind field")
            .data_type(),
        &DataType::Utf8
    );
    assert_eq!(
        exported_schema
            .field_with_name("_changed_columns")
            .expect("_changed_columns field")
            .data_type(),
        &DataType::Utf8
    );
    assert_eq!(
        exported_schema
            .field_with_name("id")
            .expect("id key field")
            .data_type(),
        &DataType::Int64
    );
    assert_eq!(
        exported_schema
            .field_with_name("left__score")
            .expect("left__score field")
            .data_type(),
        &DataType::Float64
    );
    assert_eq!(
        exported_schema
            .field_with_name("right__score")
            .expect("right__score field")
            .data_type(),
        &DataType::Float64
    );
    assert_eq!(
        exported_schema
            .field_with_name("left__active")
            .expect("left__active field")
            .data_type(),
        &DataType::Boolean
    );
    assert_eq!(
        exported_schema
            .field_with_name("right__active")
            .expect("right__active field")
            .data_type(),
        &DataType::Boolean
    );
    assert_eq!(
        exported_schema
            .field_with_name("left__label")
            .expect("left__label field")
            .data_type(),
        &DataType::Utf8
    );
    assert_eq!(
        exported_schema
            .field_with_name("right__label")
            .expect("right__label field")
            .data_type(),
        &DataType::Utf8
    );

    #[derive(Debug, PartialEq)]
    struct ExportedRowSummary {
        kind: String,
        changed_columns: String,
        left_score: Option<f64>,
        right_score: Option<f64>,
        left_active: Option<bool>,
        right_active: Option<bool>,
    }

    let reader = builder.build().expect("build exported parquet reader");
    let mut kind_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut seen_special: HashMap<i64, ExportedRowSummary> = HashMap::new();

    for batch_res in reader {
        let batch = batch_res.expect("read exported batch");
        let kinds = batch
            .column_by_name("_diff_kind")
            .expect("_diff_kind col")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("_diff_kind StringArray");
        let changed = batch
            .column_by_name("_changed_columns")
            .expect("_changed_columns col")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("_changed_columns StringArray");
        let ids = batch
            .column_by_name("id")
            .expect("id col")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("id Int64Array");
        let l_sc = batch
            .column_by_name("left__score")
            .expect("left__score col")
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("left__score Float64Array");
        let r_sc = batch
            .column_by_name("right__score")
            .expect("right__score col")
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("right__score Float64Array");
        let l_act = batch
            .column_by_name("left__active")
            .expect("left__active col")
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("left__active BooleanArray");
        let r_act = batch
            .column_by_name("right__active")
            .expect("right__active col")
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("right__active BooleanArray");

        for i in 0..batch.num_rows() {
            let kind = kinds.value(i).to_owned();
            *kind_counts.entry(kind.clone()).or_insert(0) += 1;
            let id = ids.value(i);
            if matches!(id, 0 | 1 | 900_001 | 950_001) {
                seen_special.insert(
                    id,
                    ExportedRowSummary {
                        kind,
                        changed_columns: changed.value(i).to_owned(),
                        left_score: (!l_sc.is_null(i)).then(|| l_sc.value(i)),
                        right_score: (!r_sc.is_null(i)).then(|| r_sc.value(i)),
                        left_active: (!l_act.is_null(i)).then(|| l_act.value(i)),
                        right_active: (!r_act.is_null(i)).then(|| r_act.value(i)),
                    },
                );
            }
        }
    }

    assert_eq!(kind_counts.get("added").copied(), Some(2));
    assert_eq!(kind_counts.get("removed").copied(), Some(2));
    assert_eq!(kind_counts.get("modified").copied(), Some(mod_count as u64));

    assert_eq!(
        seen_special.get(&0),
        Some(&ExportedRowSummary {
            kind: "modified".to_owned(),
            changed_columns: "active,score".to_owned(),
            left_score: Some(0.0),
            right_score: Some(1.5),
            left_active: Some(true),
            right_active: Some(false),
        })
    );
    assert_eq!(
        seen_special.get(&1),
        Some(&ExportedRowSummary {
            kind: "modified".to_owned(),
            changed_columns: "score".to_owned(),
            left_score: Some(0.5),
            right_score: Some(2.0),
            left_active: Some(false),
            right_active: Some(false),
        })
    );
    assert_eq!(
        seen_special.get(&900_001),
        Some(&ExportedRowSummary {
            kind: "removed".to_owned(),
            changed_columns: String::new(),
            left_score: Some(10.25),
            right_score: None,
            left_active: Some(true),
            right_active: None,
        })
    );
    assert_eq!(
        seen_special.get(&950_001),
        Some(&ExportedRowSummary {
            kind: "added".to_owned(),
            changed_columns: String::new(),
            left_score: None,
            right_score: Some(99.75),
            left_active: None,
            right_active: Some(false),
        })
    );
}

#[tokio::test]
async fn float_tolerance_exact_boundary_and_special_values() {
    let dir = tempfile::tempdir().expect("create tempdir");

    // 1. Values straddling 0.5 bucket edge (0.4999999 vs 0.5000001 with abs_tol = 1e-5) -> Clean
    let edge_l = dir.path().join("edge_l.parquet");
    let edge_r = dir.path().join("edge_r.parquet");
    let edge_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Float64, true),
        Field::new("tag", DataType::Utf8, true),
    ]));
    write_parquet(
        &edge_l,
        &RecordBatch::try_new(
            Arc::clone(&edge_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(Float64Array::from(vec![
                    Some(0.4999999),
                    Some(f64::NAN),
                    Some(f64::INFINITY),
                    Some(-0.0),
                    None,
                ])),
                Arc::new(StringArray::from(vec![
                    Some("same"),
                    Some("nan"),
                    Some("inf"),
                    Some("zero"),
                    Some("null"),
                ])),
            ],
        )
        .expect("build edge_l"),
    );
    write_parquet(
        &edge_r,
        &RecordBatch::try_new(
            Arc::clone(&edge_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(Float64Array::from(vec![
                    Some(0.5000001),
                    Some(f64::NAN),
                    Some(f64::INFINITY),
                    Some(0.0),
                    None,
                ])),
                Arc::new(StringArray::from(vec![
                    Some("same"),
                    Some("nan"),
                    Some("inf"),
                    Some("zero"),
                    Some("null"),
                ])),
            ],
        )
        .expect("build edge_r"),
    );

    let edge_l_src = open_source(edge_l.to_str().expect("edge_l utf8"))
        .await
        .expect("open edge_l");
    let edge_r_src = open_source(edge_r.to_str().expect("edge_r utf8"))
        .await
        .expect("open edge_r");
    let edge_opts = DiffOptions {
        key_columns: vec!["id".to_owned()],
        float_abs_tol: Some(1e-5),
        ..Default::default()
    };
    let edge_rep = tier2_diff(Some(edge_l_src.as_ref()), edge_r_src.as_ref(), &edge_opts)
        .await
        .expect("edge diff succeeds");
    assert_eq!(edge_rep.within_tolerance_rows, 1);
    assert_eq!(edge_rep.modified, 0);
    assert_eq!(edge_rep.outcome, ExitOutcome::Clean);

    // 2. Exceeding tolerance, NaN/Inf/null mismatches, and non-float diff caught even when float is within tolerance
    let mixed_l = dir.path().join("mixed_l.parquet");
    let mixed_r = dir.path().join("mixed_r.parquet");
    write_parquet(
        &mixed_l,
        &RecordBatch::try_new(
            Arc::clone(&edge_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])),
                Arc::new(Float64Array::from(vec![
                    Some(0.4999999),         // within tol + same tag -> Clean (within_tolerance_rows)
                    Some(0.4999999),         // within tol + different tag -> Modified
                    Some(0.5),               // exceeds 1e-5 tol (0.5001) -> Modified
                    Some(f64::NAN),          // NaN vs 0.5 -> Modified
                    Some(f64::NEG_INFINITY), // -Inf vs +Inf -> Modified
                    None,                    // null vs 0.0 -> Modified
                ])),
                Arc::new(StringArray::from(vec![
                    Some("ok"),
                    Some("before"),
                    Some("exceed"),
                    Some("nan_mismatch"),
                    Some("inf_sign"),
                    Some("null_vs_val"),
                ])),
            ],
        )
        .expect("build mixed_l"),
    );
    write_parquet(
        &mixed_r,
        &RecordBatch::try_new(
            edge_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])),
                Arc::new(Float64Array::from(vec![
                    Some(0.5000001),
                    Some(0.5000001),
                    Some(0.5001),
                    Some(0.5),
                    Some(f64::INFINITY),
                    Some(0.0),
                ])),
                Arc::new(StringArray::from(vec![
                    Some("ok"),
                    Some("after"),
                    Some("exceed"),
                    Some("nan_mismatch"),
                    Some("inf_sign"),
                    Some("null_vs_val"),
                ])),
            ],
        )
        .expect("build mixed_r"),
    );

    let mixed_l_src = open_source(mixed_l.to_str().expect("mixed_l utf8"))
        .await
        .expect("open mixed_l");
    let mixed_r_src = open_source(mixed_r.to_str().expect("mixed_r utf8"))
        .await
        .expect("open mixed_r");
    let mixed_rep = tier2_diff(Some(mixed_l_src.as_ref()), mixed_r_src.as_ref(), &edge_opts)
        .await
        .expect("mixed diff succeeds");

    assert_eq!(mixed_rep.within_tolerance_rows, 1);
    assert_eq!(mixed_rep.modified, 5);
    assert_eq!(mixed_rep.outcome, ExitOutcome::Finding);
    assert_eq!(mixed_rep.column_attribution.get("tag").copied(), Some(1));
    assert_eq!(mixed_rep.column_attribution.get("score").copied(), Some(4));

    // 3. --against + --float-tol rejected with InvalidContract
    let snap_path = dir.path().join("baseline.snap");
    let mut snap_opts = SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::default()));
    snap_opts.key_columns = vec!["id".to_owned()];
    write_snapshot(edge_l_src.as_ref(), &snap_opts)
        .await
        .expect("write snapshot");

    let against_opts = DiffOptions {
        key_columns: vec!["id".to_owned()],
        against_snap: Some(snap_path),
        float_abs_tol: Some(1e-5),
        ..Default::default()
    };
    let err = tier2_diff(None, edge_r_src.as_ref(), &against_opts)
        .await
        .expect_err("--against with float tolerance must be rejected");
    assert!(matches!(err, LakeDiffError::InvalidContract(_)));
}
