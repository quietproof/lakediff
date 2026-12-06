#![allow(clippy::unwrap_used)]

use std::fs::File;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, Float64Array, Int64Array, RecordBatch,
    StringArray, StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use lakediff_core::hasher::{ColumnHashSpec, ColumnInput, ColumnarHasher, CompiledHashPlan};
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_engine::report::{AttributionMode, ExitOutcome, OnDupPolicy};
use lakediff_engine::{BaselineInput, CheckOptions, DiffOptions, check, inspect, tier2_diff};
use lakediff_source::open_source;
use lakediff_source::traits::{
    ChunkHashOutcome, FileContentIdentity, HashedBatchChunk, HydratedBatch, HydrationRequest,
    IndexedBatch, LakeSource, RowGroupKeyBounds, ScanOptions, TableScanFootprint,
    TableSnapshotMeta, build_arrow_reader_schema_hint, safe_column_chunk_byte_range,
    verify_non_overlapping_ranges,
};
use parquet::arrow::ArrowWriter;
use parquet::basic::Repetition;
use parquet::file::metadata::ColumnChunkMetaData;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::schema::types::{ColumnDescriptor, ColumnPath, Type as ParquetType};
use tokio::sync::mpsc;

fn write_parquet(path: &Path, batch: &RecordBatch) {
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
}

#[tokio::test]
async fn sequential_frame_log_spills_exact_attribution_above_65536_modified_rows() {
    let dir = tempfile::tempdir().unwrap();
    let left_path = dir.path().join("left_70k.parquet");
    let right_path = dir.path().join("right_70k.parquet");

    let n = 70_000usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let l_a: Vec<i64> = (0..n as i64).collect();
    let l_b: Vec<i64> = (0..n as i64).map(|x| x * 2).collect();

    // Modify `a` on rows 0..40_000 and `b` on rows 30_000..70_000 => 70_000 total modified rows (> 65_536!)
    let mut r_a = l_a.clone();
    let mut r_b = l_b.clone();
    for v in &mut r_a[..40_000] {
        *v += 1;
    }
    for v in &mut r_b[30_000..] {
        *v += 1;
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
    ]));
    write_parquet(
        &left_path,
        &RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids.clone())),
                Arc::new(Int64Array::from(l_a)),
                Arc::new(Int64Array::from(l_b)),
            ],
        )
        .unwrap(),
    );
    write_parquet(
        &right_path,
        &RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(r_a)),
                Arc::new(Int64Array::from(r_b)),
            ],
        )
        .unwrap(),
    );

    let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
    let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

    for mb in [4usize, 1] {
        let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::new(mb * 1024 * 1024)));
        opts.key_columns = vec!["id".to_owned()];
        opts.attribution_exact = true;
        opts.force_spill = mb == 1;

        let rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!(rep.attribution_mode, AttributionMode::Exact);
        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 70_000));
        assert_eq!(rep.column_attribution.get("a"), Some(&40_000));
        assert_eq!(rep.column_attribution.get("b"), Some(&40_000));
        assert!(rep.spill_triggered);
    }
}

#[tokio::test]
async fn check_all_contract_rules_baseline_parquet_and_inspect_coverage() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("base.parquet");
    let curr_path = dir.path().join("curr.parquet");
    let contract_pass = dir.path().join("pass.toml");
    let contract_fail = dir.path().join("fail.toml");
    let profile_path = dir.path().join("base.profile.json");

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("k2", DataType::Utf8, false),
        Field::new("val", DataType::Float64, true),
        Field::new("cat", DataType::Utf8, false),
    ]));

    let n = 400usize;
    let base_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..n as i64)) as ArrayRef,
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| format!("k_{i}")),
            )) as ArrayRef,
            Arc::new(Float64Array::from_iter(
                (0..n).map(|i| Some(i as f64 / 4.0)),
            )) as ArrayRef,
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| if i % 2 == 0 { "ok" } else { "warn" }),
            )) as ArrayRef,
        ],
    )
    .unwrap();
    write_parquet(&base_path, &base_batch);

    // Current dataset has shifted values, 1 null, 1 duplicate composite key, 1 invalid regex/enum
    let mut vals: Vec<Option<f64>> = (0..n).map(|i| Some(i as f64 / 4.0 + 30.0)).collect();
    vals[0] = None;
    vals[1] = Some(-5.0);
    let mut k2s: Vec<String> = (0..n).map(|i| format!("k_{i}")).collect();
    k2s[1] = "k_0".to_owned();
    let mut ids: Vec<i64> = (0..n as i64).collect();
    ids[1] = 0;
    let mut cats: Vec<String> = (0..n)
        .map(|i| if i % 2 == 0 { "ok" } else { "warn" }.to_owned())
        .collect();
    cats[2] = "bad_val".to_owned();

    let curr_batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids)) as ArrayRef,
            Arc::new(StringArray::from(k2s)) as ArrayRef,
            Arc::new(Float64Array::from(vals)) as ArrayRef,
            Arc::new(StringArray::from(cats)) as ArrayRef,
        ],
    )
    .unwrap();
    write_parquet(&curr_path, &curr_batch);

    // Inspect check
    let base_src = open_source(base_path.to_str().unwrap()).await.unwrap();
    let insp = inspect(base_src.as_ref()).await.unwrap();
    assert_eq!(insp.total_files, 1);
    assert_eq!(insp.total_rows, n as u64);
    assert_eq!(insp.columns.len(), 4);
    assert_eq!(insp.outcome, ExitOutcome::Clean);

    // Passing contract + save profile on base
    std::fs::write(
        &contract_pass,
        r#"
[table]
row_count_min = 100
row_count_max = 1000
max_null_rate = 0.0
composite_unique = [["id", "k2"]]

[columns.val]
not_null = true
min = 0.0
max = 200.0

[columns.cat]
allowed_values = ["ok", "warn"]
regex = "^(ok|warn)$"
"#,
    )
    .unwrap();
    let pass_rep = check(
        base_src.as_ref(),
        &CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: Some(contract_pass),
            contract_object: None,
            baseline: None,
            save_profile: Some(profile_path.clone()),
            budget: Arc::new(MemoryBudget::default()),
            vector_columns: Vec::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(pass_rep.outcome, ExitOutcome::Clean);
    assert!(pass_rep.rules.iter().all(|r| r.passed));
    assert!(profile_path.is_file());

    // Failing contract + Parquet baseline drift check on curr
    std::fs::write(
        &contract_fail,
        r#"
[table]
row_count_min = 500
row_count_max = 1000
max_null_rate = 0.0
composite_unique = [["id", "k2"]]

[columns.val]
not_null = true
min = 0.0
max = 120.0
max_psi = 0.1
max_w1_sigma = 0.2

[columns.cat]
allowed_values = ["ok", "warn"]
regex = "^(ok|warn)$"
max_ndv_change_pct = 5.0

[columns.missing_col]
not_null = true
"#,
    )
    .unwrap();
    let curr_src = open_source(curr_path.to_str().unwrap()).await.unwrap();
    let fail_rep = check(
        curr_src.as_ref(),
        &CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: Some(contract_fail),
            contract_object: None,
            baseline: Some(BaselineInput::Source(
                open_source(base_path.to_str().unwrap()).await.unwrap(),
            )),
            save_profile: None,
            budget: Arc::new(MemoryBudget::default()),
            vector_columns: Vec::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(fail_rep.outcome, ExitOutcome::Finding);
    assert!(fail_rep.rules.iter().any(|r| !r.passed));
    assert!(
        fail_rep
            .rules
            .iter()
            .any(|r| r.rule_id == "contract.missing_column" && !r.passed)
    );
    assert_eq!(
        fail_rep.drift["val"].status,
        lakediff_core::drift::DriftStatus::Drifted
    );
}

fn write_parquet_with_props(path: &Path, batches: &[RecordBatch], props: Option<WriterProperties>) {
    let file = File::create(path).expect("create parquet");
    let schema = batches[0].schema();
    let mut writer = ArrowWriter::try_new(file, schema, props).expect("arrow writer");
    for batch in batches {
        writer.write(batch).expect("write batch");
    }
    writer.close().expect("close writer");
}

#[tokio::test]
async fn golden_v1_frozen_snap_diffs_cleanly_against_expected_json() {
    let fixtures_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let snap_path = fixtures_dir.join("golden_v1.snap");
    let input_path = fixtures_dir.join("golden_v1_input.parquet");
    let expected_path = fixtures_dir.join("golden_v1_against_expected.json");

    let expected_raw = std::fs::read_to_string(&expected_path).expect("read expected json");
    let expected_json: serde_json::Value =
        serde_json::from_str(&expected_raw).expect("parse expected json");

    let right_src = open_source(input_path.to_str().expect("utf8 input path"))
        .await
        .expect("open golden_v1_input.parquet");

    let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
    opts.key_columns = vec!["id".to_owned()];
    opts.against_snap = Some(snap_path);

    let rep = tier2_diff(None, right_src.as_ref(), &opts)
        .await
        .expect("diff golden_v1.snap against golden_v1_input.parquet");

    assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 0));
    assert_eq!(rep.outcome, ExitOutcome::Clean);
    assert_eq!(rep.canonicalized_float_count, 9);
    assert!(rep.baseline_hash_only);
    assert_eq!(rep.left_rows, 16);
    assert_eq!(rep.right_rows, 16);

    let actual_json = serde_json::to_value(&rep).expect("serialize DiffReport");
    let expected_obj = expected_json
        .as_object()
        .expect("expected json must be an object");
    let actual_obj = actual_json
        .as_object()
        .expect("actual json must be an object");

    for (key, exp_val) in expected_obj {
        let act_val = actual_obj
            .get(key)
            .unwrap_or_else(|| panic!("missing DiffReport field `{key}`"));
        if matches!(key.as_str(), "left_uri" | "right_uri" | "against_snap") {
            let exp_suffix = exp_val
                .as_str()
                .and_then(|s| Path::new(s).file_name())
                .and_then(|n| n.to_str())
                .expect("expected filename");
            let act_str = act_val.as_str().expect("actual path string");
            assert!(
                act_str.ends_with(exp_suffix),
                "field `{key}` `{act_str}` did not end with `{exp_suffix}`"
            );
        } else {
            assert_eq!(
                act_val, exp_val,
                "golden_v1_against_expected.json mismatch on field `{key}`"
            );
        }
    }
}

#[tokio::test]
async fn hydrate_columns_cached_parity_wide_page_split() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("wide_multi_page.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("blob", DataType::Utf8, false),
        Field::new("raw", DataType::Binary, false),
    ]));
    let n = 40usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let blobs: Vec<String> = (0..n)
        .map(|i| format!("row_{i:02}_") + &"x".repeat(5_000))
        .collect();
    let raws: Vec<Vec<u8>> = (0..n)
        .map(|i| vec![(i as u8).wrapping_mul(7); 256])
        .collect();
    let raw_refs: Vec<&[u8]> = raws.iter().map(Vec::as_slice).collect();

    // Small data pages + write_batch_size(1) force multi-row chunks to cross page boundaries and hit 1-row fallback.
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_write_batch_size(1)
        .set_data_page_size_limit(8_192)
        .set_data_page_row_count_limit(3)
        .build();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(blobs)),
            Arc::new(BinaryArray::from(raw_refs)),
        ],
    )
    .expect("wide batch");
    write_parquet_with_props(&path, &[batch], Some(props));

    let src = open_source(path.to_str().expect("utf8 path"))
        .await
        .expect("open wide fixture");
    let reqs = vec![HydrationRequest {
        file_idx: 0,
        row_offsets: vec![0, 1, 2, 3, 4, 5, 10, 11, 25, 38, 39],
    }];
    let cols = vec!["id".to_owned(), "blob".to_owned(), "raw".to_owned()];
    let budget = MemoryBudget::default();

    let std_hydrated = src.hydrate_rows(&reqs, &cols).await.expect("hydrate_rows");
    let cached_hydrated = src
        .hydrate_columns_cached(&reqs, &cols, &budget)
        .await
        .expect("hydrate_columns_cached first");
    let cached_hydrated_2 = src
        .hydrate_columns_cached(&reqs, &cols, &budget)
        .await
        .expect("hydrate_columns_cached second");

    let cached_hydrated_tight = src
        .hydrate_columns_cached(&reqs, &cols, &MemoryBudget::new(1024 * 1024))
        .await
        .expect("hydrate_columns_cached tight budget");

    assert!(
        cached_hydrated_tight
            .iter()
            .any(|hb| hb.batch.num_rows() < 11),
        "expected tight budget to chunk multi-page wide rows"
    );

    #[derive(Debug, PartialEq)]
    struct FlattenedHydratedRow {
        file_idx: u32,
        row_offset: u32,
        schema: Schema,
        id: i64,
        blob: String,
        raw: Vec<u8>,
        hash: u128,
    }

    let flatten = |batches: &[HydratedBatch]| -> Vec<FlattenedHydratedRow> {
        let mut hasher = ColumnarHasher::default();
        let mut rows = Vec::new();
        for hb in batches {
            let id_idx = hb.batch.schema().index_of("id").expect("id idx");
            let blob_idx = hb.batch.schema().index_of("blob").expect("blob idx");
            let raw_idx = hb.batch.schema().index_of("raw").expect("raw idx");
            let specs = [
                ColumnHashSpec {
                    canonical_name: "id",
                    input: ColumnInput::BatchCol(id_idx),
                },
                ColumnHashSpec {
                    canonical_name: "blob",
                    input: ColumnInput::BatchCol(blob_idx),
                },
                ColumnHashSpec {
                    canonical_name: "raw",
                    input: ColumnInput::BatchCol(raw_idx),
                },
            ];
            let hashes = hasher
                .hash_columns_with_defaults(&hb.batch, &specs)
                .expect("hash hydrated batch");
            let id_arr = hb
                .batch
                .column(id_idx)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id Int64Array");
            let blob_col = hb.batch.column(blob_idx);
            let raw_col = hb.batch.column(raw_idx);
            let row_schema = hb.batch.schema().as_ref().clone();
            for (i, &row_off) in hb.row_offsets.iter().enumerate().take(hb.batch.num_rows()) {
                let blob_str = if let Some(sv) = blob_col.as_any().downcast_ref::<StringViewArray>()
                {
                    sv.value(i).to_owned()
                } else if let Some(sa) = blob_col.as_any().downcast_ref::<StringArray>() {
                    sa.value(i).to_owned()
                } else {
                    panic!("unexpected blob type {:?}", blob_col.data_type());
                };
                let raw_bytes = if let Some(bv) = raw_col.as_any().downcast_ref::<BinaryViewArray>()
                {
                    bv.value(i).to_vec()
                } else if let Some(ba) = raw_col.as_any().downcast_ref::<BinaryArray>() {
                    ba.value(i).to_vec()
                } else {
                    panic!("unexpected raw type {:?}", raw_col.data_type());
                };
                rows.push(FlattenedHydratedRow {
                    file_idx: hb.file_idx,
                    row_offset: row_off,
                    schema: row_schema.clone(),
                    id: id_arr.value(i),
                    blob: blob_str,
                    raw: raw_bytes,
                    hash: hashes[i],
                });
            }
        }
        rows
    };

    let f_std = flatten(&std_hydrated);
    let f_cached = flatten(&cached_hydrated);
    let f_cached_2 = flatten(&cached_hydrated_2);
    let f_cached_tight = flatten(&cached_hydrated_tight);
    assert_eq!(f_std.len(), 11);
    assert_eq!(f_std, f_cached);
    assert_eq!(f_cached, f_cached_2);
    assert_eq!(f_cached, f_cached_tight);
}

#[tokio::test]
async fn gate3_cross_file_duplicate_pk_error_and_warn() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l_dir = dir.path().join("left");
    let r_dir = dir.path().join("right");
    std::fs::create_dir_all(&l_dir).expect("create left dir");
    std::fs::create_dir_all(&r_dir).expect("create right dir");

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch_a = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(Int64Array::from(vec![10, 20])),
        ],
    )
    .expect("batch_a");
    let batch_b = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 3])),
            Arc::new(Int64Array::from(vec![10, 30])),
        ],
    )
    .expect("batch_b");

    write_parquet(&l_dir.join("a.parquet"), &batch_a);
    write_parquet(&l_dir.join("b.parquet"), &batch_b);
    write_parquet(&r_dir.join("a.parquet"), &batch_a);
    write_parquet(&r_dir.join("b.parquet"), &batch_b);

    let left_src = open_source(l_dir.to_str().expect("left utf8"))
        .await
        .expect("open left");
    let right_src = open_source(r_dir.to_str().expect("right utf8"))
        .await
        .expect("open right");

    let mut err_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
    err_opts.key_columns = vec!["id".to_owned()];
    err_opts.on_dup = OnDupPolicy::Error;
    let err = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &err_opts)
        .await
        .expect_err("Error policy must fail with InvalidContract");
    assert!(matches!(err, LakeDiffError::InvalidContract(_)));

    let mut warn_opts = err_opts.clone();
    warn_opts.on_dup = OnDupPolicy::Warn;
    let warn_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &warn_opts)
        .await
        .expect("Warn policy succeeds");
    assert_eq!(warn_rep.duplicate_pk_count, 2);
    assert_eq!(
        (warn_rep.added, warn_rep.removed, warn_rep.modified),
        (0, 0, 0)
    );
    assert_eq!(warn_rep.outcome, ExitOutcome::Clean);
    assert!(
        warn_rep
            .findings
            .iter()
            .any(|f| f.rule_id == "diff.duplicate_pk")
    );

    let mut match_opts = err_opts;
    match_opts.on_dup = OnDupPolicy::Match;
    let match_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &match_opts)
        .await
        .expect("Match policy succeeds");
    assert_eq!(match_rep.duplicate_pk_count, 2);
    assert_eq!(
        (match_rep.added, match_rep.removed, match_rep.modified),
        (0, 0, 0)
    );
    assert_eq!(match_rep.outcome, ExitOutcome::Clean);
}

#[tokio::test]
async fn gate3_single_rg_duplicate_under_match() {
    let dir = tempfile::tempdir().expect("tempdir");
    let left_path = dir.path().join("left.parquet");
    let right_path = dir.path().join("right.parquet");

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 1])),
            Arc::new(Int64Array::from(vec![42, 42])),
        ],
    )
    .expect("single RG dup batch");
    write_parquet(&left_path, &batch);
    write_parquet(&right_path, &batch);

    let left_src = open_source(left_path.to_str().expect("left utf8"))
        .await
        .expect("open left");
    let right_src = open_source(right_path.to_str().expect("right utf8"))
        .await
        .expect("open right");

    let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
    opts.key_columns = vec!["id".to_owned()];
    opts.on_dup = OnDupPolicy::Match;

    let rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &opts)
        .await
        .expect("diff under --on-dup match");
    assert_eq!(rep.pruned_files, 0);
    assert_eq!(rep.pruned_row_groups, 0);
    assert_eq!(rep.duplicate_pk_count, 2);
    assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 0));
    assert_eq!(rep.outcome, ExitOutcome::Clean);
}

#[tokio::test]
async fn gate3_fixpoint_cascade_unprune() {
    let dir = tempfile::tempdir().expect("tempdir");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let make_batch = |ids: Vec<i64>, vals: Vec<i64>| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(vals)),
            ],
        )
        .expect("batch")
    };

    // Case A: Step 1 cascade across 3 paired files (`p0` modified -> `p1` overlaps `p0` -> `p2` overlaps `p1` only).
    let l_a = dir.path().join("left_a");
    let r_a = dir.path().join("right_a");
    std::fs::create_dir_all(&l_a).expect("create l_a");
    std::fs::create_dir_all(&r_a).expect("create r_a");
    write_parquet(
        &l_a.join("p0.parquet"),
        &make_batch(vec![1, 5, 10], vec![1, 5, 10]),
    );
    write_parquet(
        &r_a.join("p0.parquet"),
        &make_batch(vec![1, 5, 10], vec![1, 999, 10]),
    );
    write_parquet(
        &l_a.join("p1.parquet"),
        &make_batch(vec![8, 20], vec![8, 20]),
    );
    write_parquet(
        &r_a.join("p1.parquet"),
        &make_batch(vec![8, 20], vec![8, 20]),
    );
    write_parquet(
        &l_a.join("p2.parquet"),
        &make_batch(vec![18, 30], vec![18, 30]),
    );
    write_parquet(
        &r_a.join("p2.parquet"),
        &make_batch(vec![18, 30], vec![18, 30]),
    );

    let src_la = open_source(l_a.to_str().expect("la utf8"))
        .await
        .expect("open la");
    let src_ra = open_source(r_a.to_str().expect("ra utf8"))
        .await
        .expect("open ra");
    let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
    opts.key_columns = vec!["id".to_owned()];
    let rep_a = tier2_diff(Some(src_la.as_ref()), src_ra.as_ref(), &opts)
        .await
        .expect("Step 1 cascade diff");
    assert_eq!(rep_a.pruned_files, 0);
    assert_eq!(rep_a.pruned_row_groups, 0);
    assert_eq!((rep_a.added, rep_a.removed, rep_a.modified), (0, 0, 1));

    // Case B: Step 3 cascade across 3 paired files (`p0` has dup PK -> Step 2 unprunes `p0` -> Step 3 cascades `p0 -> p1 -> p2`).
    let l_b = dir.path().join("left_b");
    let r_b = dir.path().join("right_b");
    std::fs::create_dir_all(&l_b).expect("create l_b");
    std::fs::create_dir_all(&r_b).expect("create r_b");
    write_parquet(
        &l_b.join("p0.parquet"),
        &make_batch(vec![1, 5, 5, 10], vec![1, 5, 5, 10]),
    );
    write_parquet(
        &r_b.join("p0.parquet"),
        &make_batch(vec![1, 5, 5, 10], vec![1, 5, 5, 10]),
    );
    write_parquet(
        &l_b.join("p1.parquet"),
        &make_batch(vec![8, 20], vec![8, 20]),
    );
    write_parquet(
        &r_b.join("p1.parquet"),
        &make_batch(vec![8, 20], vec![8, 20]),
    );
    write_parquet(
        &l_b.join("p2.parquet"),
        &make_batch(vec![18, 30], vec![18, 30]),
    );
    write_parquet(
        &r_b.join("p2.parquet"),
        &make_batch(vec![18, 30], vec![18, 30]),
    );

    let src_lb = open_source(l_b.to_str().expect("lb utf8"))
        .await
        .expect("open lb");
    let src_rb = open_source(r_b.to_str().expect("rb utf8"))
        .await
        .expect("open rb");
    let mut warn_opts = opts;
    warn_opts.on_dup = OnDupPolicy::Warn;
    let rep_b = tier2_diff(Some(src_lb.as_ref()), src_rb.as_ref(), &warn_opts)
        .await
        .expect("Step 3 cascade diff");
    assert_eq!(rep_b.pruned_files, 0);
    assert_eq!(rep_b.pruned_row_groups, 0);
    assert_eq!(rep_b.duplicate_pk_count, 2);
}

#[tokio::test]
async fn gate3_float_signed_zero_pk_not_certified_unique() {
    let dir = tempfile::tempdir().expect("tempdir");
    let left_path = dir.path().join("left.parquet");
    let right_path = dir.path().join("right.parquet");

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Float64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Float64Array::from(vec![-0.0_f64, 0.0_f64])),
            Arc::new(Int64Array::from(vec![10, 20])),
        ],
    )
    .expect("signed zero batch");
    write_parquet_with_props(
        &left_path,
        std::slice::from_ref(&batch),
        Some(props.clone()),
    );
    write_parquet_with_props(&right_path, &[batch], Some(props));

    let left_src = open_source(left_path.to_str().expect("left utf8"))
        .await
        .expect("open left");
    let right_src = open_source(right_path.to_str().expect("right utf8"))
        .await
        .expect("open right");

    let bounds = left_src
        .exact_key_bounds("id")
        .await
        .expect("exact_key_bounds");
    assert_eq!(bounds.len(), 1);
    assert_eq!(bounds[0].len(), 1);
    assert!(
        bounds[0][0].interval.is_none(),
        "float PK must be excluded from ExactKeyInterval certification"
    );

    let mut err_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
    err_opts.key_columns = vec!["id".to_owned()];
    err_opts.on_dup = OnDupPolicy::Error;
    let err = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &err_opts)
        .await
        .expect_err("signed zero float PK must trigger InvalidContract under --on-dup error");
    assert!(matches!(err, LakeDiffError::InvalidContract(_)));

    let mut warn_opts = err_opts;
    warn_opts.on_dup = OnDupPolicy::Warn;
    let warn_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &warn_opts)
        .await
        .expect("signed zero float PK under --on-dup warn");
    assert_eq!(warn_rep.pruned_files, 0);
    assert_eq!(warn_rep.pruned_row_groups, 0);
    assert_eq!(warn_rep.duplicate_pk_count, 2);
}

#[tokio::test]
async fn gate2_weak_stats_counterexamples_prevent_false_pruning() {
    let dir = tempfile::tempdir().expect("tempdir");
    let props_dict = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_dictionary_enabled(true)
        .build();
    let props_plain = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_dictionary_enabled(false)
        .build();

    let run_pair =
        |name: &str, left_b: RecordBatch, right_b: RecordBatch, props: WriterProperties| {
            let lp = dir.path().join(format!("{name}_l.parquet"));
            let rp = dir.path().join(format!("{name}_r.parquet"));
            write_parquet_with_props(&lp, &[left_b], Some(props.clone()));
            write_parquet_with_props(&rp, &[right_b], Some(props));
            async move {
                let l = open_source(lp.to_str().expect("lp")).await.expect("open l");
                let r = open_source(rp.to_str().expect("rp")).await.expect("open r");
                let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
                opts.key_columns = vec!["id".to_owned()];
                tier2_diff(Some(l.as_ref()), r.as_ref(), &opts)
                    .await
                    .expect("diff counterexample")
            }
        };

    let int_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Int64, true),
    ]));

    // 1. Interior value mutation: min=1, max=3, null_count=0, distinct=3 on both.
    let rep1 = run_pair(
        "interior_mut",
        RecordBatch::try_new(
            Arc::clone(&int_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![Some(1), Some(2), Some(3)])),
            ],
        )
        .expect("l1"),
        RecordBatch::try_new(
            Arc::clone(&int_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![Some(1), Some(99), Some(3)])),
            ],
        )
        .expect("r1"),
        props_plain.clone(),
    )
    .await;
    assert_eq!((rep1.pruned_files, rep1.pruned_row_groups), (0, 0));
    assert_eq!(rep1.modified, 1);

    // 2. Null-position swap: min=1, max=3, null_count=1 on both.
    let rep2 = run_pair(
        "null_swap",
        RecordBatch::try_new(
            Arc::clone(&int_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![Some(1), None, Some(3)])),
            ],
        )
        .expect("l2"),
        RecordBatch::try_new(
            Arc::clone(&int_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![None, Some(1), Some(3)])),
            ],
        )
        .expect("r2"),
        props_plain.clone(),
    )
    .await;
    assert_eq!((rep2.pruned_files, rep2.pruned_row_groups), (0, 0));
    assert_eq!(rep2.modified, 2);

    // 3. PK-value permutation: identical sorted column multisets on every column.
    let rep3 = run_pair(
        "pk_perm",
        RecordBatch::try_new(
            Arc::clone(&int_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![Some(10), Some(20), Some(30)])),
            ],
        )
        .expect("l3"),
        RecordBatch::try_new(
            int_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![Some(30), Some(20), Some(10)])),
            ],
        )
        .expect("r3"),
        props_plain.clone(),
    )
    .await;
    assert_eq!((rep3.pruned_files, rep3.pruned_row_groups), (0, 0));
    assert_eq!(rep3.modified, 2);

    // 4. Dictionary/RLE run-boundary shift: ["a", "a", "b"] vs ["a", "b", "b"].
    let str_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let rep4 = run_pair(
        "dict_run_shift",
        RecordBatch::try_new(
            Arc::clone(&str_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["a", "a", "b"])),
            ],
        )
        .expect("l4"),
        RecordBatch::try_new(
            str_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["a", "b", "b"])),
            ],
        )
        .expect("r4"),
        props_dict,
    )
    .await;
    assert_eq!((rep4.pruned_files, rep4.pruned_row_groups), (0, 0));
    assert_eq!(rep4.modified, 1);

    // 5. Finite float -> NaN: min=1.0, max=3.0, null_count=0 on both.
    let flt_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("f", DataType::Float64, false),
    ]));
    let rep5 = run_pair(
        "float_to_nan",
        RecordBatch::try_new(
            Arc::clone(&flt_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0])),
            ],
        )
        .expect("l5"),
        RecordBatch::try_new(
            flt_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float64Array::from(vec![1.0, f64::NAN, 3.0])),
            ],
        )
        .expect("r5"),
        props_plain,
    )
    .await;
    assert_eq!((rep5.pruned_files, rep5.pruned_row_groups), (0, 0));
    assert_eq!(rep5.modified, 1);
}

struct QuirkyOffsetSource {
    inner: Box<dyn LakeSource>,
    force_quirk: &'static str,
}

impl LakeSource for QuirkyOffsetSource {
    fn uri_display(&self) -> &str {
        self.inner.uri_display()
    }

    fn snapshot_meta(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
        self.inner.snapshot_meta()
    }

    fn open_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>> {
        self.inner.open_scan(opts)
    }

    fn open_indexed_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<IndexedBatch>>> {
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
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.inner.hydrate_rows(requests, projected_columns)
    }

    fn hydrate_rows_with_budget(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.inner
            .hydrate_rows_with_budget(requests, projected_columns, budget)
    }

    fn hydrate_columns_cached(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.inner
            .hydrate_columns_cached(requests, projected_columns, budget)
    }

    fn scan_footprint(
        &self,
        projected_columns: Option<&[String]>,
    ) -> Pin<Box<dyn Future<Output = Result<TableScanFootprint>> + Send + '_>> {
        self.inner.scan_footprint(projected_columns)
    }

    fn file_identity_metadata(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<FileContentIdentity>>> + Send + '_>> {
        Box::pin(async move {
            let mut idents = self.inner.file_identity_metadata().await?;
            // Force Gate 2 fallback from inode match to chunk-hash offset validation.
            for id in &mut idents {
                id.local_dev_ino = None;
                id.e_tag = None;
            }
            Ok(idents)
        })
    }

    fn row_group_chunk_hashes(
        &self,
        _file_idx: u32,
        rg_indices: &[usize],
        _aligned_root_cols: &[String],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<ChunkHashOutcome>>> + Send + '_>> {
        let rgs = rg_indices.to_vec();
        let quirk = self.force_quirk;
        Box::pin(async move {
            let col_type = Arc::new(
                ParquetType::primitive_type_builder("id", parquet::basic::Type::INT64)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .expect("parquet type"),
            );
            let descr = Arc::new(ColumnDescriptor::new(
                col_type,
                0,
                0,
                ColumnPath::from("id"),
            ));
            let reason = if quirk == "dict_off_0" {
                let col_chunk = ColumnChunkMetaData::builder(descr)
                    .set_dictionary_page_offset(Some(0))
                    .set_data_page_offset(4)
                    .set_total_compressed_size(16)
                    .build()
                    .expect("col chunk");
                let err = safe_column_chunk_byte_range(&col_chunk, 1024)
                    .expect_err("dict_off = 0 must be rejected");
                err.to_owned()
            } else {
                let err = verify_non_overlapping_ranges(&[4..24, 20..40])
                    .expect_err("overlapping ranges must be rejected");
                err.to_owned()
            };
            Ok(rgs
                .into_iter()
                .map(|rg_idx| ChunkHashOutcome::NotPrunable {
                    rg_idx,
                    reason: reason.clone(),
                })
                .collect())
        })
    }

    fn exact_key_bounds(
        &self,
        key_column: &str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<RowGroupKeyBounds>>>> + Send + '_>> {
        self.inner.exact_key_bounds(key_column)
    }
}

#[tokio::test]
async fn gate2_quirky_offsets_declines_to_prune_without_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let left_path = dir.path().join("left.parquet");
    let right_path = dir.path().join("right.parquet");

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
    .expect("batch");
    write_parquet(&left_path, &batch);
    write_parquet(&right_path, &batch);

    for quirk in ["dict_off_0", "overlapping_ranges"] {
        let left_src = QuirkyOffsetSource {
            inner: open_source(left_path.to_str().expect("left utf8"))
                .await
                .expect("open left"),
            force_quirk: quirk,
        };
        let right_src = QuirkyOffsetSource {
            inner: open_source(right_path.to_str().expect("right utf8"))
                .await
                .expect("open right"),
            force_quirk: quirk,
        };

        let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.key_columns = vec!["id".to_owned()];
        let rep = tier2_diff(Some(&left_src), &right_src, &opts)
            .await
            .expect("quirky offsets must decline pruning without error");
        assert_eq!(rep.pruned_files, 0);
        assert_eq!(rep.pruned_row_groups, 0);
        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 0));
        assert_eq!(rep.outcome, ExitOutcome::Clean);
    }
}

struct CountingHydrateSource {
    inner: Box<dyn LakeSource>,
    hydrate_rows_calls: AtomicUsize,
    hydrate_columns_cached_calls: AtomicUsize,
}

impl CountingHydrateSource {
    fn new(inner: Box<dyn LakeSource>) -> Self {
        Self {
            inner,
            hydrate_rows_calls: AtomicUsize::new(0),
            hydrate_columns_cached_calls: AtomicUsize::new(0),
        }
    }
}

impl LakeSource for CountingHydrateSource {
    fn uri_display(&self) -> &str {
        self.inner.uri_display()
    }

    fn snapshot_meta(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
        self.inner.snapshot_meta()
    }

    fn open_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>> {
        self.inner.open_scan(opts)
    }

    fn open_indexed_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<IndexedBatch>>> {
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
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_rows_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.hydrate_rows(requests, projected_columns)
    }

    fn hydrate_rows_with_budget(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_rows_calls.fetch_add(1, Ordering::Relaxed);
        self.inner
            .hydrate_rows_with_budget(requests, projected_columns, budget)
    }

    fn hydrate_columns_cached(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.hydrate_columns_cached_calls
            .fetch_add(1, Ordering::Relaxed);
        self.inner
            .hydrate_columns_cached(requests, projected_columns, budget)
    }

    fn scan_footprint(
        &self,
        projected_columns: Option<&[String]>,
    ) -> Pin<Box<dyn Future<Output = Result<TableScanFootprint>> + Send + '_>> {
        self.inner.scan_footprint(projected_columns)
    }

    fn file_identity_metadata(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<FileContentIdentity>>> + Send + '_>> {
        self.inner.file_identity_metadata()
    }

    fn row_group_chunk_hashes(
        &self,
        file_idx: u32,
        rg_indices: &[usize],
        aligned_root_cols: &[String],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<ChunkHashOutcome>>> + Send + '_>> {
        self.inner
            .row_group_chunk_hashes(file_idx, rg_indices, aligned_root_cols)
    }

    fn exact_key_bounds(
        &self,
        key_column: &str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<RowGroupKeyBounds>>>> + Send + '_>> {
        self.inner.exact_key_bounds(key_column)
    }
}

#[tokio::test]
async fn phase2_medium_width_multi_rg_attribution_bounded_rss() {
    let dir = tempfile::tempdir().expect("tempdir");
    let left_path = dir.path().join("med_left.parquet");
    let right_path = dir.path().join("med_right.parquet");

    // 64 columns: `id` + 61 Utf8 (~40B/row) + 2 Binary (~40B/row) => est_row_bytes ~ 2,800 B (< 4096).
    let mut fields = vec![Field::new("id", DataType::Int64, false)];
    for c in 0..61 {
        fields.push(Field::new(format!("c{c:02}"), DataType::Utf8, false));
    }
    fields.push(Field::new("b0", DataType::Binary, false));
    fields.push(Field::new("b1", DataType::Binary, false));
    let schema = Arc::new(Schema::new(fields));

    let rgs_count = 32usize;
    let rows_per_rg = 128usize; // 32 * 128 = 4,096 rows total
    let pad = "x".repeat(32);
    let make_rgs = |mutate: bool| -> Vec<RecordBatch> {
        (0..rgs_count)
            .map(|rg| {
                let start = rg * rows_per_rg;
                let end = start + rows_per_rg;
                let mut cols: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(
                    (start..end).map(|i| i as i64),
                ))];
                for c in 0..61 {
                    let vals: Vec<String> = (start..end)
                        .map(|i| {
                            if mutate && c == 0 {
                                format!("mut0_{i:05}_{pad}")
                            } else {
                                format!("val{c:02}_{i:05}_{pad}")
                            }
                        })
                        .collect();
                    cols.push(Arc::new(StringArray::from(vals)));
                }
                let b0_vals: Vec<Vec<u8>> = (start..end)
                    .map(|i| {
                        let mut v = format!("bin0_{i:05}_{pad}").into_bytes();
                        if mutate && i % 4 == 0 {
                            v[0] = b'M';
                        }
                        v
                    })
                    .collect();
                let b1_vals: Vec<Vec<u8>> = (start..end)
                    .map(|i| format!("bin1_{i:05}_{pad}").into_bytes())
                    .collect();
                cols.push(Arc::new(BinaryArray::from(
                    b0_vals.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                )));
                cols.push(Arc::new(BinaryArray::from(
                    b1_vals.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                )));
                RecordBatch::try_new(Arc::clone(&schema), cols).expect("rg batch")
            })
            .collect()
    };

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_max_row_group_row_count(Some(rows_per_rg))
        .build();
    write_parquet_with_props(&left_path, &make_rgs(false), Some(props.clone()));
    write_parquet_with_props(&right_path, &make_rgs(true), Some(props));

    let left_raw = open_source(left_path.to_str().expect("left utf8"))
        .await
        .expect("open left");
    let right_raw = open_source(right_path.to_str().expect("right utf8"))
        .await
        .expect("open right");

    let meta = right_raw.snapshot_meta().await.expect("snapshot_meta");
    assert_eq!(meta.total_rows, 4_096);
    assert_eq!(meta.files[0].row_groups.len(), 32);
    assert!(
        meta.est_row_bytes > 2_000 && meta.est_row_bytes < 4_096,
        "expected est_row_bytes ~ 2,800 B < 4096, got {}",
        meta.est_row_bytes
    );

    let budget_128m = Arc::new(MemoryBudget::new(128 * 1024 * 1024));
    let chunk_size = budget_128m.adaptive_hydration_chunk_size(meta.est_row_bytes, 64);
    assert!(
        chunk_size < 1024,
        "expected adaptive_hydration_chunk_size < 1024 under 128MiB for 64 cols, got {chunk_size}"
    );

    // Verify build_arrow_reader_schema_hint applies Utf8 -> Utf8View and Binary -> BinaryView.
    let pq_reader = SerializedFileReader::new(File::open(&right_path).expect("open pq"))
        .expect("SerializedFileReader");
    let proj_cols: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
    let hinted = build_arrow_reader_schema_hint(pq_reader.metadata(), &schema, Some(&proj_cols))
        .expect("build_arrow_reader_schema_hint must apply to Utf8/Binary");
    assert_eq!(
        hinted.field_with_name("c00").expect("c00").data_type(),
        &DataType::Utf8View
    );
    assert_eq!(
        hinted.field_with_name("b0").expect("b0").data_type(),
        &DataType::BinaryView
    );

    let left_128 = CountingHydrateSource::new(left_raw);
    let right_128 = CountingHydrateSource::new(right_raw);

    let mut opts_128 = DiffOptions::with_budget(budget_128m);
    opts_128.key_columns = vec!["id".to_owned()];
    opts_128.attribution_exact = true;
    opts_128.sample_limit = 16;

    let rep_128 = tier2_diff(Some(&left_128), &right_128, &opts_128)
        .await
        .expect("128MiB diff");

    assert_eq!(
        (rep_128.added, rep_128.removed, rep_128.modified),
        (0, 0, 4_096)
    );
    assert_eq!(rep_128.attribution_mode, AttributionMode::Exact);
    assert!(
        left_128
            .hydrate_columns_cached_calls
            .load(Ordering::Relaxed)
            >= 64
            && right_128
                .hydrate_columns_cached_calls
                .load(Ordering::Relaxed)
                >= 64,
        "expected 1-col Phase-2 attribution via hydrate_columns_cached to trigger under 128MiB"
    );

    // Unbudgeted reference (4 GiB) takes multi-col Phase-2 path.
    let left_ref = CountingHydrateSource::new(
        open_source(left_path.to_str().expect("left utf8"))
            .await
            .expect("open left ref"),
    );
    let right_ref = CountingHydrateSource::new(
        open_source(right_path.to_str().expect("right utf8"))
            .await
            .expect("open right ref"),
    );
    let mut opts_ref =
        DiffOptions::with_budget(Arc::new(MemoryBudget::new(4 * 1024 * 1024 * 1024)));
    opts_ref.key_columns = vec!["id".to_owned()];
    opts_ref.attribution_exact = true;
    opts_ref.sample_limit = 16;

    let rep_ref = tier2_diff(Some(&left_ref), &right_ref, &opts_ref)
        .await
        .expect("unbudgeted reference diff");
    assert!(left_ref.hydrate_rows_calls.load(Ordering::Relaxed) > 0);
    assert_eq!(
        left_ref
            .hydrate_columns_cached_calls
            .load(Ordering::Relaxed),
        0
    );

    assert_eq!(rep_128.column_attribution, rep_ref.column_attribution);
    assert_eq!(
        rep_128.column_attribution_details,
        rep_ref.column_attribution_details
    );
    assert_eq!(rep_128.samples, rep_ref.samples);
    assert_eq!(rep_128.outcome, rep_ref.outcome);
}

/// Delegates everything to `inner` but never returns the row at `dropped_offset` on hydration,
/// as a source that changed or misbehaved between the scan and phase 2 would.
struct DroppingHydrateSource {
    inner: Box<dyn LakeSource>,
    dropped_offset: u32,
}

impl DroppingHydrateSource {
    fn drop_row<'a>(
        &self,
        fut: Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + 'a>>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + 'a>> {
        let dropped = self.dropped_offset;
        Box::pin(async move {
            let mut out = Vec::new();
            for hb in fut.await? {
                let keep: Vec<bool> = hb.row_offsets.iter().map(|&o| o != dropped).collect();
                let batch = arrow_select::filter::filter_record_batch(
                    &hb.batch,
                    &arrow_array::BooleanArray::from(keep),
                )
                .unwrap();
                let row_offsets: Vec<u32> = hb
                    .row_offsets
                    .into_iter()
                    .filter(|&o| o != dropped)
                    .collect();
                out.push(HydratedBatch {
                    file_idx: hb.file_idx,
                    row_offsets,
                    batch,
                });
            }
            Ok(out)
        })
    }
}

impl LakeSource for DroppingHydrateSource {
    fn uri_display(&self) -> &str {
        self.inner.uri_display()
    }

    fn snapshot_meta(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
        self.inner.snapshot_meta()
    }

    fn open_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>> {
        self.inner.open_scan(opts)
    }

    fn open_indexed_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<IndexedBatch>>> {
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
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.drop_row(self.inner.hydrate_rows(requests, projected_columns))
    }

    fn hydrate_rows_with_budget(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.drop_row(
            self.inner
                .hydrate_rows_with_budget(requests, projected_columns, budget),
        )
    }

    fn hydrate_columns_cached(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
        budget: &MemoryBudget,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        self.drop_row(
            self.inner
                .hydrate_columns_cached(requests, projected_columns, budget),
        )
    }

    fn scan_footprint(
        &self,
        projected_columns: Option<&[String]>,
    ) -> Pin<Box<dyn Future<Output = Result<TableScanFootprint>> + Send + '_>> {
        self.inner.scan_footprint(projected_columns)
    }

    fn file_identity_metadata(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<FileContentIdentity>>> + Send + '_>> {
        self.inner.file_identity_metadata()
    }

    fn row_group_chunk_hashes(
        &self,
        file_idx: u32,
        rg_indices: &[usize],
        aligned_root_cols: &[String],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<ChunkHashOutcome>>> + Send + '_>> {
        self.inner
            .row_group_chunk_hashes(file_idx, rg_indices, aligned_root_cols)
    }

    fn exact_key_bounds(
        &self,
        key_column: &str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<RowGroupKeyBounds>>>> + Send + '_>> {
        self.inner.exact_key_bounds(key_column)
    }
}

/// A modified-pair candidate whose row cannot be re-read in phase 2 must fail the diff (exit 2)
/// rather than be dropped from the tolerance verdict, the counts, or the exports.
#[tokio::test]
async fn tolerance_phase2_fails_closed_when_a_candidate_row_cannot_be_hydrated() {
    let dir = tempfile::tempdir().unwrap();
    let left_path = dir.path().join("left.parquet");
    let right_path = dir.path().join("right.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Float64, false),
    ]));
    let batch = |vals: Vec<f64>| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float64Array::from(vals)),
            ],
        )
        .unwrap()
    };
    write_parquet(&left_path, &batch(vec![1.0, 2.0, 3.0]));
    // id 2 changes beyond tolerance, id 3 within it.
    write_parquet(&right_path, &batch(vec![1.0, 2.5, 3.0005]));

    for (label, dropped_offset, expect_ok) in [
        ("control", u32::MAX, true),
        ("modified_row_missing", 1, false),
        ("within_tolerance_row_missing", 2, false),
    ] {
        let left = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right = DroppingHydrateSource {
            inner: open_source(right_path.to_str().unwrap()).await.unwrap(),
            dropped_offset,
        };
        let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        opts.key_columns = vec!["id".to_owned()];
        opts.float_abs_tol = Some(0.001);
        let res = tier2_diff(Some(left.as_ref()), &right, &opts).await;
        if expect_ok {
            let rep = res.unwrap();
            assert_eq!(rep.modified, 1, "{label}");
            assert_eq!(rep.within_tolerance_rows, 1, "{label}");
        } else {
            let err = res.expect_err(label);
            assert!(matches!(err, LakeDiffError::External(_)), "{label}: {err}");
        }
    }
}
