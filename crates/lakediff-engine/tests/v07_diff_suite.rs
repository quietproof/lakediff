//! v0.7.0 diff/suite features: dirty-key export, duplicate samples, explicit file lists,
//! identical-input skip, `left_snapshot`, parallel `--jobs`, and the suite `failures` summary.
#![allow(clippy::unwrap_used)]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{Array, Decimal128Array, Int64Array, ListArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use lakediff_core::{LakeDiffError, MemoryBudget};
use lakediff_engine::report::{ExitOutcome, OnDupPolicy, SuiteTableStatus};
use lakediff_engine::{
    DiffOptions, SnapshotOptions, SuiteConfig, SuiteRunOptions, run_suite, tier2_diff,
    write_snapshot,
};
use lakediff_source::{open_source, open_source_files};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::properties::WriterProperties;

const BIG: i64 = 9_007_199_254_740_993;

fn write_batch(path: &Path, batch: &RecordBatch, rg: Option<usize>) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let props = rg.map(|n| {
        WriterProperties::builder()
            .set_max_row_group_row_count(Some(n))
            .build()
    });
    let mut w = ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), props).unwrap();
    w.write(batch).unwrap();
    w.close().unwrap();
}

fn id_val(ids: &[i64], vals: &[i64]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(Int64Array::from(vals.to_vec())),
        ],
    )
    .unwrap()
}

fn read_parquet(path: &Path) -> Vec<RecordBatch> {
    ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap())
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn opts(budget_mib: usize) -> DiffOptions {
    let mut o = DiffOptions::with_budget(Arc::new(MemoryBudget::new(budget_mib * 1024 * 1024)));
    o.key_columns = vec!["id".to_owned()];
    o
}

#[tokio::test]
async fn dirty_keys_parquet_exact_composite_key_and_changed_columns() {
    let dir = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d", DataType::Decimal128(38, 18), false),
        Field::new("a", DataType::Utf8, true),
        Field::new("b", DataType::Int64, true),
    ]));
    let mk = |ids: Vec<i64>, decs: Vec<i128>, a: Vec<&str>, b: Vec<i64>| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(
                    Decimal128Array::from(decs)
                        .with_precision_and_scale(38, 18)
                        .unwrap(),
                ),
                Arc::new(StringArray::from(a)),
                Arc::new(Int64Array::from(b)),
            ],
        )
        .unwrap()
    };
    let left = dir.path().join("l.parquet");
    let right = dir.path().join("r.parquet");
    write_batch(
        &left,
        &mk(
            vec![BIG, BIG + 1, BIG + 2],
            vec![1, 2, 3],
            vec!["x", "y", "z"],
            vec![1, 2, 3],
        ),
        None,
    );
    write_batch(
        &right,
        &mk(
            vec![BIG + 1, BIG + 2, BIG + 3],
            vec![2, 3, 4],
            vec!["Y", "z", "w"],
            vec![2, 30, 4],
        ),
        None,
    );
    let out = dir.path().join("dk.parquet");
    let mut o = opts(64);
    o.key_columns = vec!["id".to_owned(), "d".to_owned()];
    o.write_dirty_keys = Some(out.clone());
    let l = open_source(left.to_str().unwrap()).await.unwrap();
    let r = open_source(right.to_str().unwrap()).await.unwrap();
    let rep = tier2_diff(Some(l.as_ref()), r.as_ref(), &o).await.unwrap();
    assert_eq!((rep.added, rep.removed, rep.modified), (1, 1, 2));
    assert_eq!(rep.dirty_key_count, Some(4));
    assert_eq!(rep.dirty_keys_path.as_deref(), Some(out.to_str().unwrap()));

    let batches = read_parquet(&out);
    let schema = batches[0].schema();
    assert_eq!(
        schema.field_with_name("id").unwrap().data_type(),
        &DataType::Int64
    );
    assert_eq!(
        schema.field_with_name("d").unwrap().data_type(),
        &DataType::Decimal128(38, 18)
    );
    let mut seen = Vec::new();
    for b in &batches {
        let ids = b
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let decs = b
            .column_by_name("d")
            .unwrap()
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap();
        let kinds = b
            .column_by_name("change_kind")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let changed = b
            .column_by_name("changed_columns")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        for i in 0..b.num_rows() {
            let cols: Option<Vec<String>> = (!changed.is_null(i)).then(|| {
                let v = changed.value(i);
                let s = v.as_any().downcast_ref::<StringArray>().unwrap();
                (0..s.len()).map(|j| s.value(j).to_owned()).collect()
            });
            seen.push((kinds.value(i).to_owned(), ids.value(i), decs.value(i), cols));
        }
    }
    seen.sort();
    assert_eq!(
        seen,
        vec![
            ("added".to_owned(), BIG + 3, 4, None),
            (
                "modified".to_owned(),
                BIG + 1,
                2,
                Some(vec!["a".to_owned()])
            ),
            (
                "modified".to_owned(),
                BIG + 2,
                3,
                Some(vec!["b".to_owned()])
            ),
            ("removed".to_owned(), BIG, 1, None),
        ]
    );
}

#[tokio::test]
async fn dirty_keys_identical_in_memory_vs_forced_spill_and_ndjson() {
    let dir = tempfile::tempdir().unwrap();
    let n = 70_000i64;
    let ids: Vec<i64> = (0..n).collect();
    let vals: Vec<i64> = ids.iter().map(|i| i * 3).collect();
    let r_ids: Vec<i64> = ids
        .iter()
        .copied()
        .filter(|i| i % 5 != 0)
        .chain(n..n + 100)
        .collect();
    let r_vals: Vec<i64> = r_ids
        .iter()
        .map(|i| if i % 5 == 1 { i * 3 + 1 } else { i * 3 })
        .collect();
    let left = dir.path().join("l.parquet");
    let right = dir.path().join("r.parquet");
    write_batch(&left, &id_val(&ids, &vals), Some(8192));
    write_batch(&right, &id_val(&r_ids, &r_vals), Some(8192));
    let l = open_source(left.to_str().unwrap()).await.unwrap();
    let r = open_source(right.to_str().unwrap()).await.unwrap();

    let mut keys_by_mode = Vec::new();
    for (force_spill, budget) in [(false, 256), (true, 16)] {
        let out = dir.path().join(format!("dk_{force_spill}.ndjson"));
        let mut o = opts(budget);
        o.force_spill = force_spill;
        o.write_dirty_keys = Some(out.clone());
        let rep = tier2_diff(Some(l.as_ref()), r.as_ref(), &o).await.unwrap();
        assert_eq!(rep.removed, 14_000);
        assert_eq!(rep.modified, 14_000);
        assert_eq!(rep.added, 100);
        assert_eq!(rep.dirty_key_count, Some(28_100));
        let mut lines: Vec<String> = fs::read_to_string(&out)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(lines.len(), 28_100);
        lines.sort();
        keys_by_mode.push(lines);
    }
    assert_eq!(keys_by_mode[0], keys_by_mode[1]);
    assert!(
        keys_by_mode[0]
            .contains(&r#"{"id":1,"change_kind":"modified","changed_columns":["v"]}"#.to_owned())
    );
}

#[tokio::test]
async fn dirty_keys_rejects_keyless_and_bad_extension() {
    let mut o = opts(64);
    o.key_columns.clear();
    o.keyless = true;
    o.write_dirty_keys = Some(PathBuf::from("x.parquet"));
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("t.parquet");
    write_batch(&p, &id_val(&[1], &[1]), None);
    let s = open_source(p.to_str().unwrap()).await.unwrap();
    let err = tier2_diff(Some(s.as_ref()), s.as_ref(), &o)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("--keyless"), "{err}");
    let mut o = opts(64);
    o.write_dirty_keys = Some(dir.path().join("x.csv"));
    let err = tier2_diff(Some(s.as_ref()), s.as_ref(), &o)
        .await
        .unwrap_err();
    assert!(matches!(err, LakeDiffError::InvalidContract(_)), "{err}");
}

#[tokio::test]
async fn duplicate_samples_deterministic_across_in_memory_and_spill_paths() {
    let dir = tempfile::tempdir().unwrap();
    // right: key BIG x4, BIG+1 x3, 0..10 x2, rest unique
    let mut ids: Vec<i64> = (0..60_000).collect();
    ids.extend([BIG, BIG, BIG, BIG, BIG + 1, BIG + 1, BIG + 1]);
    ids.extend(0..10);
    let vals: Vec<i64> = (0..ids.len() as i64).collect();
    let left = dir.path().join("l.parquet");
    let right = dir.path().join("r.parquet");
    write_batch(&left, &id_val(&ids[..60_000], &vals[..60_000]), Some(4096));
    write_batch(&right, &id_val(&ids, &vals), Some(4096));
    let l = open_source(left.to_str().unwrap()).await.unwrap();
    let r = open_source(right.to_str().unwrap()).await.unwrap();
    let mut outputs = Vec::new();
    for (force_spill, budget) in [(false, 256), (true, 16)] {
        let mut o = opts(budget);
        o.force_spill = force_spill;
        o.on_dup = OnDupPolicy::Warn;
        o.duplicate_sample_limit = 3;
        let rep = tier2_diff(Some(l.as_ref()), r.as_ref(), &o).await.unwrap();
        assert_eq!(rep.right_duplicate_pk_count, 3 + 2 + 10);
        let stats = rep.right_duplicate_stats.clone().unwrap();
        assert_eq!(stats.participating_rows, 4 + 3 + 20);
        assert_eq!(stats.distinct_duplicate_keys, 12);
        assert_eq!(rep.left_duplicate_stats.unwrap().duplicate_pk_rows, 0);
        let samples = serde_json::to_string(&rep.right_duplicate_pk_samples).unwrap();
        assert!(samples.starts_with(r#"[{"key":{"id":9007199254740993},"count":4},{"key":{"id":9007199254740994},"count":3},"#), "{samples}");
        assert_eq!(rep.right_duplicate_pk_samples.len(), 3);
        outputs.push(samples);
    }
    assert_eq!(outputs[0], outputs[1]);
}

#[tokio::test]
async fn explicit_file_lists_sort_dedupe_and_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.parquet");
    let b = dir.path().join("b.parquet");
    write_batch(&a, &id_val(&[1, 2], &[1, 2]), None);
    write_batch(&b, &id_val(&[3], &[3]), None);
    write_batch(
        &dir.path().join("orphan.parquet"),
        &id_val(&[9], &[9]),
        None,
    );
    let files = vec![
        b.to_string_lossy().into_owned(),
        a.to_string_lossy().into_owned(),
    ];
    let src = open_source_files("pinned".to_owned(), &files)
        .await
        .unwrap();
    let meta = src.snapshot_meta().await.unwrap();
    assert_eq!(meta.total_files, 2);
    assert_eq!(meta.total_rows, 3);
    assert!(meta.files[0].path.ends_with("a.parquet"));
    let dup = vec![files[0].clone(), files[0].clone()];
    assert!(open_source_files("dup".to_owned(), &dup).await.is_err());
    let missing = vec![
        dir.path()
            .join("nope.parquet")
            .to_string_lossy()
            .into_owned(),
    ];
    assert!(
        open_source_files("missing".to_owned(), &missing)
            .await
            .is_err()
    );
    assert!(open_source_files("empty".to_owned(), &[]).await.is_err());
}

fn suite_opts(cfg: &Path, total_mib: usize) -> SuiteRunOptions {
    let budget = Arc::new(MemoryBudget::new(total_mib * 1024 * 1024));
    SuiteRunOptions::new(cfg.to_path_buf(), budget)
}

fn build_suite_tree(root: &Path) -> (PathBuf, PathBuf) {
    let left = root.join("left");
    let right = root.join("right");
    for (i, name) in ["a", "b", "c", "d", "e"].iter().enumerate() {
        let ids: Vec<i64> = (0..(100 + i as i64 * 10)).collect();
        let lv: Vec<i64> = ids.clone();
        let rv: Vec<i64> = ids
            .iter()
            .map(|x| if i % 2 == 0 && x % 9 == 0 { x + 1 } else { *x })
            .collect();
        write_batch(&left.join(name).join("p.parquet"), &id_val(&ids, &lv), None);
        write_batch(
            &right.join(name).join("p.parquet"),
            &id_val(&ids, &rv),
            None,
        );
    }
    (left, right)
}

#[tokio::test]
async fn suite_jobs_parallel_is_byte_identical_and_declaration_ordered() {
    let dir = tempfile::tempdir().unwrap();
    let (left, right) = build_suite_tree(dir.path());
    let contract = dir.path().join("c.toml");
    fs::write(&contract, "[table]\nrow_count_min = 1000\n").unwrap();
    let cfg_path = dir.path().join("suite.toml");
    let mut body = String::new();
    for name in ["a", "b", "c", "d", "e"] {
        body.push_str(&format!(
            "[[tables]]\nname = \"{name}\"\npath = \"{name}\"\nkey = [\"id\"]\n"
        ));
        if name == "b" {
            body.push_str(&format!("contract = \"{}\"\n", contract.display()));
        }
        body.push('\n');
    }
    body.push_str("[[tables]]\nname = \"gone\"\npath = \"zz\"\nkey = [\"id\"]\n");
    fs::write(&cfg_path, &body).unwrap();
    let cfg = SuiteConfig::from_file(&cfg_path).unwrap();
    let mut rendered = Vec::new();
    for jobs in [1usize, 4, 3] {
        let mut o = suite_opts(&cfg_path, 256);
        o.jobs = jobs;
        o.per_table_memory_limit = Some(64 * 1024 * 1024);
        let rep = run_suite(left.to_str().unwrap(), right.to_str().unwrap(), &cfg, &o)
            .await
            .unwrap();
        let names: Vec<&str> = rep.tables.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "c", "d", "e", "gone"]);
        assert_eq!(rep.tables[5].status, SuiteTableStatus::MissingLeft);
        assert!(
            rep.failures
                .iter()
                .any(|f| f.table == "b" && f.kind == "contract")
        );
        assert_eq!(rep.failures.last().unwrap().kind, "missing");
        for t in &rep.tables[..5] {
            assert_eq!(
                t.diff_report.as_ref().unwrap().memory_limit_resolved_bytes,
                64 * 1024 * 1024
            );
        }
        rendered.push(serde_json::to_string_pretty(&rep).unwrap());
    }
    assert_eq!(rendered[0], rendered[1]);
    assert_eq!(rendered[0], rendered[2]);

    // fail-fast keeps v0.6 semantics: stop after the first non-clean table in declaration order.
    for jobs in [1usize, 4] {
        let mut o = suite_opts(&cfg_path, 256);
        o.jobs = jobs;
        o.fail_fast = true;
        let rep = run_suite(left.to_str().unwrap(), right.to_str().unwrap(), &cfg, &o)
            .await
            .unwrap();
        assert_eq!(rep.tables.len(), 1, "jobs={jobs}");
        assert_eq!(rep.tables[0].name, "a");
    }

    let mut o = suite_opts(&cfg_path, 64);
    o.jobs = 4;
    o.per_table_memory_limit = Some(128 * 1024 * 1024);
    assert!(
        run_suite(left.to_str().unwrap(), right.to_str().unwrap(), &cfg, &o)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn suite_explicit_files_skip_identical_and_snapshot_baseline() {
    let dir = tempfile::tempdir().unwrap();
    let (left, right) = build_suite_tree(dir.path());
    let snap = dir.path().join("a.lkdfsnap");
    let src = open_source(left.join("a").to_str().unwrap()).await.unwrap();
    let mut snap_opts = SnapshotOptions::new(snap.clone(), Arc::new(MemoryBudget::default()));
    snap_opts.key_columns = vec!["id".to_owned()];
    write_snapshot(src.as_ref(), &snap_opts).await.unwrap();
    let shared = left.join("b").join("p.parquet");
    let cfg_path = dir.path().join("suite.toml");
    fs::write(
        &cfg_path,
        format!(
            "[[tables]]\nname = \"snap\"\npath = \"a\"\nkey = [\"id\"]\nleft_snapshot = \"{snap}\"\n\n\
             [[tables]]\nname = \"same\"\nkey = [\"id\"]\nskip_if_same_inputs = true\n\
             left_files = [\"{shared}\"]\nright_files = [\"{shared}\"]\n\n\
             [[tables]]\nname = \"pinned\"\nkey = [\"id\"]\nleft_files = [\"c/p.parquet\"]\nright_files = [\"c/p.parquet\"]\n",
            snap = snap.display(),
            shared = shared.display()
        ),
    )
    .unwrap();
    let cfg = SuiteConfig::from_file(&cfg_path).unwrap();
    let mut o = suite_opts(&cfg_path, 256);
    o.write_dirty_keys_dir = Some(dir.path().join("dk"));
    let rep = run_suite(left.to_str().unwrap(), right.to_str().unwrap(), &cfg, &o)
        .await
        .unwrap();
    let snap_t = &rep.tables[0];
    let diff = snap_t.diff_report.as_ref().unwrap();
    assert_eq!(diff.against_snap.as_deref(), Some(snap.to_str().unwrap()));
    assert_eq!(snap_t.modified, 12);
    assert_eq!(snap_t.dirty_key_count, Some(12));
    assert_eq!(rep.tables[1].status, SuiteTableStatus::SkippedIdentical);
    assert_eq!(rep.tables[1].outcome, ExitOutcome::Clean);
    assert!(rep.tables[1].diff_report.is_none());
    assert_eq!(rep.tables_skipped, 1);
    let pinned = rep.tables[2].diff_report.as_ref().unwrap();
    assert_eq!((pinned.left_files, pinned.right_files), (1, 1));
    assert!(rep.tables[2].left_uri.ends_with("[1 files]"));
}

#[test]
fn suite_config_validation_for_v07_fields() {
    let bad = [
        "[[tables]]\nkey=[\"id\"]\nleft_files=[\"a\"]\nleft_path=\"a\"\nright_path=\"a\"\n",
        "[[tables]]\nkey=[\"id\"]\nleft_files=[\"a\"]\nright_files=[\"a\"]\nright_path=\"a\"\n",
        "[[tables]]\nkey=[\"id\"]\nleft_files=[]\nright_files=[\"a\"]\n",
        "[[tables]]\nkey=[\"id\"]\nleft_files=[\"a\",\"a\"]\nright_files=[\"a\"]\n",
        "[[tables]]\nkey=[\"id\"]\npath=\"a\"\nleft_files=[\"a\"]\n",
        "[[tables]]\npath=\"a\"\nkeyless=true\nleft_snapshot=\"s.snap\"\n",
        "[[tables]]\nkey=[\"id\"]\npath=\"a\"\nleft_sha256=\"not-hex\"\n",
        "[[tables]]\nkey=[\"id\"]\nright_files=[\"a\"]\n",
    ];
    for cfg in bad {
        assert!(
            SuiteConfig::from_toml_str(cfg).is_err(),
            "should reject:\n{cfg}"
        );
    }
    let good = [
        "[[tables]]\nkey=[\"id\"]\nleft_files=[\"a\"]\nright_files=[\"b\"]\n",
        "[[tables]]\nkey=[\"id\"]\npath=\"a\"\nleft_snapshot=\"a.snap\"\n",
        "[[tables]]\nkey=[\"id\"]\nleft_snapshot=\"a.snap\"\nright_files=[\"x\"]\n",
        "[[tables]]\nright_files=[\"x\"]\ncontract=\"c.toml\"\n",
        "[defaults]\nskip_if_same_inputs=true\ncheck_skipped=true\nwrite_dirty_keys=false\n[[tables]]\nkey=[\"id\"]\npath=\"a\"\nleft_sha256=\"ABCDEF\"\nright_sha256=\"abcdef\"\n",
    ];
    for cfg in good {
        SuiteConfig::from_toml_str(cfg).unwrap_or_else(|e| panic!("should accept:\n{cfg}\n{e}"));
    }
}

#[tokio::test]
async fn suite_jobs_give_each_table_its_own_budget() {
    // 4 tables x 150k rows: each fits the in-memory probe of a 16 MiB per-table budget on its own,
    // but four tables drawing from ONE shared 16 MiB pool would be forced to spill.
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("left");
    let right = dir.path().join("right");
    let ids: Vec<i64> = (0..150_000).collect();
    let rv: Vec<i64> = ids
        .iter()
        .map(|x| if x % 1000 == 0 { x + 1 } else { *x })
        .collect();
    let mut body = String::new();
    for name in ["a", "b", "c", "d"] {
        write_batch(
            &left.join(name).join("p.parquet"),
            &id_val(&ids, &ids),
            Some(16_384),
        );
        write_batch(
            &right.join(name).join("p.parquet"),
            &id_val(&ids, &rv),
            Some(16_384),
        );
        body.push_str(&format!("[[tables]]\nname = \"{name}\"\npath = \"{name}\"\nkey = [\"id\"]\nmax_diff = \"100%\"\n\n"));
    }
    let cfg_path = dir.path().join("suite.toml");
    fs::write(&cfg_path, &body).unwrap();
    let cfg = SuiteConfig::from_file(&cfg_path).unwrap();
    let mut rendered = Vec::new();
    for jobs in [1usize, 4] {
        let mut o = suite_opts(&cfg_path, 64);
        o.jobs = jobs;
        o.per_table_memory_limit = Some(16 * 1024 * 1024);
        let rep = run_suite(left.to_str().unwrap(), right.to_str().unwrap(), &cfg, &o)
            .await
            .unwrap();
        for t in &rep.tables {
            let d = t.diff_report.as_ref().unwrap();
            assert_eq!(d.modified, 150, "jobs={jobs}");
            assert!(!d.spill_triggered, "jobs={jobs} table {} spilled", t.name);
        }
        rendered.push(serde_json::to_string(&rep).unwrap());
    }
    assert_eq!(rendered[0], rendered[1]);
}

#[tokio::test]
async fn duplicate_samples_keep_key_values_when_duplicates_match_exactly() {
    // Duplicate rows identical on BOTH sides are consumed as exact matches by the in-memory
    // probe-skip path; samples must still carry key values and match the spill path.
    let dir = tempfile::tempdir().unwrap();
    let mut ids: Vec<i64> = (0..5_000).collect();
    ids.extend([BIG, BIG, BIG, 7_000_000, 7_000_000]);
    let vals: Vec<i64> = ids.iter().map(|i| i % 97).collect();
    let left = dir.path().join("l.parquet");
    let right = dir.path().join("r.parquet");
    write_batch(&left, &id_val(&ids, &vals), Some(1024));
    write_batch(&right, &id_val(&ids, &vals), Some(1024));
    let l = open_source(left.to_str().unwrap()).await.unwrap();
    let r = open_source(right.to_str().unwrap()).await.unwrap();
    let mut rendered = Vec::new();
    for (force_spill, budget) in [(false, 256), (true, 16)] {
        let mut o = opts(budget);
        o.force_spill = force_spill;
        o.on_dup = OnDupPolicy::Match;
        o.disable_content_pruning = true;
        let rep = tier2_diff(Some(l.as_ref()), r.as_ref(), &o).await.unwrap();
        for side in [
            &rep.left_duplicate_pk_samples,
            &rep.right_duplicate_pk_samples,
        ] {
            let json = serde_json::to_string(side).unwrap();
            assert_eq!(
                json,
                format!(
                    r#"[{{"key":{{"id":{BIG}}},"count":3}},{{"key":{{"id":7000000}},"count":2}}]"#
                ),
                "force_spill={force_spill}"
            );
        }
        rendered.push(serde_json::to_string(&rep.right_duplicate_stats).unwrap());
    }
    assert_eq!(rendered[0], rendered[1]);
}
