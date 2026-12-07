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
    // The exact key set, derived from the generator rule (not from lakediff): every id appears
    // once with the right kind, so a substituted or duplicated key cannot hide behind the count.
    let mut expected: Vec<(i64, String, Option<Vec<String>>)> = (0..n)
        .filter_map(|i| match i % 5 {
            0 => Some((i, "removed".to_owned(), None)),
            1 => Some((i, "modified".to_owned(), Some(vec!["v".to_owned()]))),
            _ => None,
        })
        .chain((n..n + 100).map(|i| (i, "added".to_owned(), None)))
        .collect();
    expected.sort();
    let mut got: Vec<(i64, String, Option<Vec<String>>)> = keys_by_mode[0]
        .iter()
        .map(|line| {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            let cols = v["changed_columns"].as_array().map(|a| {
                a.iter()
                    .map(|c| c.as_str().unwrap().to_owned())
                    .collect::<Vec<_>>()
            });
            (
                v["id"].as_i64().unwrap(),
                v["change_kind"].as_str().unwrap().to_owned(),
                cols,
            )
        })
        .collect();
    got.sort();
    assert!(
        got == expected,
        "dirty-key set differs from the generator rule"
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
            body.push_str(&format!("contract = '{}'\n", contract.display()));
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
            "[[tables]]\nname = \"snap\"\npath = \"a\"\nkey = [\"id\"]\nleft_snapshot = '{snap}'\n\n\
             [[tables]]\nname = \"same\"\nkey = [\"id\"]\nskip_if_same_inputs = true\n\
             left_files = ['{shared}']\nright_files = ['{shared}']\n\n\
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

#[tokio::test]
async fn skip_if_same_inputs_never_hides_a_duplicate_file_entry() {
    let dir = tempfile::tempdir().unwrap();
    let (left, right) = build_suite_tree(dir.path());
    let shared = left.join("b").join("p.parquet");
    let cfg_path = dir.path().join("suite.toml");
    fs::write(
        &cfg_path,
        format!(
            "[[tables]]\nname = \"dup\"\nkey = [\"id\"]\nskip_if_same_inputs = true\n\
             left_files = ['{shared}', '{dot}']\nright_files = ['{shared}']\n",
            shared = shared.display(),
            dot = left.join("b").join(".").join("p.parquet").display(),
        ),
    )
    .unwrap();
    let cfg = SuiteConfig::from_file(&cfg_path).unwrap();
    let rep = run_suite(
        left.to_str().unwrap(),
        right.to_str().unwrap(),
        &cfg,
        &suite_opts(&cfg_path, 256),
    )
    .await
    .unwrap();
    let t = &rep.tables[0];
    assert_eq!(t.status, SuiteTableStatus::Error, "{t:?}");
    assert!(
        t.error.as_deref().unwrap_or("").contains("more than once"),
        "{:?}",
        t.error
    );
    assert_eq!(rep.tables_skipped, 0);
}

fn id_note(ids: &[i64], notes: &[&str], dictionary: bool) -> RecordBatch {
    let note: Arc<dyn Array> = if dictionary {
        Arc::new(
            notes
                .iter()
                .copied()
                .collect::<arrow_array::DictionaryArray<arrow_array::types::Int32Type>>(),
        )
    } else {
        Arc::new(StringArray::from(notes.to_vec()))
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("note", note.data_type().clone(), false),
    ]));
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(ids.to_vec())), note]).unwrap()
}

#[tokio::test]
async fn directory_mixing_dictionary_and_plain_strings_reads_as_one_table() {
    use lakediff_engine::multiset_hash::{HashOptions, hash_dataset};

    let dir = tempfile::tempdir().unwrap();
    let mixed = dir.path().join("mixed");
    let plain = dir.path().join("plain");
    write_batch(
        &mixed.join("part-0.parquet"),
        &id_note(&[1, 2, 3], &["a", "b", "a"], true),
        None,
    );
    write_batch(
        &mixed.join("part-1.parquet"),
        &id_note(&[4, 5], &["c", "z"], false),
        None,
    );
    write_batch(
        &plain.join("part-0.parquet"),
        &id_note(&[1, 2, 3], &["a", "b", "a"], false),
        None,
    );
    write_batch(
        &plain.join("part-1.parquet"),
        &id_note(&[4, 5], &["c", "d"], false),
        None,
    );

    let hash = |p: PathBuf| async move {
        let src = open_source(p.to_str().unwrap()).await.unwrap();
        let o = HashOptions {
            budget: Arc::new(MemoryBudget::default()),
            ignore_columns: Vec::new(),
            select_columns: vec!["note".to_owned()],
        };
        hash_dataset(src.as_ref(), &o).await.unwrap()
    };
    let (h_mixed, h_plain) = (hash(mixed.clone()).await, hash(plain.clone()).await);
    assert_eq!(h_mixed.row_count, 5);
    assert_eq!(h_mixed.schema_digest, h_plain.schema_digest);
    assert_ne!(
        h_mixed.digest_blake3, h_plain.digest_blake3,
        "`z` vs `d` must change the digest"
    );

    let out = dir.path().join("dk.ndjson");
    let mut o = opts(64);
    o.key_columns = vec!["note".to_owned(), "id".to_owned()];
    o.write_dirty_keys = Some(out.clone());
    let l = open_source(plain.to_str().unwrap()).await.unwrap();
    let r = open_source(mixed.to_str().unwrap()).await.unwrap();
    let rep = tier2_diff(Some(l.as_ref()), r.as_ref(), &o).await.unwrap();
    assert_eq!((rep.added, rep.removed, rep.modified), (1, 1, 0));
    let mut lines: Vec<String> = fs::read_to_string(&out)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    lines.sort();
    assert_eq!(lines.len(), 2);
    assert!(
        lines[0].contains(r#""note":"d""#) && lines[0].contains("removed"),
        "{lines:?}"
    );
    assert!(
        lines[1].contains(r#""note":"z""#) && lines[1].contains("added"),
        "{lines:?}"
    );
}

fn dir_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .map(|rd| {
            rd.map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

#[tokio::test]
async fn diff_outputs_pointing_at_inputs_are_refused_and_inputs_survive() {
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("l.parquet");
    let right = dir.path().join("right");
    write_batch(&left, &id_val(&[1, 2, 3], &[1, 2, 3]), None);
    write_batch(
        &right.join("part-0.parquet"),
        &id_val(&[1, 2], &[1, 9]),
        None,
    );
    write_batch(&right.join("part-1.parquet"), &id_val(&[4], &[4]), None);
    let snapshot = |p: &Path| fs::read(p).unwrap();
    let before = (
        snapshot(&left),
        snapshot(&right.join("part-0.parquet")),
        snapshot(&right.join("part-1.parquet")),
    );
    for target in [
        left.clone(),
        right.join("part-1.parquet"),
        right.join("new.parquet"),
    ] {
        for dirty in [true, false] {
            let mut o = opts(64);
            if dirty {
                o.write_dirty_keys = Some(target.clone());
            } else {
                o.write_diff = Some(target.clone());
            }
            let l = open_source(left.to_str().unwrap()).await.unwrap();
            let r = open_source(right.to_str().unwrap()).await.unwrap();
            let err = tier2_diff(Some(l.as_ref()), r.as_ref(), &o)
                .await
                .expect_err("an output over or inside an input must be refused");
            assert!(
                matches!(&err, LakeDiffError::InvalidContract(m) if m.contains("input")),
                "{target:?} dirty={dirty}: {err:?}"
            );
        }
    }
    let after = (
        snapshot(&left),
        snapshot(&right.join("part-0.parquet")),
        snapshot(&right.join("part-1.parquet")),
    );
    assert!(before == after, "input bytes changed");
    assert_eq!(dir_names(&right), vec!["part-0.parquet", "part-1.parquet"]);
}

#[tokio::test]
async fn suite_refuses_an_output_dir_that_would_overwrite_another_tables_input() {
    let dir = tempfile::tempdir().unwrap();
    let (left, right) = build_suite_tree(dir.path());
    write_batch(&right.join("t.parquet"), &id_val(&[1], &[1]), None);
    write_batch(&left.join("t.parquet"), &id_val(&[1], &[1]), None);
    let before = fs::read(right.join("t.parquet")).unwrap();
    let cfg_path = dir.path().join("suite.toml");
    fs::write(
        &cfg_path,
        "[[tables]]\nname = \"t\"\npath = \"a\"\nkey = [\"id\"]\n\n\
         [[tables]]\nname = \"single\"\npath = \"t.parquet\"\nkey = [\"id\"]\n",
    )
    .unwrap();
    let cfg = SuiteConfig::from_file(&cfg_path).unwrap();
    let mut o = suite_opts(&cfg_path, 256);
    o.write_diff_dir = Some(right.clone());
    let err = run_suite(left.to_str().unwrap(), right.to_str().unwrap(), &cfg, &o)
        .await
        .expect_err("diff output right/t.parquet is table `single`'s input");
    assert!(matches!(err, LakeDiffError::InvalidContract(_)), "{err:?}");
    assert_eq!(fs::read(right.join("t.parquet")).unwrap(), before);
}

#[tokio::test]
async fn suite_output_files_always_match_the_report() {
    let dir = tempfile::tempdir().unwrap();
    let (left, right) = build_suite_tree(dir.path());
    // `dup` errors (duplicate keys under the default on_dup = error).
    write_batch(
        &left.join("dup").join("p.parquet"),
        &id_val(&[1, 1], &[1, 2]),
        None,
    );
    write_batch(
        &right.join("dup").join("p.parquet"),
        &id_val(&[1, 1], &[1, 2]),
        None,
    );
    let cfg_path = dir.path().join("suite.toml");
    let tables = |names: &[(&str, &str)]| {
        names
            .iter()
            .map(|(name, path)| {
                format!("[[tables]]\nname = \"{name}\"\npath = \"{path}\"\nkey = [\"id\"]\nmax_diff = \"100%\"\n\n")
            })
            .collect::<String>()
    };
    let out_diff = dir.path().join("diffs");
    let out_keys = dir.path().join("keys");
    let run = |fail_fast: bool, jobs: usize, body: String| {
        let (cfg_path, left, right, out_diff, out_keys) = (
            cfg_path.clone(),
            left.clone(),
            right.clone(),
            out_diff.clone(),
            out_keys.clone(),
        );
        async move {
            fs::write(&cfg_path, body).unwrap();
            let cfg = SuiteConfig::from_file(&cfg_path).unwrap();
            let mut o = suite_opts(&cfg_path, 256);
            o.write_diff_dir = Some(out_diff);
            o.write_dirty_keys_dir = Some(out_keys);
            o.fail_fast = fail_fast;
            o.jobs = jobs;
            run_suite(left.to_str().unwrap(), right.to_str().unwrap(), &cfg, &o)
                .await
                .unwrap()
        }
    };
    let full = tables(&[("clean", "b"), ("dup", "dup"), ("x", "a"), ("y", "c")]);
    for jobs in [1usize, 4] {
        let first = run(false, jobs, full.clone()).await;
        assert_eq!(first.tables.len(), 4);
        assert_eq!(
            dir_names(&out_diff),
            vec!["clean.parquet", "x.parquet", "y.parquet"]
        );
        let cut = run(true, jobs, full.clone()).await;
        let reported: Vec<&str> = cut.tables.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(reported, vec!["clean", "dup"], "jobs={jobs}");
        assert_eq!(dir_names(&out_diff), vec!["clean.parquet"], "jobs={jobs}");
        assert_eq!(
            dir_names(&out_keys),
            vec!["clean.dirty_keys.parquet"],
            "jobs={jobs}"
        );
    }
    // A table that is skipped as identical keeps no diff file from an earlier run.
    let first = run(false, 1, tables(&[("x", "a")])).await;
    assert_eq!(first.tables[0].modified, 12);
    let shared = right.join("a").join("p.parquet");
    let skipped = run(
        false,
        1,
        format!(
            "[[tables]]\nname = \"x\"\nkey = [\"id\"]\nskip_if_same_inputs = true\n\
             left_files = ['{p}']\nright_files = ['{p}']\n",
            p = shared.display()
        ),
    )
    .await;
    assert_eq!(skipped.tables[0].status, SuiteTableStatus::SkippedIdentical);
    assert!(
        out_diff.join("clean.parquet").exists(),
        "files of other tables are left alone"
    );
    assert!(!out_diff.join("x.parquet").exists());
    assert!(!out_keys.join("x.dirty_keys.parquet").exists());
}

#[tokio::test]
async fn skip_if_same_inputs_does_not_equate_a_hive_directory_with_its_file_list() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("orders");
    let file = data.join("region=eu").join("p.parquet");
    write_batch(&file, &id_val(&[1, 2], &[1, 2]), None);
    let cfg_path = dir.path().join("suite.toml");
    fs::write(
        &cfg_path,
        format!(
            "[[tables]]\nname = \"orders\"\nleft_path = \"orders\"\nkey = [\"id\"]\nskip_if_same_inputs = true\n\
             right_files = ['{}']\n",
            file.display()
        ),
    )
    .unwrap();
    let cfg = SuiteConfig::from_file(&cfg_path).unwrap();
    let root = dir.path().to_str().unwrap();
    let rep = run_suite(root, root, &cfg, &suite_opts(&cfg_path, 256))
        .await
        .unwrap();
    assert_ne!(
        rep.tables[0].status,
        SuiteTableStatus::SkippedIdentical,
        "the directory adds a `region` column the file list lacks"
    );
}

#[tokio::test]
async fn dirty_keys_respect_float_tolerance_per_column() {
    use arrow_array::Float64Array;
    let dir = tempfile::tempdir().unwrap();
    let mk = |f: Vec<f64>, s: Vec<&str>| {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("f", DataType::Float64, false),
            Field::new("s", DataType::Utf8, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(Float64Array::from(f)),
                Arc::new(StringArray::from(s)),
            ],
        )
        .unwrap()
    };
    let left = dir.path().join("l.parquet");
    let right = dir.path().join("r.parquet");
    write_batch(
        &left,
        &mk(vec![1.0, 1.0, 1.0, 1.0], vec!["a", "a", "a", "a"]),
        None,
    );
    // id 1: float drift inside tolerance; id 2: float change beyond it; id 3: text change only;
    // id 4: drift inside tolerance plus a text change.
    write_batch(
        &right,
        &mk(
            vec![1.000_000_1, 2.0, 1.0, 1.000_000_1],
            vec!["a", "a", "b", "b"],
        ),
        None,
    );
    let out = dir.path().join("nested").join("deeper").join("dk.ndjson");
    let mut o = opts(64);
    o.float_abs_tol = Some(1e-3);
    o.write_dirty_keys = Some(out.clone());
    let l = open_source(left.to_str().unwrap()).await.unwrap();
    let r = open_source(right.to_str().unwrap()).await.unwrap();
    let rep = tier2_diff(Some(l.as_ref()), r.as_ref(), &o).await.unwrap();
    assert_eq!(rep.modified, 3, "id 1 is within tolerance");
    let mut rows: Vec<(i64, Vec<String>)> = fs::read_to_string(&out)
        .unwrap()
        .lines()
        .map(|line| {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(v["change_kind"], "modified", "{line}");
            let cols = v["changed_columns"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_str().unwrap().to_owned())
                .collect();
            (v["id"].as_i64().unwrap(), cols)
        })
        .collect();
    rows.sort();
    assert_eq!(
        rows,
        vec![
            (2, vec!["f".to_owned()]),
            (3, vec!["s".to_owned()]),
            (4, vec!["s".to_owned()]),
        ]
    );
}

#[tokio::test]
async fn duplicate_stats_are_per_side_and_identical_across_spill() {
    let dir = tempfile::tempdir().unwrap();
    let mut l_ids: Vec<i64> = (0..40_000).collect();
    l_ids.extend([5, 5]); // key 5 x3 on the left only
    let mut r_ids: Vec<i64> = (0..40_000).collect();
    r_ids.extend([7, 7, 7, 9]); // key 7 x4 and key 9 x2 on the right only
    let left = dir.path().join("l.parquet");
    let right = dir.path().join("r.parquet");
    let vals = |n: usize| (0..n as i64).collect::<Vec<_>>();
    write_batch(&left, &id_val(&l_ids, &vals(l_ids.len())), Some(4096));
    write_batch(&right, &id_val(&r_ids, &vals(r_ids.len())), Some(4096));
    let l = open_source(left.to_str().unwrap()).await.unwrap();
    let r = open_source(right.to_str().unwrap()).await.unwrap();
    let mut rendered = Vec::new();
    // In-memory, single-worker spill, and multi-worker spill (per-worker accumulators merged).
    for (force_spill, budget) in [(false, 256), (true, 16), (true, 512)] {
        let mut o = opts(budget);
        o.force_spill = force_spill;
        o.on_dup = OnDupPolicy::Warn;
        let rep = tier2_diff(Some(l.as_ref()), r.as_ref(), &o).await.unwrap();
        let ls = rep.left_duplicate_stats.clone().unwrap();
        let rs = rep.right_duplicate_stats.clone().unwrap();
        assert_eq!(
            (
                ls.total_rows,
                ls.duplicate_pk_rows,
                ls.participating_rows,
                ls.distinct_duplicate_keys
            ),
            (40_002, 2, 3, 1),
            "spill={force_spill}"
        );
        assert_eq!(
            (
                rs.total_rows,
                rs.duplicate_pk_rows,
                rs.participating_rows,
                rs.distinct_duplicate_keys
            ),
            (40_004, 4, 6, 2),
            "spill={force_spill}"
        );
        assert!((ls.observed_pct - 2.0 / 40_002.0 * 100.0).abs() < 1e-12);
        assert!((rs.observed_pct - 4.0 / 40_004.0 * 100.0).abs() < 1e-12);
        assert_eq!(rep.left_duplicate_pk_count, 2);
        assert_eq!(rep.right_duplicate_pk_count, 4);
        rendered.push(
            serde_json::to_string(&(
                &ls,
                &rs,
                &rep.left_duplicate_pk_samples,
                &rep.right_duplicate_pk_samples,
            ))
            .unwrap(),
        );
    }
    assert!(rendered.windows(2).all(|w| w[0] == w[1]));
}

#[tokio::test]
async fn suite_masks_redacted_columns_in_diff_samples_and_keeps_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let mk = |secret: &[&str], plain: &[i64]| {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("secret", DataType::Utf8, false),
            Field::new("plain", DataType::Int64, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(secret.to_vec())),
                Arc::new(Int64Array::from(plain.to_vec())),
            ],
        )
        .unwrap()
    };
    let (left, right) = (dir.path().join("left"), dir.path().join("right"));
    write_batch(
        &left.join("t").join("p.parquet"),
        &mk(&["s3cr3t-old", "same"], &[10, 20]),
        None,
    );
    write_batch(
        &right.join("t").join("p.parquet"),
        &mk(&["s3cr3t-new", "same"], &[11, 20]),
        None,
    );
    let contract = dir.path().join("c.toml");
    fs::write(&contract, "[columns.secret]\nredact_samples = true\n").unwrap();
    let cfg_path = dir.path().join("suite.toml");
    fs::write(
        &cfg_path,
        format!(
            "[[tables]]\nname = \"t\"\npath = \"t\"\nkey = [\"id\"]\ncontract = '{}'\n",
            contract.display()
        ),
    )
    .unwrap();
    let cfg = SuiteConfig::from_file(&cfg_path).unwrap();
    let rep = run_suite(
        left.to_str().unwrap(),
        right.to_str().unwrap(),
        &cfg,
        &suite_opts(&cfg_path, 256),
    )
    .await
    .unwrap();
    let json = serde_json::to_string(&rep).unwrap();
    assert!(!json.contains("s3cr3t"), "redacted values leaked: {json}");
    let diff = rep.tables[0].diff_report.as_ref().unwrap();
    let sample = diff.samples.iter().find(|s| s.key == "1").unwrap();
    assert_eq!(
        sample.changed_columns.get("secret"),
        Some(&("<redacted>".to_owned(), "<redacted>".to_owned()))
    );
    // Positive control: unredacted columns keep their real values.
    assert_eq!(
        sample.changed_columns.get("plain"),
        Some(&("10".to_owned(), "11".to_owned()))
    );
}

#[tokio::test]
async fn suite_refuses_an_output_dir_inside_an_input_without_creating_anything() {
    let dir = tempfile::tempdir().unwrap();
    let (left, right) = build_suite_tree(dir.path());
    let cfg_path = dir.path().join("suite.toml");
    fs::write(
        &cfg_path,
        "[[tables]]\nname = \"a\"\npath = \"a\"\nkey = [\"id\"]\n",
    )
    .unwrap();
    let cfg = SuiteConfig::from_file(&cfg_path).unwrap();
    let before = dir_names(&right.join("a"));
    let mut o = suite_opts(&cfg_path, 256);
    // `nosuch/..` resolves to the table's own input directory.
    o.write_diff_dir = Some(right.join("a").join("nosuch").join(".."));
    let err = run_suite(left.to_str().unwrap(), right.to_str().unwrap(), &cfg, &o)
        .await
        .expect_err("output dir is the table's input directory");
    assert!(matches!(err, LakeDiffError::InvalidContract(_)), "{err:?}");
    assert_eq!(
        dir_names(&right.join("a")),
        before,
        "nothing created inside the input"
    );
}

#[tokio::test]
async fn check_and_diff_report_bit_identical_duplicate_pct() {
    // 1 excess row of 3: (1/3)*100 and 1*100/3 differ in the last bit; both sides must agree.
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("l.parquet");
    let right = dir.path().join("r.parquet");
    write_batch(&left, &id_val(&[1, 2, 3], &[1, 2, 3]), None);
    write_batch(&right, &id_val(&[1, 1, 3], &[1, 2, 3]), None);
    let mut o = opts(64);
    o.on_dup = OnDupPolicy::Warn;
    let l = open_source(left.to_str().unwrap()).await.unwrap();
    let r = open_source(right.to_str().unwrap()).await.unwrap();
    let diff_pct = tier2_diff(Some(l.as_ref()), r.as_ref(), &o)
        .await
        .unwrap()
        .right_duplicate_stats
        .unwrap()
        .observed_pct;
    let contract = dir.path().join("c.toml");
    fs::write(
        &contract,
        "[table]\nprimary_key = [\"id\"]\nmax_duplicate_key_pct = 50.0\n",
    )
    .unwrap();
    let rep = lakediff_engine::check(
        r.as_ref(),
        &lakediff_engine::CheckOptions {
            contract_path: Some(contract),
            contract_object: None,
            baseline: None,
            save_profile: None,
            budget: Arc::new(MemoryBudget::default()),
            vector_columns: Vec::new(),
            as_of: None,
            precomputed_duplicates: None,
        },
    )
    .await
    .unwrap();
    let check_pct = rep
        .rules
        .iter()
        .find_map(|x| x.duplicate_stats.as_ref())
        .unwrap()
        .observed_pct;
    assert_eq!(
        check_pct.to_bits(),
        diff_pct.to_bits(),
        "{check_pct} vs {diff_pct}"
    );
}
