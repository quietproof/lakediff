//! Identical inputs and flags must give identical `lakediff diff` output, however the spilled
//! merge happens to schedule its buckets across workers.
#![allow(clippy::unwrap_used)]

use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use lakediff_core::MemoryBudget;
use lakediff_engine::report::{DiffReport, OnDupPolicy};
use lakediff_engine::{DiffOptions, tier2_diff};
use lakediff_source::open_source;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

const ROWS: i64 = 200_000;
const RUNS: usize = 5;

fn write_side(path: &Path, ids: &[i64], right: bool) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("amount", DataType::Float64, false),
        Field::new("status", DataType::Utf8, false),
    ]));
    // A third of the shared keys change `amount` by a value whose magnitude varies widely, so a
    // different summation order changes the float sums; every fifth key also changes `status`.
    let amount: Vec<f64> = ids
        .iter()
        .map(|&i| {
            let base = (i as f64) * 0.37 + 1e9 * ((i % 7) as f64);
            if right && i % 3 == 0 {
                base + (i as f64).sqrt() * 1.0e-3 + 1e7 * ((i % 11) as f64)
            } else {
                base
            }
        })
        .collect();
    let status: Vec<String> = ids
        .iter()
        .map(|&i| {
            let s = i % 4 + i64::from(right && i % 5 == 0);
            format!("s{s}")
        })
        .collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(Float64Array::from(amount)),
            Arc::new(StringArray::from(status)),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(16_384))
        .build();
    let mut w =
        ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), Some(props)).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

/// Left holds keys `[0, ROWS)` minus every 13th, right holds `[0, ROWS)` minus every 17th plus
/// `ROWS..ROWS+5000`: thousands of added, removed and modified rows, far beyond the sample limits.
/// With `dups`, key 1 has 4 copies on the left and key 2 has 300 on the right.
fn write_fixture(dir: &Path, dups: bool) -> (String, String) {
    let mut left_ids: Vec<i64> = (0..ROWS).filter(|i| i % 13 != 0).collect();
    let mut right_ids: Vec<i64> = (0..ROWS + 5_000).filter(|i| i % 17 != 0).collect();
    if dups {
        left_ids.extend([1, 1, 1]);
        right_ids.extend([2; 299]);
    }
    let left = dir.join("left.parquet");
    let right = dir.join("right.parquet");
    write_side(&left, &left_ids, false);
    write_side(&right, &right_ids, true);
    (
        left.to_str().unwrap().to_owned(),
        right.to_str().unwrap().to_owned(),
    )
}

/// `force_spill` at 512 MiB takes the parallel bucket pool with several workers; at 128 MiB
/// with at most two.
fn opts(memory_mib: usize, force_spill: bool) -> DiffOptions {
    let mut o = DiffOptions::with_budget(Arc::new(MemoryBudget::new(memory_mib * 1024 * 1024)));
    o.key_columns = vec!["id".to_owned()];
    o.force_spill = force_spill;
    o
}

/// The in-memory run, then `RUNS` spilled multi-worker runs, then a spilled run at a smaller
/// memory limit.
fn configs() -> Vec<(usize, bool)> {
    let mut configs = vec![(512, false)];
    configs.extend(std::iter::repeat_n((512, true), RUNS));
    configs.push((128, true));
    configs
}

async fn run(left: &str, right: &str, o: &DiffOptions) -> DiffReport {
    let l = open_source(left).await.unwrap();
    let r = open_source(right).await.unwrap();
    let rep = tier2_diff(Some(l.as_ref()), r.as_ref(), o).await.unwrap();
    assert_eq!(rep.spill_triggered, o.force_spill);
    rep
}

/// The report minus the fields that describe how the diff ran (memory limit, spill path).
fn findings(rep: &DiffReport) -> String {
    let mut v = serde_json::to_value(rep).unwrap();
    let obj = v.as_object_mut().unwrap();
    for field in [
        "memory_limit_resolved_bytes",
        "memory_limit_source",
        "spill_triggered",
        "l2_spill_triggered",
    ] {
        assert!(obj.remove(field).is_some(), "{field}");
    }
    v.to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn spilled_diff_report_is_identical_across_runs_and_matches_in_memory() {
    let dir = tempfile::tempdir().unwrap();
    let (left, right) = write_fixture(dir.path(), false);

    let mut reports = Vec::new();
    for (memory_mib, force_spill) in configs() {
        reports.push(run(&left, &right, &opts(memory_mib, force_spill)).await);
    }
    let in_memory = &reports[0];
    assert!(in_memory.modified > 4096, "attribution must be sampled");
    assert!(in_memory.added > 20 && in_memory.removed > 20);
    assert!(!in_memory.samples.is_empty() && !in_memory.transition_matrix.is_empty());

    let spilled = serde_json::to_string(&reports[1]).unwrap();
    for (i, rep) in reports.iter().enumerate().skip(1).take(RUNS) {
        assert_eq!(
            serde_json::to_string(rep).unwrap(),
            spilled,
            "spilled run {i}"
        );
    }
    for (i, rep) in reports.iter().enumerate() {
        assert_eq!(findings(rep), findings(in_memory), "run {i} vs in-memory");
    }
}

/// Export files and report findings must be byte-identical across `configs()`.
async fn assert_exports_identical(dups: bool, tweak: fn(&mut DiffOptions)) {
    let dir = tempfile::tempdir().unwrap();
    let (left, right) = write_fixture(dir.path(), dups);
    let out = dir.path().join("out");
    fs::create_dir_all(&out).unwrap();
    let outputs = ["dirty.ndjson", "diff.parquet", "triage.ndjson"];

    let mut first: Option<Vec<Vec<u8>>> = None;
    for (i, (memory_mib, force_spill)) in configs().into_iter().enumerate() {
        let mut o = opts(memory_mib, force_spill);
        o.write_dirty_keys = Some(out.join(outputs[0]));
        o.write_diff = Some(out.join(outputs[1]));
        o.write_triage_pack = Some(out.join(outputs[2]));
        tweak(&mut o);
        let rep = run(&left, &right, &o).await;
        assert!(rep.dirty_key_count.unwrap_or(0) > 10_000);
        assert!(rep.triage_pack_rows > 0);
        assert_eq!(rep.duplicate_pk_count > 0, dups);
        assert_eq!(rep.within_tolerance_rows > 0, o.float_abs_tol.is_some());
        let mut this: Vec<Vec<u8>> = outputs
            .iter()
            .map(|name| fs::read(out.join(name)).unwrap())
            .collect();
        this.push(findings(&rep).into_bytes());
        let first = first.get_or_insert_with(|| this.clone());
        for (name, (a, b)) in outputs
            .iter()
            .chain(&["report"])
            .zip(first.iter().zip(&this))
        {
            assert!(a == b, "{name} of run {i} differs from the in-memory run");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn spilled_exports_are_byte_identical_across_runs_and_memory_limits() {
    assert_exports_identical(false, |_| {}).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn spilled_tolerance_exports_with_duplicate_keys_are_byte_identical() {
    assert_exports_identical(true, |o| {
        o.on_dup = OnDupPolicy::Warn;
        // Every 11th modified key moves `amount` by under 1.0: within tolerance.
        o.float_abs_tol = Some(1.0);
    })
    .await;
}
