//! Identical inputs and flags must give identical `lakediff diff` output, however the spilled
//! merge happens to schedule its buckets across workers.
#![allow(clippy::unwrap_used)]

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::{Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use lakediff_core::MemoryBudget;
use lakediff_engine::report::DiffReport;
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
fn write_fixture(dir: &Path) -> (String, String) {
    let left_ids: Vec<i64> = (0..ROWS).filter(|i| i % 13 != 0).collect();
    let right_ids: Vec<i64> = (0..ROWS + 5_000).filter(|i| i % 17 != 0).collect();
    let left = dir.join("left.parquet");
    let right = dir.join("right.parquet");
    write_side(&left, &left_ids, false);
    write_side(&right, &right_ids, true);
    (
        left.to_str().unwrap().to_owned(),
        right.to_str().unwrap().to_owned(),
    )
}

fn opts(force_spill: bool) -> DiffOptions {
    // 512 MiB with `force_spill` takes the parallel bucket pool with several workers.
    let mut o = DiffOptions::with_budget(Arc::new(MemoryBudget::new(512 * 1024 * 1024)));
    o.key_columns = vec!["id".to_owned()];
    o.force_spill = force_spill;
    o
}

async fn run(left: &str, right: &str, o: &DiffOptions) -> DiffReport {
    let l = open_source(left).await.unwrap();
    let r = open_source(right).await.unwrap();
    tier2_diff(Some(l.as_ref()), r.as_ref(), o).await.unwrap()
}

fn sampled_view(rep: &DiffReport) -> String {
    serde_json::to_string(&(
        &rep.samples,
        &rep.column_attribution_details,
        &rep.transition_matrix,
    ))
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn spilled_diff_report_is_identical_across_runs_and_matches_in_memory() {
    let dir = tempfile::tempdir().unwrap();
    let (left, right) = write_fixture(dir.path());

    let in_memory = run(&left, &right, &opts(false)).await;
    assert!(!in_memory.spill_triggered);
    assert!(in_memory.modified > 4096, "attribution must be sampled");
    assert!(in_memory.added > 20 && in_memory.removed > 20);

    let mut reports = Vec::new();
    for _ in 0..RUNS {
        let rep = run(&left, &right, &opts(true)).await;
        assert!(rep.spill_triggered);
        reports.push(rep);
    }
    let first = serde_json::to_string(&reports[0]).unwrap();
    for (i, rep) in reports.iter().enumerate() {
        assert_eq!(
            serde_json::to_string(rep).unwrap(),
            first,
            "spilled run {i}"
        );
    }
    assert_eq!(
        (in_memory.added, in_memory.removed, in_memory.modified),
        (reports[0].added, reports[0].removed, reports[0].modified)
    );
    assert_eq!(sampled_view(&reports[0]), sampled_view(&in_memory));
}
