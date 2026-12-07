//! Duplicate rows must not make `lakediff diff` output depend on scheduling: repeated runs,
//! the in-memory and spilled paths, and the keyless IBLT and spilled paths must agree byte for
//! byte when the same row is duplicated across files.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use lakediff_core::MemoryBudget;
use lakediff_core::expect::DiffExpectation;
use lakediff_engine::report::{DiffReport, OnDupPolicy, SampleKind};
use lakediff_engine::{DiffOptions, SnapshotOptions, tier2_diff, write_snapshot};
use lakediff_source::open_source;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

const IN_MEMORY_RUNS: usize = 12;

#[derive(Clone)]
struct Row {
    id: i64,
    status: String,
    region: &'static str,
    amount: f64,
}

fn row(id: i64, status: impl Into<String>, amount: f64) -> Row {
    // The changed keys (below 2000) share one region, so it stands out as a segment.
    let region = if id < 2000 {
        "harbour"
    } else {
        ["north", "south", "east", "west"][usize::try_from(id % 4).unwrap()]
    };
    Row {
        id,
        status: status.into(),
        region,
        amount,
    }
}

/// Padding rows, identical on both sides. Some hold NaN or -0.0, which hashing canonicalizes.
fn pad(ids: impl Iterator<Item = i64>) -> impl Iterator<Item = Row> {
    ids.map(|i| {
        let amount = if i % 97 == 0 {
            f64::NAN
        } else if i % 89 == 0 {
            -0.0
        } else {
            0.0
        };
        row(i, "pad", amount)
    })
}

fn write_rows(path: &Path, rows: &[Row]) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("amount", DataType::Float64, false),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.id))),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.status.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.region))),
        Arc::new(Float64Array::from_iter_values(
            rows.iter().map(|r| r.amount),
        )),
    ];
    write_batch(path, RecordBatch::try_new(schema, columns).unwrap());
}

/// One row group per file, so each file is one read unit and a small file reaches the probe
/// before a large one.
fn write_batch(path: &Path, batch: RecordBatch) {
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(1 << 20))
        .build();
    let mut w =
        ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), Some(props)).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

/// Keys `0..300` sit once in each of the two left files, unchanged. The right side holds one
/// unchanged copy plus one copy whose `amount` moves by +-1e16, so one left copy matches and the
/// other is modified. Keys `1000..1300` carry 300 distinct `status` transitions, more than the
/// transition matrix keeps. Left has more rows than right, so left is the probe side.
///
/// `equal_parts`: both left files are the same size (they race in the probe); otherwise the
/// second left file is tiny (it reaches the probe first).
fn write_probe_dup_fixture(dir: &Path, equal_parts: bool) -> (String, String) {
    let left = dir.join("left");
    let right = dir.join("right");
    fs::create_dir_all(&left).unwrap();
    fs::create_dir_all(&right).unwrap();

    let dup_from = |i: i64| row(i, format!("dup_from_{i}"), 0.0);
    let (left0_pad, left1_pad, right_pad) = if equal_parts {
        (
            10_000..60_000,
            200_000..250_000,
            (10_000..55_000).chain(200_000..245_000).collect::<Vec<_>>(),
        )
    } else {
        (10_000..100_000, 0..0, (10_000..90_000).collect())
    };

    let mut left0: Vec<Row> = (0..300).map(dup_from).collect();
    left0.extend((0..300).map(|i| row(1000 + i, format!("u_from_{i}"), 0.0)));
    left0.extend(pad(left0_pad));
    let mut left1: Vec<Row> = (0..300).map(dup_from).collect();
    left1.extend(pad(left1_pad));

    let mut right0: Vec<Row> = (0..300).map(dup_from).collect();
    right0.extend((0..300).map(|i| {
        let amount = if i % 2 == 0 { 1e16 } else { -1e16 };
        row(i, format!("dup_to_{i}"), amount)
    }));
    right0.extend((0..300).map(|i| row(1000 + i, format!("u_to_{i}"), 0.1)));
    right0.extend(pad(right_pad.into_iter()));

    write_rows(&left.join("part-0.parquet"), &left0);
    write_rows(&left.join("part-1.parquet"), &left1);
    write_rows(&right.join("part-0.parquet"), &right0);
    (
        left.to_str().unwrap().to_owned(),
        right.to_str().unwrap().to_owned(),
    )
}

fn budget_opts(memory_mib: usize) -> DiffOptions {
    DiffOptions::with_budget(Arc::new(MemoryBudget::new(memory_mib * 1024 * 1024)))
}

async fn run(left: Option<&str>, right: &str, o: &DiffOptions) -> DiffReport {
    let l = match left {
        Some(path) => Some(open_source(path).await.unwrap()),
        None => None,
    };
    let r = open_source(right).await.unwrap();
    tier2_diff(l.as_deref(), r.as_ref(), o).await.unwrap()
}

/// The report minus the fields that describe how the diff ran (memory limit, scan and spill
/// path).
fn findings(rep: &DiffReport) -> String {
    let mut v = serde_json::to_value(rep).unwrap();
    let obj = v.as_object_mut().unwrap();
    for field in [
        "memory_limit_resolved_bytes",
        "memory_limit_source",
        "spill_triggered",
        "l2_spill_triggered",
        "scan_path",
        "page_skip",
    ] {
        obj.remove(field);
    }
    v.to_string()
}

/// Asserts two `findings` strings are equal, naming the report fields that differ.
fn assert_same_report(a: &str, b: &str, what: &str) {
    if a == b {
        return;
    }
    let a: serde_json::Value = serde_json::from_str(a).unwrap();
    let b: serde_json::Value = serde_json::from_str(b).unwrap();
    let (a, b) = (a.as_object().unwrap(), b.as_object().unwrap());
    let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    let differing: Vec<String> = keys
        .into_iter()
        .filter(|k| a.get(*k) != b.get(*k))
        .map(|k| format!("{k}: {:?} vs {:?}", a.get(k), b.get(k)))
        .collect();
    panic!("{what}: reports differ in {differing:#?}");
}

/// Runs the keyed diff in memory `IN_MEMORY_RUNS` times, then forced to spill at two memory
/// limits, and requires identical findings and export bytes from every run.
///
/// `swap`: diff right against left instead, so the duplicated probe side is the right side,
/// whose scan also feeds the segment baseline.
async fn assert_probe_dups_deterministic(
    equal_parts: bool,
    swap: bool,
    tweak: fn(&mut DiffOptions),
) {
    let dir = tempfile::tempdir().unwrap();
    let (mut left, mut right) = write_probe_dup_fixture(dir.path(), equal_parts);
    if swap {
        std::mem::swap(&mut left, &mut right);
    }
    let out = dir.path().join("out");
    fs::create_dir_all(&out).unwrap();
    let outputs = ["dirty.ndjson", "diff.parquet"];

    let mut configs = vec![(256, false); IN_MEMORY_RUNS];
    configs.extend([(256, true), (4, true)]);
    let mut first: Option<(Vec<Vec<u8>>, String)> = None;
    for (i, (memory_mib, force_spill)) in configs.into_iter().enumerate() {
        let mut o = budget_opts(memory_mib);
        o.key_columns = vec!["id".to_owned()];
        o.on_dup = OnDupPolicy::Warn;
        o.force_spill = force_spill;
        o.write_dirty_keys = Some(out.join(outputs[0]));
        o.write_diff = Some(out.join(outputs[1]));
        tweak(&mut o);
        let rep = run(Some(&left), &right, &o).await;
        assert_eq!(rep.spill_triggered, force_spill, "run {i}");
        let dups = if swap {
            rep.right_duplicate_pk_count
        } else {
            rep.left_duplicate_pk_count
        };
        assert_eq!(dups, 300, "run {i}");
        assert!(rep.modified >= 600, "run {i}: {}", rep.modified);
        assert!(rep.canonicalized_float_count > 0, "run {i}");
        assert!(!rep.segment_attribution.is_empty(), "run {i}");
        assert!(!rep.transition_matrix.is_empty(), "run {i}");
        let exports: Vec<Vec<u8>> = outputs
            .iter()
            .map(|name| fs::read(out.join(name)).unwrap())
            .collect();
        let this = (exports, findings(&rep));
        let first = first.get_or_insert_with(|| this.clone());
        for (name, (a, b)) in outputs.iter().zip(first.0.iter().zip(&this.0)) {
            assert!(a == b, "{name} of run {i} differs from run 0");
        }
        assert_same_report(&this.1, &first.1, &format!("run {i} vs run 0"));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn cross_file_probe_duplicates_pair_like_the_spilled_merge() {
    assert_probe_dups_deterministic(false, false, |o| o.attribution_exact = true).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn right_side_probe_duplicates_pair_like_the_spilled_merge() {
    assert_probe_dups_deterministic(false, true, |o| o.attribution_exact = true).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn racing_probe_files_with_duplicates_give_one_report() {
    assert_probe_dups_deterministic(true, false, |o| o.attribution_exact = true).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn cross_file_probe_duplicates_under_tolerance_pair_like_the_spilled_merge() {
    assert_probe_dups_deterministic(false, false, |o| o.float_abs_tol = Some(0.001)).await;
}

/// 40 rows sit once in each of two equal-sized left files and once on the right; every other
/// row is shared. Keyless, so each duplicated row is one removed row.
fn write_keyless_fixture(dir: &Path) -> (String, String) {
    let left = dir.join("left");
    let right = dir.join("right");
    fs::create_dir_all(&left).unwrap();
    fs::create_dir_all(&right).unwrap();
    let write = |path: &Path, ids: Vec<i64>, tags: Vec<&str>| {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("tag", DataType::Utf8, false),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(tags)),
        ];
        write_batch(path, RecordBatch::try_new(schema, columns).unwrap());
    };
    let part = |shared: std::ops::Range<i64>, tag: &'static str| {
        let ids: Vec<i64> = (0..40).chain(shared.clone()).collect();
        let tags: Vec<&str> = (0..40).map(|_| "dup").chain(shared.map(|_| tag)).collect();
        (ids, tags)
    };
    let (ids, tags) = part(1_000..51_000, "a");
    write(&left.join("part-0.parquet"), ids, tags);
    let (ids, tags) = part(60_000..110_000, "b");
    write(&left.join("part-1.parquet"), ids, tags);
    let (mut ids, mut tags) = part(1_000..51_000, "a");
    ids.extend(60_000..110_000);
    tags.extend((60_000..110_000).map(|_| "b"));
    write(&right.join("part-0.parquet"), ids, tags);
    (
        left.to_str().unwrap().to_owned(),
        right.to_str().unwrap().to_owned(),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn keyless_iblt_with_cross_file_duplicates_matches_the_spilled_diff() {
    let dir = tempfile::tempdir().unwrap();
    let (left, right) = write_keyless_fixture(dir.path());
    let out = dir.path().join("diff.parquet");

    let keyless = |spill: bool| {
        let mut o = budget_opts(256);
        o.keyless = true;
        o.write_diff = Some(out.clone());
        if spill {
            // Needing key multiplicities rules out the IBLT fast path.
            o.expect = Some(DiffExpectation {
                key_multiplicity_max: Some(1_000_000),
                ..DiffExpectation::default()
            });
        }
        o
    };

    let spilled = run(Some(&left), &right, &keyless(true)).await;
    assert!(!spilled.iblt_fast_path);
    assert_eq!((spilled.added, spilled.removed), (0, 40));
    let spilled_export = fs::read(&out).unwrap();
    let spilled_samples = serde_json::to_string(&spilled.samples).unwrap();

    let mut reports = Vec::new();
    for i in 0..IN_MEMORY_RUNS {
        let rep = run(Some(&left), &right, &keyless(false)).await;
        assert!(rep.iblt_fast_path, "run {i}");
        assert_eq!((rep.added, rep.removed), (0, 40), "run {i}");
        assert_eq!(
            serde_json::to_string(&rep.samples).unwrap(),
            spilled_samples,
            "samples of IBLT run {i} differ from the spilled diff"
        );
        assert!(
            fs::read(&out).unwrap() == spilled_export,
            "diff export of IBLT run {i} differs from the spilled diff"
        );
        reports.push(findings(&rep));
    }
    assert!(reports.iter().all(|r| *r == reports[0]));
}

#[tokio::test(flavor = "multi_thread")]
async fn snapshot_removed_samples_are_not_flooded_by_one_duplicated_key() {
    let dir = tempfile::tempdir().unwrap();
    // 500 unique keys plus 20 keys with 25 copies each, all removed on the right.
    let mut left_rows: Vec<Row> = (1..501).map(|i| row(i, "v", 0.0)).collect();
    for k in 1000..1020 {
        left_rows.extend((0..25).map(|_| row(k, "v", 0.0)));
    }
    let left = dir.path().join("left.parquet");
    let right = dir.path().join("right.parquet");
    let snap = dir.path().join("left.snap");
    write_rows(&left, &left_rows);
    write_rows(&right, &[row(999_999, "v", 0.0)]);

    let left_src = open_source(left.to_str().unwrap()).await.unwrap();
    let mut snap_opts = SnapshotOptions::new(&snap, Arc::new(MemoryBudget::default()));
    snap_opts.key_columns = vec!["id".to_owned()];
    write_snapshot(left_src.as_ref(), &snap_opts).await.unwrap();

    let o = DiffOptions {
        key_columns: vec!["id".to_owned()],
        on_dup: OnDupPolicy::Warn,
        against_snap: Some(snap),
        ..DiffOptions::default()
    };
    let rep = run(None, right.to_str().unwrap(), &o).await;
    assert_eq!(rep.removed, 1000);

    let mut per_key: BTreeMap<&str, usize> = BTreeMap::new();
    for s in rep.samples.iter().filter(|s| s.kind == SampleKind::Removed) {
        *per_key.entry(s.key.as_str()).or_default() += 1;
    }
    let removed_samples: usize = per_key.values().sum();
    assert!(removed_samples >= 10, "{removed_samples} removed samples");
    // Half the removed rows are copies of the 20 duplicated keys, 25 each: a fair sample of
    // ~10-20 rows takes at most a few copies of any one key.
    let hottest = per_key.values().copied().max().unwrap();
    assert!(
        hottest <= 3,
        "one key took {hottest} of {removed_samples} removed samples"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn mean_delta_is_the_exact_mean_whatever_the_magnitudes() {
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("left.parquet");
    let right = dir.path().join("right.parquet");
    write_rows(
        &left,
        &[row(1, "v", 0.0), row(2, "v", 0.0), row(3, "v", 0.0)],
    );
    // Deltas 1e16, 1 and -1e16 in key order: summed left to right in f64, the 1 is lost.
    write_rows(
        &right,
        &[row(1, "v", 1e16), row(2, "v", 1.0), row(3, "v", -1e16)],
    );
    for force_spill in [false, true] {
        let mut o = budget_opts(256);
        o.key_columns = vec!["id".to_owned()];
        o.attribution_exact = true;
        o.force_spill = force_spill;
        let rep = run(Some(left.to_str().unwrap()), right.to_str().unwrap(), &o).await;
        let amount = rep
            .column_attribution_details
            .iter()
            .find(|d| d.column == "amount")
            .unwrap();
        assert_eq!(
            amount.mean_delta,
            Some(1.0 / 3.0),
            "force_spill={force_spill}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn equal_duplicate_copies_on_both_sides_stay_in_memory() {
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("left");
    let right = dir.path().join("right");
    fs::create_dir_all(&left).unwrap();
    fs::create_dir_all(&right).unwrap();
    // Key 7 has two identical copies on each side, one per file: every probe copy finds its
    // own build copy, so pairing does not depend on arrival order.
    for (side, extra) in [(&left, 0..0), (&right, 50_000..50_010)] {
        let mut part0: Vec<Row> = vec![row(7, "same", 1.5)];
        part0.extend(pad(10_000..30_000));
        part0.extend(pad(extra));
        let mut part1: Vec<Row> = vec![row(7, "same", 1.5)];
        part1.extend(pad(30_000..50_000));
        write_rows(&side.join("part-0.parquet"), &part0);
        write_rows(&side.join("part-1.parquet"), &part1);
    }
    let mut reports = Vec::new();
    for force_spill in [false, true] {
        let mut o = budget_opts(256);
        o.key_columns = vec!["id".to_owned()];
        o.on_dup = OnDupPolicy::Warn;
        o.force_spill = force_spill;
        let rep = run(Some(left.to_str().unwrap()), right.to_str().unwrap(), &o).await;
        assert_eq!(rep.spill_triggered, force_spill);
        assert_eq!((rep.added, rep.removed, rep.modified), (10, 0, 0));
        assert_eq!(
            (rep.left_duplicate_pk_count, rep.right_duplicate_pk_count),
            (1, 1)
        );
        reports.push(findings(&rep));
    }
    assert_eq!(reports[0], reports[1]);
}
