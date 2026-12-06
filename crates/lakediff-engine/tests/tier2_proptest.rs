#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::fs::File;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{
    Array, ArrayRef, Decimal128Array, Float64Array, Int32Array, Int64Array, RecordBatch,
    StringArray, StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use lakediff_core::canonical::CANONICAL_F64_NAN;
use lakediff_core::hasher::DefaultScalar;
use lakediff_core::schema::SchemaMode;
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_engine::report::{
    AttributionMode, DiffSample, ExitOutcome, MaxDiffThreshold, OnDupPolicy, SampleKind,
};
use lakediff_engine::{DiffOptions, DiffReport, SnapshotOptions, tier2_diff, write_snapshot};
use lakediff_source::{
    DuckLakeDataFileDiffMeta, DuckLakeDiffMetadata, FileMeta, HydratedBatch, HydrationRequest,
    INLINED_FILE_IDX_BIT, IndexedBatch, LakeSource, RowOffsetOrigin, ScanOptions, ScanPathOverride,
    TableSnapshotMeta, encode_inlined_row_loc, open_source,
};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use proptest::prelude::*;
use tokio::sync::mpsc;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TestRow {
    k1: i64,
    k2: Option<String>,
    num: Option<i64>,
    score: Option<u64>, // raw f64 bits
    dec_cents: Option<i64>,
    text: Option<String>,
    volatile_ignored: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum CanonAtom {
    Null,
    Int(i128),
    Float(u64),
    Dec(i128), // scaled to 10^-4
    Str(String),
}

fn canon_float(bits: u64) -> u64 {
    let f = f64::from_bits(bits);
    if f.is_nan() {
        CANONICAL_F64_NAN
    } else if f == 0.0 {
        0.0f64.to_bits()
    } else {
        bits
    }
}

fn row_pk_canon(r: &TestRow) -> (i64, Option<String>) {
    (r.k1, r.k2.clone())
}

fn row_val_canon(r: &TestRow) -> [CanonAtom; 4] {
    [
        r.num
            .map_or(CanonAtom::Null, |v| CanonAtom::Int(i128::from(v))),
        r.score
            .map_or(CanonAtom::Null, |b| CanonAtom::Float(canon_float(b))),
        r.dec_cents
            .map_or(CanonAtom::Null, |c| CanonAtom::Dec(i128::from(c) * 100)),
        r.text
            .as_ref()
            .map_or(CanonAtom::Null, |s| CanonAtom::Str(s.clone())),
    ]
}

fn oracle_counts(left: &[TestRow], right: &[TestRow]) -> (u64, u64, u64, u64) {
    let mut l_groups: BTreeMap<(i64, Option<String>), Vec<[CanonAtom; 4]>> = BTreeMap::new();
    let mut r_groups: BTreeMap<(i64, Option<String>), Vec<[CanonAtom; 4]>> = BTreeMap::new();
    for r in left {
        l_groups
            .entry(row_pk_canon(r))
            .or_default()
            .push(row_val_canon(r));
    }
    for r in right {
        r_groups
            .entry(row_pk_canon(r))
            .or_default()
            .push(row_val_canon(r));
    }

    let mut all_keys: Vec<(i64, Option<String>)> =
        l_groups.keys().chain(r_groups.keys()).cloned().collect();
    all_keys.sort();
    all_keys.dedup();

    let mut added = 0u64;
    let mut removed = 0u64;
    let mut modified = 0u64;
    let mut dup_excess = 0u64;

    for key in all_keys {
        let mut lv = l_groups.remove(&key).unwrap_or_default();
        let mut rv = r_groups.remove(&key).unwrap_or_default();
        dup_excess += (lv.len().saturating_sub(1) + rv.len().saturating_sub(1)) as u64;
        lv.sort();
        rv.sort();

        let mut i = 0;
        let mut j = 0;
        let mut l_rem = 0usize;
        let mut r_rem = 0usize;
        while i < lv.len() && j < rv.len() {
            match lv[i].cmp(&rv[j]) {
                std::cmp::Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => {
                    l_rem += 1;
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    r_rem += 1;
                    j += 1;
                }
            }
        }
        l_rem += lv.len() - i;
        r_rem += rv.len() - j;

        let paired = l_rem.min(r_rem);
        modified += paired as u64;
        removed += (l_rem - paired) as u64;
        added += (r_rem - paired) as u64;
    }

    (added, removed, modified, dup_excess)
}

fn write_left_parquet_files(dir: &Path, rows: &[TestRow], n_files: usize) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k1", DataType::Int64, false),
        Field::new("k2", DataType::Utf8, true),
        Field::new("num", DataType::Int32, true),
        Field::new("score", DataType::Float64, true),
        Field::new("dec", DataType::Decimal128(10, 2), true),
        Field::new("text", DataType::Utf8, true),
        Field::new("volatile_ignored", DataType::Int64, false),
    ]));
    write_sharded_parquet(dir, &schema, rows, n_files, true);
}

fn write_right_parquet_files(dir: &Path, rows: &[TestRow], n_files: usize) {
    // Reordered physical columns, widened Int64, Decimal128(18, 4), Utf8View, renamed `text` -> `text_v2`
    let schema = Arc::new(Schema::new(vec![
        Field::new("text_v2", DataType::Utf8View, true),
        Field::new("score", DataType::Float64, true),
        Field::new("k2", DataType::Utf8View, true),
        Field::new("dec", DataType::Decimal128(18, 4), true),
        Field::new("volatile_ignored", DataType::Int64, false),
        Field::new("k1", DataType::Int64, false),
        Field::new("num", DataType::Int64, true),
    ]));
    write_sharded_parquet(dir, &schema, rows, n_files, false);
}

fn write_sharded_parquet(
    dir: &Path,
    schema: &Arc<Schema>,
    rows: &[TestRow],
    n_files: usize,
    is_left: bool,
) {
    std::fs::create_dir_all(dir).unwrap();
    let shards = n_files.max(1);
    let chunk_size = rows.len().div_ceil(shards).max(1);
    for shard_idx in 0..shards {
        let start = (shard_idx * chunk_size).min(rows.len());
        let end = ((shard_idx + 1) * chunk_size).min(rows.len());
        if shard_idx > 0 && start >= end {
            break;
        }
        let slice = &rows[start..end];
        let cols: Vec<ArrayRef> = if is_left {
            vec![
                Arc::new(Int64Array::from_iter_values(slice.iter().map(|r| r.k1))),
                Arc::new(StringArray::from_iter(
                    slice.iter().map(|r| r.k2.as_deref()),
                )),
                Arc::new(Int32Array::from_iter(
                    slice.iter().map(|r| r.num.map(|v| v as i32)),
                )),
                Arc::new(Float64Array::from_iter(
                    slice.iter().map(|r| r.score.map(f64::from_bits)),
                )),
                Arc::new(
                    Decimal128Array::from_iter(slice.iter().map(|r| r.dec_cents.map(i128::from)))
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ),
                Arc::new(StringArray::from_iter(
                    slice.iter().map(|r| r.text.as_deref()),
                )),
                Arc::new(Int64Array::from_iter_values(
                    slice.iter().map(|r| r.volatile_ignored),
                )),
            ]
        } else {
            vec![
                Arc::new(StringViewArray::from_iter(
                    slice.iter().map(|r| r.text.as_deref()),
                )),
                Arc::new(Float64Array::from_iter(
                    slice.iter().map(|r| r.score.map(f64::from_bits)),
                )),
                Arc::new(StringViewArray::from_iter(
                    slice.iter().map(|r| r.k2.as_deref()),
                )),
                Arc::new(
                    Decimal128Array::from_iter(
                        slice
                            .iter()
                            .map(|r| r.dec_cents.map(|c| i128::from(c) * 100)),
                    )
                    .with_precision_and_scale(18, 4)
                    .unwrap(),
                ),
                Arc::new(Int64Array::from_iter_values(
                    slice.iter().map(|r| r.volatile_ignored),
                )),
                Arc::new(Int64Array::from_iter_values(slice.iter().map(|r| r.k1))),
                Arc::new(Int64Array::from_iter(slice.iter().map(|r| r.num))),
            ]
        };

        let batch = RecordBatch::try_new(Arc::clone(schema), cols).unwrap();
        let file = File::create(dir.join(format!("part-{shard_idx}.parquet"))).unwrap();
        let mut writer = ArrowWriter::try_new(file, Arc::clone(schema), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
}

fn arb_f64_bits() -> impl Strategy<Value = Option<u64>> {
    prop_oneof![
        Just(None),
        Just(Some(0.0f64.to_bits())),
        Just(Some((-0.0f64).to_bits())),
        Just(Some(f64::NAN.to_bits())),
        Just(Some(f64::from_bits(0x7ff8_0000_0000_0042).to_bits())),
        (-100i64..100).prop_map(|v| Some((v as f64 / 4.0).to_bits())),
    ]
}

fn arb_opt_str() -> impl Strategy<Value = Option<String>> {
    prop_oneof![
        Just(None),
        Just(Some(String::new())),
        "[a-z]{1,6}".prop_map(Some),
    ]
}

fn arb_row(k1_range: std::ops::Range<i64>) -> impl Strategy<Value = TestRow> {
    (
        k1_range,
        arb_opt_str(),
        prop::option::of(-500i64..500),
        arb_f64_bits(),
        prop::option::of(-10_000i64..10_000),
        arb_opt_str(),
        -1000i64..1000,
    )
        .prop_map(
            |(k1, k2, num, score, dec_cents, text, volatile_ignored)| TestRow {
                k1,
                k2,
                num,
                score,
                dec_cents,
                text,
                volatile_ignored,
            },
        )
}

fn assert_reports_equivalent(a: &DiffReport, b: &DiffReport) {
    assert_eq!(a.added, b.added);
    assert_eq!(a.removed, b.removed);
    assert_eq!(a.modified, b.modified);
    assert_eq!(a.left_rows, b.left_rows);
    assert_eq!(a.right_rows, b.right_rows);
    assert_eq!(a.duplicate_pk_count, b.duplicate_pk_count);
    assert_eq!(a.canonicalized_float_count, b.canonicalized_float_count);
    assert_eq!(a.outcome, b.outcome);
    assert_eq!(a.column_attribution, b.column_attribution);
    assert_eq!(a.attribution_mode, b.attribution_mode);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_three_way_diff_equivalence(
        left_rows in prop::collection::vec(arb_row(0..25), 0..90),
        right_rows in prop::collection::vec(arb_row(0..25), 0..90),
        n_left_files in 1usize..=3,
        n_right_files in 1usize..=3,
        warn_mode in any::<bool>(),
        sample_limit in 0usize..=10,
    ) {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let left_dir = dir.path().join("left");
            let right_dir = dir.path().join("right");
            let snap_path = dir.path().join("left.snap");

            write_left_parquet_files(&left_dir, &left_rows, n_left_files);
            write_right_parquet_files(&right_dir, &right_rows, n_right_files);

            let left_src = open_source(left_dir.to_str().unwrap()).await.unwrap();
            let right_src = open_source(right_dir.to_str().unwrap()).await.unwrap();

            let on_dup = if warn_mode { OnDupPolicy::Warn } else { OnDupPolicy::Match };
            let mut renames = BTreeMap::new();
            renames.insert("text_v2".to_owned(), "text".to_owned());

            let mut in_mem_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
            in_mem_opts.key_columns = vec!["k1".to_owned(), "k2".to_owned()];
            in_mem_opts.ignore_columns = vec!["volatile_ignored".to_owned()];
            in_mem_opts.renames = renames.clone();
            in_mem_opts.on_dup = on_dup;
            in_mem_opts.sample_limit = sample_limit;

            let in_mem = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &in_mem_opts)
                .await
                .unwrap();
            prop_assert!(!in_mem.spill_triggered);

            let mut spill_opts = in_mem_opts.clone();
            spill_opts.budget = Arc::new(MemoryBudget::new(1024 * 1024));
            spill_opts.force_spill = true;
            let spilled = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &spill_opts)
                .await
                .unwrap();
            prop_assert!(spilled.spill_triggered);

            let (exp_add, exp_rem, exp_mod, exp_dup) = oracle_counts(&left_rows, &right_rows);
            prop_assert_eq!((in_mem.added, in_mem.removed, in_mem.modified), (exp_add, exp_rem, exp_mod));
            prop_assert_eq!(in_mem.duplicate_pk_count, exp_dup);
            assert_reports_equivalent(&in_mem, &spilled);

            prop_assert!(in_mem.samples.len() <= sample_limit);
            prop_assert!(spilled.samples.len() <= sample_limit);

            if on_dup == OnDupPolicy::Match {
                prop_assert!(!in_mem.findings.iter().any(|f| f.rule_id.contains("dup")));
                prop_assert!(!spilled.findings.iter().any(|f| f.rule_id.contains("dup")));
            } else if exp_dup > 0 {
                prop_assert!(in_mem.findings.iter().any(|f| f.rule_id == "diff.duplicate_pk"));
                prop_assert!(spilled.findings.iter().any(|f| f.rule_id == "diff.duplicate_pk"));
            }

            // Write snapshot & diff --against
            let mut snap_write = SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::new(1024 * 1024)));
            snap_write.key_columns = vec!["k1".to_owned(), "k2".to_owned()];
            snap_write.ignore_columns = vec!["volatile_ignored".to_owned()];
            write_snapshot(left_src.as_ref(), &snap_write).await.unwrap();

            let mut snap_diff_opts = spill_opts;
            snap_diff_opts.against_snap = Some(snap_path);
            let snap_rep = tier2_diff(None, right_src.as_ref(), &snap_diff_opts).await.unwrap();

            prop_assert_eq!((snap_rep.added, snap_rep.removed, snap_rep.modified), (exp_add, exp_rem, exp_mod));
            prop_assert_eq!(snap_rep.duplicate_pk_count, exp_dup);
            prop_assert_eq!(snap_rep.outcome, in_mem.outcome);
            prop_assert!(snap_rep.baseline_hash_only);
            prop_assert!(snap_rep.samples.len() <= sample_limit);
            if exp_rem > 0 && sample_limit > 0 {
                let has_hash_only = snap_rep.samples.iter().any(|s| {
                    s.kind == SampleKind::Removed
                        && s.key.starts_with("hash:0x")
                        && s.key.contains("snapshot hashes only")
                });
                prop_assert!(has_hash_only);
            }
            Ok(())
        })?;
    }

    #[test]
    fn prop_l2_subpartition_equivalence(
        left_rows in prop::collection::vec(arb_row(0..40), 10..80),
        right_rows in prop::collection::vec(arb_row(0..40), 10..80),
    ) {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let left_dir = dir.path().join("left");
            let right_dir = dir.path().join("right");
            write_left_parquet_files(&left_dir, &left_rows, 2);
            write_right_parquet_files(&right_dir, &right_rows, 2);

            let left_src = open_source(left_dir.to_str().unwrap()).await.unwrap();
            let right_src = open_source(right_dir.to_str().unwrap()).await.unwrap();

            let mut renames = BTreeMap::new();
            renames.insert("text_v2".to_owned(), "text".to_owned());

            let mut in_mem_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
            in_mem_opts.key_columns = vec!["k1".to_owned(), "k2".to_owned()];
            in_mem_opts.ignore_columns = vec!["volatile_ignored".to_owned()];
            in_mem_opts.renames = renames;
            in_mem_opts.on_dup = OnDupPolicy::Warn;

            let in_mem = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &in_mem_opts)
                .await
                .unwrap();

            let mut l2_opts = in_mem_opts;
            l2_opts.budget = Arc::new(MemoryBudget::new(1024 * 1024));
            l2_opts.force_spill = true;
            l2_opts.l2_threshold_bytes = 1; // Force L2 [112..120] sub-partitioning on every non-empty bucket!
            l2_opts.disable_content_pruning = true;

            let l2_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &l2_opts)
                .await
                .unwrap();
            prop_assert!(l2_rep.spill_triggered);
            prop_assert!(l2_rep.l2_spill_triggered);
            assert_reports_equivalent(&in_mem, &l2_rep);
            Ok(())
        })?;
    }

    #[test]
    fn prop_schema_evolution_and_defaults_equivalence(
        ids in prop::collection::vec(0i64..40, 5..40),
        shared_vals in prop::collection::vec(prop::option::of(-100i64..100), 5..40),
        added_use_default in prop::collection::vec(any::<bool>(), 5..40),
        only_right_null in prop::collection::vec(any::<bool>(), 5..40),
    ) {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let n = ids.len().min(shared_vals.len()).min(added_use_default.len()).min(only_right_null.len());
            let mut uniq_ids: Vec<i64> = ids[..n].to_vec();
            uniq_ids.sort();
            uniq_ids.dedup();
            let m = uniq_ids.len();

            let dir = tempfile::tempdir().unwrap();
            let left_path = dir.path().join("left.parquet");
            let right_path = dir.path().join("right.parquet");

            let left_schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("shared", DataType::Int64, true),
                Field::new("only_left", DataType::Utf8, true),
            ]));
            let left_batch = RecordBatch::try_new(
                left_schema,
                vec![
                    Arc::new(Int64Array::from_iter_values(uniq_ids.iter().copied())),
                    Arc::new(Int64Array::from_iter(shared_vals[..m].iter().copied())),
                    Arc::new(StringArray::from_iter(vec![None::<&str>; m])),
                ],
            ).unwrap();
            {
                let f = File::create(&left_path).unwrap();
                let mut w = ArrowWriter::try_new(f, left_batch.schema(), None).unwrap();
                w.write(&left_batch).unwrap();
                w.close().unwrap();
            }

            let right_schema = Arc::new(Schema::new(vec![
                Field::new("only_right", DataType::Int64, true),
                Field::new("only_right_default", DataType::Int64, true),
                Field::new("renamed_shared", DataType::Int64, true),
                Field::new("id", DataType::Int64, false),
            ]));
            let right_batch = RecordBatch::try_new(
                right_schema,
                vec![
                    Arc::new(Int64Array::from_iter((0..m).map(|i| {
                        if only_right_null[i] { None } else { Some(42) }
                    }))),
                    Arc::new(Int64Array::from_iter((0..m).map(|i| {
                        if added_use_default[i] { Some(7) } else { None }
                    }))),
                    Arc::new(Int64Array::from_iter(shared_vals[..m].iter().copied())),
                    Arc::new(Int64Array::from_iter_values(uniq_ids.iter().copied())),
                ],
            ).unwrap();
            {
                let f = File::create(&right_path).unwrap();
                let mut w = ArrowWriter::try_new(f, right_batch.schema(), None).unwrap();
                w.write(&right_batch).unwrap();
                w.close().unwrap();
            }

            let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
            let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

            let mut renames = BTreeMap::new();
            renames.insert("renamed_shared".to_owned(), "shared".to_owned());

            // 1. Evolve: `only_left` is NULL on both; `only_right` or `only_right_default` differs when non-null.
            let expected_modified = (0..m)
                .filter(|&i| !only_right_null[i] || added_use_default[i])
                .count() as u64;
            let mut evolve_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
            evolve_opts.key_columns = vec!["id".to_owned()];
            evolve_opts.schema_mode = SchemaMode::Evolve;
            evolve_opts.renames = renames.clone();

            let ev_ram = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &evolve_opts).await.unwrap();
            prop_assert_eq!((ev_ram.added, ev_ram.removed, ev_ram.modified), (0, 0, expected_modified));

            let mut ev_spill_opts = evolve_opts.clone();
            ev_spill_opts.budget = Arc::new(MemoryBudget::new(1024 * 1024));
            ev_spill_opts.force_spill = true;
            let ev_spill = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &ev_spill_opts).await.unwrap();
            assert_reports_equivalent(&ev_ram, &ev_spill);

            // 2. Intersect: `only_left` and `only_right` are ignored, so 0 diffs!
            let mut inter_opts = evolve_opts.clone();
            inter_opts.schema_mode = SchemaMode::Intersect;
            let inter_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &inter_opts).await.unwrap();
            prop_assert_eq!((inter_rep.added, inter_rep.removed, inter_rep.modified), (0, 0, 0));
            prop_assert_eq!(inter_rep.outcome, ExitOutcome::Clean);

            // 3. Strict: fails in Tier 0 with ExitOutcome::Finding and diff.schema_breaking!
            let mut strict_opts = evolve_opts;
            strict_opts.schema_mode = SchemaMode::Strict;
            let strict_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &strict_opts).await.unwrap();
            prop_assert_eq!(strict_rep.outcome, ExitOutcome::Finding);
            prop_assert_eq!((strict_rep.added, strict_rep.removed, strict_rep.modified), (0, 0, 0));
            prop_assert!(
                strict_rep
                    .findings
                    .iter()
                    .any(|f| f.rule_id == "diff.schema_breaking")
            );
            Ok(())
        })?;
    }
}

fn build_exact_schema_batch(schema: &Arc<Schema>, rows: &[TestRow]) -> RecordBatch {
    let cols: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.k1))),
        Arc::new(StringArray::from_iter(rows.iter().map(|r| r.k2.as_deref()))),
        Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.num))),
        Arc::new(Float64Array::from_iter(
            rows.iter().map(|r| r.score.map(f64::from_bits)),
        )),
        Arc::new(
            Decimal128Array::from_iter(rows.iter().map(|r| r.dec_cents.map(i128::from)))
                .with_precision_and_scale(10, 2)
                .expect("dec128"),
        ),
        Arc::new(StringArray::from_iter(
            rows.iter().map(|r| r.text.as_deref()),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.volatile_ignored),
        )),
    ];
    RecordBatch::try_new(Arc::clone(schema), cols).expect("exact schema batch")
}

fn write_exact_multi_rg_dataset(
    dir: &Path,
    p0_rg0: &[TestRow],
    p0_rg1: &[TestRow],
    p1_rg0: &[TestRow],
    p1_rg1: &[TestRow],
    with_offset_index: bool,
) {
    std::fs::create_dir_all(dir).expect("create dataset dir");
    let schema = Arc::new(Schema::new(vec![
        Field::new("k1", DataType::Int64, false),
        Field::new("k2", DataType::Utf8, true),
        Field::new("num", DataType::Int64, true),
        Field::new("score", DataType::Float64, true),
        Field::new("dec", DataType::Decimal128(10, 2), true),
        Field::new("text", DataType::Utf8, true),
        Field::new("volatile_ignored", DataType::Int64, false),
    ]));
    let props = if with_offset_index {
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_offset_index_disabled(false)
            .build()
    } else {
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_offset_index_disabled(true)
            .build()
    };

    for (name, rgs) in [
        ("part-0.parquet", [p0_rg0, p0_rg1]),
        ("part-1.parquet", [p1_rg0, p1_rg1]),
    ] {
        let f = File::create(dir.join(name)).expect("create parquet");
        let mut w =
            ArrowWriter::try_new(f, Arc::clone(&schema), Some(props.clone())).expect("writer");
        for rg_rows in rgs {
            let batch = build_exact_schema_batch(&schema, rg_rows);
            w.write(&batch).expect("write rg");
            w.flush().expect("flush rg");
        }
        w.close().expect("close writer");
    }
}

fn normalize_samples(samples: &[DiffSample]) -> Vec<DiffSample> {
    let mut out = samples.to_vec();
    out.sort_by(|a, b| {
        (a.kind, &a.key, &a.values, &a.changed_columns).cmp(&(
            b.kind,
            &b.key,
            &b.values,
            &b.changed_columns,
        ))
    });
    out
}

fn assert_five_mode_live_eq(a: &DiffReport, b: &DiffReport, check_canon_and_seg: bool) {
    assert_eq!(
        (
            a.added,
            a.removed,
            a.modified,
            a.left_rows,
            a.right_rows,
            a.duplicate_pk_count,
            a.outcome,
            a.attribution_mode,
        ),
        (
            b.added,
            b.removed,
            b.modified,
            b.left_rows,
            b.right_rows,
            b.duplicate_pk_count,
            b.outcome,
            b.attribution_mode,
        )
    );
    assert_eq!(a.column_attribution, b.column_attribution);
    assert_eq!(
        a.column_attribution_details.len(),
        b.column_attribution_details.len()
    );
    for (da, db) in a
        .column_attribution_details
        .iter()
        .zip(&b.column_attribution_details)
    {
        assert_eq!(
            (
                &da.column,
                da.modified_count,
                da.denominator,
                da.null_to_val,
                da.val_to_null
            ),
            (
                &db.column,
                db.modified_count,
                db.denominator,
                db.null_to_val,
                db.val_to_null
            )
        );
        assert!((da.match_pct - db.match_pct).abs() <= 1e-11);
        match (da.mean_delta, db.mean_delta) {
            (Some(x), Some(y)) => assert!(
                (x - y).abs() <= 1e-11 * x.abs().max(y.abs()).max(1.0),
                "mean_delta mismatch for {}: {x} vs {y}",
                da.column
            ),
            (None, None) => {}
            _ => panic!("mean_delta presence mismatch for {}", da.column),
        }
        match (da.max_abs_delta, db.max_abs_delta) {
            (Some(x), Some(y)) => assert!(
                (x - y).abs() <= 1e-11 * x.abs().max(y.abs()).max(1.0),
                "max_abs_delta mismatch for {}: {x} vs {y}",
                da.column
            ),
            (None, None) => {}
            _ => panic!("max_abs_delta presence mismatch for {}", da.column),
        }
    }
    assert_eq!(normalize_samples(&a.samples), normalize_samples(&b.samples));
    if check_canon_and_seg {
        assert_eq!(a.canonicalized_float_count, b.canonicalized_float_count);
        assert_eq!(a.segment_attribution, b.segment_attribution);
    }
}

fn assert_five_mode_snap_matches_live(
    snap_rep: &DiffReport,
    snap_write_canon_floats: u64,
    live_rep: &DiffReport,
) {
    assert_eq!(
        (
            snap_rep.added,
            snap_rep.removed,
            snap_rep.modified,
            snap_rep.left_rows,
            snap_rep.right_rows,
            snap_rep.duplicate_pk_count,
            snap_rep.outcome,
            snap_write_canon_floats + snap_rep.canonicalized_float_count,
        ),
        (
            live_rep.added,
            live_rep.removed,
            live_rep.modified,
            live_rep.left_rows,
            live_rep.right_rows,
            live_rep.duplicate_pk_count,
            live_rep.outcome,
            live_rep.canonicalized_float_count,
        )
    );
    assert!(snap_rep.baseline_hash_only);
    assert!(snap_rep.column_attribution_details.is_empty());

    let snap_added: Vec<DiffSample> = normalize_samples(
        &snap_rep
            .samples
            .iter()
            .filter(|s| s.kind == SampleKind::Added)
            .cloned()
            .collect::<Vec<_>>(),
    );
    let live_added: Vec<DiffSample> = normalize_samples(
        &live_rep
            .samples
            .iter()
            .filter(|s| s.kind == SampleKind::Added)
            .cloned()
            .collect::<Vec<_>>(),
    );
    assert_eq!(snap_added, live_added);

    let mut snap_mod: Vec<(String, BTreeMap<String, String>)> = snap_rep
        .samples
        .iter()
        .filter(|s| s.kind == SampleKind::Modified)
        .map(|s| (s.key.clone(), s.values.clone()))
        .collect();
    snap_mod.sort();
    let mut live_mod: Vec<(String, BTreeMap<String, String>)> = live_rep
        .samples
        .iter()
        .filter(|s| s.kind == SampleKind::Modified)
        .map(|s| (s.key.clone(), s.values.clone()))
        .collect();
    live_mod.sort();
    assert_eq!(snap_mod, live_mod);

    let snap_rem_count = snap_rep
        .samples
        .iter()
        .filter(|s| {
            s.kind == SampleKind::Removed
                && s.key.starts_with("hash:0x")
                && s.key.contains("snapshot hashes only")
        })
        .count();
    let live_rem_count = live_rep
        .samples
        .iter()
        .filter(|s| s.kind == SampleKind::Removed)
        .count();
    assert_eq!(snap_rem_count, live_rem_count);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn prop_five_mode_equivalence_matrix(
        left_var in prop::collection::vec(arb_row(100..120), 0..25),
        right_var in prop::collection::vec(arb_row(100..120), 0..25),
        warn_mode in any::<bool>(),
    ) {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().expect("rt");
        rt.block_on(async {
            let dir = tempfile::tempdir().expect("tempdir");

            // Disjoint identical RG0 [0..20) and whole-file part-1 [200..220) with -0.0/NaN floats
            // so Gate 2 + Gate 3 prune `part-1` (file) and `part-0` RG0 (`skip_row_groups`) when pruning is enabled.
            let p0_rg0: Vec<TestRow> = (0..20i64)
                .map(|i| TestRow {
                    k1: i,
                    k2: Some(format!("id_{i}")),
                    num: Some(i * 10),
                    score: Some(if i % 3 == 0 { (-0.0_f64).to_bits() } else if i % 5 == 0 { f64::NAN.to_bits() } else { (i as f64).to_bits() }),
                    dec_cents: Some(i * 100),
                    text: Some(format!("fixed_{i}")),
                    volatile_ignored: i,
                })
                .collect();
            let p1_rg0: Vec<TestRow> = (200..210i64)
                .map(|i| TestRow {
                    k1: i,
                    k2: Some(format!("p1_{i}")),
                    num: Some(i),
                    score: Some((-0.0_f64).to_bits()),
                    dec_cents: Some(i),
                    text: Some("const".to_owned()),
                    volatile_ignored: 1,
                })
                .collect();
            let p1_rg1: Vec<TestRow> = (210..220i64)
                .map(|i| TestRow {
                    k1: i,
                    k2: Some(format!("p1_{i}")),
                    num: Some(i),
                    score: Some(f64::NAN.to_bits()),
                    dec_cents: Some(i),
                    text: Some("const2".to_owned()),
                    volatile_ignored: 2,
                })
                .collect();

            let l_oi = dir.path().join("left_oi");
            let r_oi = dir.path().join("right_oi");
            let l_no_oi = dir.path().join("left_no_oi");
            let r_no_oi = dir.path().join("right_no_oi");
            let snap_path = dir.path().join("left.snap");

            write_exact_multi_rg_dataset(&l_oi, &p0_rg0, &left_var, &p1_rg0, &p1_rg1, true);
            write_exact_multi_rg_dataset(&r_oi, &p0_rg0, &right_var, &p1_rg0, &p1_rg1, true);
            write_exact_multi_rg_dataset(&l_no_oi, &p0_rg0, &left_var, &p1_rg0, &p1_rg1, false);
            write_exact_multi_rg_dataset(&r_no_oi, &p0_rg0, &right_var, &p1_rg0, &p1_rg1, false);

            let src_l_oi = open_source(l_oi.to_str().expect("l_oi")).await.expect("open l_oi");
            let src_r_oi = open_source(r_oi.to_str().expect("r_oi")).await.expect("open r_oi");
            let src_l_no_oi = open_source(l_no_oi.to_str().expect("l_no_oi")).await.expect("open l_no_oi");
            let src_r_no_oi = open_source(r_no_oi.to_str().expect("r_no_oi")).await.expect("open r_no_oi");

            let on_dup = if warn_mode { OnDupPolicy::Warn } else { OnDupPolicy::Match };
            let mut base_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
            base_opts.key_columns = vec!["k1".to_owned(), "k2".to_owned()];
            base_opts.ignore_columns = vec!["volatile_ignored".to_owned()];
            base_opts.on_dup = on_dup;
            base_opts.sample_limit = 200;
            base_opts.attribution_exact = true;

            // (a) ForceNormal + single-window + in-memory + unpruned baseline
            let mut opts_normal_unpruned = base_opts.clone();
            opts_normal_unpruned.test_force_path = ScanPathOverride::ForceNormal;
            opts_normal_unpruned.disable_content_pruning = true;
            let rep_normal_unpruned = tier2_diff(Some(src_l_oi.as_ref()), src_r_oi.as_ref(), &opts_normal_unpruned)
                .await
                .expect("normal unpruned");
            prop_assert!(!rep_normal_unpruned.spill_triggered);
            prop_assert_eq!(rep_normal_unpruned.pruned_files + rep_normal_unpruned.pruned_row_groups, 0);

            // (a) + (b) ForceOneCol + test_max_window_rows = Some(16) (with OffsetIndex, unpruned)
            let mut opts_one_col_oi = opts_normal_unpruned.clone();
            opts_one_col_oi.test_force_path = ScanPathOverride::ForceOneCol;
            opts_one_col_oi.test_max_window_rows = Some(16);
            let rep_one_col_oi = tier2_diff(Some(src_l_oi.as_ref()), src_r_oi.as_ref(), &opts_one_col_oi)
                .await
                .expect("one_col windowed oi");
            prop_assert_eq!(&rep_one_col_oi.scan_path, "path_b");
            assert_five_mode_live_eq(&rep_normal_unpruned, &rep_one_col_oi, true);

            // (b) + (e) ForceOneCol + test_max_window_rows = Some(16) WITHOUT OffsetIndex + skip_row_groups (pruned)
            let mut opts_one_col_no_oi = base_opts.clone();
            opts_one_col_no_oi.test_force_path = ScanPathOverride::ForceOneCol;
            opts_one_col_no_oi.test_max_window_rows = Some(16);
            opts_one_col_no_oi.disable_content_pruning = false;
            let rep_one_col_no_oi = tier2_diff(Some(src_l_no_oi.as_ref()), src_r_no_oi.as_ref(), &opts_one_col_no_oi)
                .await
                .expect("one_col windowed no_oi pruned");
            prop_assert!(rep_one_col_no_oi.pruned_files + rep_one_col_no_oi.pruned_row_groups > 0);
            assert_five_mode_live_eq(&rep_normal_unpruned, &rep_one_col_no_oi, false);

            // (b) + (e) ForceOneCol + test_max_window_rows = Some(16) WITH OffsetIndex + skip_row_groups (pruned)
            let rep_one_col_oi_pruned = tier2_diff(Some(src_l_oi.as_ref()), src_r_oi.as_ref(), &opts_one_col_no_oi)
                .await
                .expect("one_col windowed oi pruned");
            prop_assert!(rep_one_col_oi_pruned.pruned_files + rep_one_col_oi_pruned.pruned_row_groups > 0);
            assert_five_mode_live_eq(&rep_normal_unpruned, &rep_one_col_oi_pruned, false);

            // (c) force_spill = true vs L2
            let mut opts_spill = opts_normal_unpruned.clone();
            opts_spill.budget = Arc::new(MemoryBudget::new(1024 * 1024));
            opts_spill.force_spill = true;
            let rep_spill = tier2_diff(Some(src_l_oi.as_ref()), src_r_oi.as_ref(), &opts_spill)
                .await
                .expect("spill unpruned");
            prop_assert!(rep_spill.spill_triggered);
            assert_five_mode_live_eq(&rep_normal_unpruned, &rep_spill, true);

            let mut opts_l2 = opts_spill.clone();
            opts_l2.l2_threshold_bytes = 64;
            let rep_l2 = tier2_diff(Some(src_l_oi.as_ref()), src_r_oi.as_ref(), &opts_l2)
                .await
                .expect("l2 unpruned");
            prop_assert!(rep_l2.spill_triggered);
            prop_assert!(rep_l2.l2_spill_triggered);
            assert_five_mode_live_eq(&rep_normal_unpruned, &rep_l2, true);

            // (e) ForceNormal pruned vs disable_content_pruning = true
            let mut opts_pruned = base_opts.clone();
            opts_pruned.test_force_path = ScanPathOverride::ForceNormal;
            opts_pruned.disable_content_pruning = false;
            let rep_pruned = tier2_diff(Some(src_l_oi.as_ref()), src_r_oi.as_ref(), &opts_pruned)
                .await
                .expect("normal pruned");
            prop_assert!(rep_pruned.pruned_files + rep_pruned.pruned_row_groups > 0);
            assert_five_mode_live_eq(&rep_normal_unpruned, &rep_pruned, false);

            // (d) .snap v1 vs live (in-memory ForceNormal & windowed ForceOneCol + L2 spill)
            let mut snap_opts = SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::new(1024 * 1024)));
            snap_opts.key_columns = vec!["k1".to_owned(), "k2".to_owned()];
            snap_opts.ignore_columns = vec!["volatile_ignored".to_owned()];
            let snap_write_rep = write_snapshot(src_l_oi.as_ref(), &snap_opts)
                .await
                .expect("write v1 snap");

            let mut snap_diff_norm = base_opts.clone();
            snap_diff_norm.against_snap = Some(snap_path.clone());
            snap_diff_norm.test_force_path = ScanPathOverride::ForceNormal;
            let rep_snap_norm = tier2_diff(None, src_r_oi.as_ref(), &snap_diff_norm)
                .await
                .expect("snap normal");
            assert_five_mode_snap_matches_live(
                &rep_snap_norm,
                snap_write_rep.canonicalized_float_count,
                &rep_normal_unpruned,
            );

            let mut snap_diff_l2_one_col = base_opts;
            snap_diff_l2_one_col.against_snap = Some(snap_path);
            snap_diff_l2_one_col.budget = Arc::new(MemoryBudget::new(1024 * 1024));
            snap_diff_l2_one_col.force_spill = true;
            snap_diff_l2_one_col.l2_threshold_bytes = 64;
            snap_diff_l2_one_col.test_force_path = ScanPathOverride::ForceOneCol;
            snap_diff_l2_one_col.test_max_window_rows = Some(16);
            let rep_snap_l2 = tier2_diff(None, src_r_no_oi.as_ref(), &snap_diff_l2_one_col)
                .await
                .expect("snap one_col windowed l2");
            assert_five_mode_live_eq(&rep_snap_norm, &rep_snap_l2, true);
            Ok(())
        })?;
    }
}

#[tokio::test]
async fn skewed_over_2mib_l2_subpartition_and_on_dup_error_parity() {
    let dir = tempfile::tempdir().unwrap();
    let left_path = dir.path().join("left_skew.parquet");
    let right_path = dir.path().join("right_skew.parquet");
    let snap_path = dir.path().join("left_skew.snap");

    // 70_000 * 32 B = 2.24 MiB (> 2 MiB default L2 threshold if all in 1 bucket, or forced threshold).
    // Also test a real > 2 MiB single L1 bucket by finding keys sharing top byte 0x00 (or repeating/mining).
    let n = 75_000i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let left_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..n)),
            Arc::new(Int64Array::from_iter_values(0..n)),
        ],
    )
    .unwrap();
    let mut right_vals: Vec<i64> = (0..n).collect();
    right_vals[42] = -999; // 1 modified row
    let right_batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(0..n)),
            Arc::new(Int64Array::from(right_vals)),
        ],
    )
    .unwrap();

    for (p, b) in [(&left_path, &left_batch), (&right_path, &right_batch)] {
        let f = File::create(p).unwrap();
        let mut w = ArrowWriter::try_new(f, b.schema(), None).unwrap();
        w.write(b).unwrap();
        w.close().unwrap();
    }

    let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
    let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

    let mut ram_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
    ram_opts.key_columns = vec!["id".to_owned()];
    let ram_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &ram_opts)
        .await
        .unwrap();
    assert_eq!(
        (ram_rep.added, ram_rep.removed, ram_rep.modified),
        (0, 0, 1)
    );

    // At 1 MiB budget (state_limit = 640 KiB), 75k rows spill 2.4 MiB across 256 buckets,
    // and setting l2_threshold_bytes = 4096 triggers L2 [112..120] sub-partitioning on every bucket.
    let mut l2_opts = DiffOptions::with_budget(Arc::new(MemoryBudget::new(1024 * 1024)));
    l2_opts.key_columns = vec!["id".to_owned()];
    l2_opts.l2_threshold_bytes = 4096;
    let l2_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &l2_opts)
        .await
        .unwrap();
    assert!(l2_rep.spill_triggered);
    assert!(l2_rep.l2_spill_triggered);
    assert_reports_equivalent(&ram_rep, &l2_rep);

    // Also test OnDupPolicy::Error parity across all 3 paths (dup on Left and dup on Right)
    let dup_path = dir.path().join("dup.parquet");
    let uniq_path = dir.path().join("uniq.parquet");
    let d_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let dup_batch = RecordBatch::try_new(
        Arc::clone(&d_schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 2])),
            Arc::new(Int64Array::from(vec![10, 20, 21])),
        ],
    )
    .unwrap();
    let uniq_batch = RecordBatch::try_new(
        d_schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();
    for (p, b) in [(&dup_path, &dup_batch), (&uniq_path, &uniq_batch)] {
        let f = File::create(p).unwrap();
        let mut w = ArrowWriter::try_new(f, b.schema(), None).unwrap();
        w.write(b).unwrap();
        w.close().unwrap();
    }
    let dup_src = open_source(dup_path.to_str().unwrap()).await.unwrap();
    let uniq_src = open_source(uniq_path.to_str().unwrap()).await.unwrap();

    let mut snap_w = SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::default()));
    snap_w.key_columns = vec!["id".to_owned()];
    write_snapshot(dup_src.as_ref(), &snap_w).await.unwrap();

    for force_spill in [false, true] {
        let mut o = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
        o.key_columns = vec!["id".to_owned()];
        o.on_dup = OnDupPolicy::Error;
        o.force_spill = force_spill;

        // Dup on left
        let e1 = tier2_diff(Some(dup_src.as_ref()), uniq_src.as_ref(), &o)
            .await
            .unwrap_err();
        assert!(matches!(e1, LakeDiffError::InvalidContract(_)));

        // Dup on right
        let e2 = tier2_diff(Some(uniq_src.as_ref()), dup_src.as_ref(), &o)
            .await
            .unwrap_err();
        assert!(matches!(e2, LakeDiffError::InvalidContract(_)));
    }

    // Dup in .snap
    let mut o_snap = DiffOptions::with_budget(Arc::new(MemoryBudget::new(1024 * 1024)));
    o_snap.key_columns = vec!["id".to_owned()];
    o_snap.on_dup = OnDupPolicy::Error;
    o_snap.against_snap = Some(snap_path);
    let e3 = tier2_diff(None, uniq_src.as_ref(), &o_snap)
        .await
        .unwrap_err();
    assert!(matches!(e3, LakeDiffError::InvalidContract(_)));
}

#[derive(Debug)]
struct MockDuckLakeSource {
    uri: String,
    batches: Vec<(u32, RowOffsetOrigin, RecordBatch)>,
    diff_meta: DuckLakeDiffMetadata,
    snap_meta: TableSnapshotMeta,
    scan_calls: Arc<AtomicUsize>,
}

impl LakeSource for MockDuckLakeSource {
    fn uri_display(&self) -> &str {
        &self.uri
    }

    fn snapshot_meta(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<TableSnapshotMeta>> + Send + '_>> {
        Box::pin(async move { Ok(self.snap_meta.clone()) })
    }

    fn open_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<RecordBatch>>> {
        let mut rx = self.open_indexed_scan(opts)?;
        let (tx, out_rx) = mpsc::channel(8);
        tokio::spawn(async move {
            while let Some(res) = rx.recv().await {
                let _ = tx.send(res.map(|ib| ib.batch)).await;
            }
        });
        Ok(out_rx)
    }

    fn open_indexed_scan(&self, opts: ScanOptions) -> Result<mpsc::Receiver<Result<IndexedBatch>>> {
        self.scan_calls.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel(8);
        let mut emitted = Vec::new();
        for (file_idx, origin, batch) in &self.batches {
            if opts.skip_file_indices.contains(file_idx) {
                continue;
            }
            let projected_batch = if let Some(cols) = &opts.projected_columns {
                let mut fields = Vec::with_capacity(cols.len());
                let mut arrays = Vec::with_capacity(cols.len());
                for c in cols {
                    let idx = batch.schema().index_of(c).unwrap();
                    fields.push(batch.schema().field(idx).clone());
                    arrays.push(Arc::clone(batch.column(idx)));
                }
                RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
            } else {
                batch.clone()
            };
            emitted.push(IndexedBatch {
                file_idx: *file_idx,
                batch: projected_batch,
                row_offsets: origin.clone(),
            });
        }
        tokio::spawn(async move {
            for b in emitted {
                let _ = tx.send(Ok(b)).await;
            }
        });
        Ok(rx)
    }

    fn hydrate_rows(
        &self,
        requests: &[HydrationRequest],
        projected_columns: &[String],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>> {
        let reqs = requests.to_vec();
        let proj = projected_columns.to_vec();
        Box::pin(async move {
            let mut out = Vec::new();
            for req in reqs {
                for (file_idx, origin, batch) in &self.batches {
                    if *file_idx != req.file_idx {
                        continue;
                    }
                    let mut picked_indices = Vec::new();
                    let mut out_offsets = Vec::new();
                    for &off in &req.row_offsets {
                        for row_i in 0..batch.num_rows() {
                            if origin.row_offset(row_i) == off {
                                picked_indices.push(row_i as u32);
                                out_offsets.push(off);
                            }
                        }
                    }
                    if picked_indices.is_empty() {
                        continue;
                    }
                    let mut fields = Vec::with_capacity(proj.len());
                    let mut arrays = Vec::with_capacity(proj.len());
                    for c in &proj {
                        let idx = batch.schema().index_of(c).unwrap();
                        fields.push(batch.schema().field(idx).clone());
                        let col = batch.column(idx);
                        // Rebuild tiny single-slice array using take semantics for Int64/Utf8
                        let taken = take_rows_for_test(col.as_ref(), &picked_indices);
                        arrays.push(taken);
                    }
                    let sub = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap();
                    out.push(HydratedBatch {
                        file_idx: req.file_idx,
                        row_offsets: out_offsets,
                        batch: sub,
                    });
                }
            }
            Ok(out)
        })
    }

    fn ducklake_diff_metadata(&self) -> Option<&DuckLakeDiffMetadata> {
        Some(&self.diff_meta)
    }
}

fn take_rows_for_test(col: &dyn arrow_array::Array, indices: &[u32]) -> ArrayRef {
    match col.data_type() {
        DataType::Int64 => {
            let arr = col.as_any().downcast_ref::<Int64Array>().unwrap();
            Arc::new(Int64Array::from_iter(indices.iter().map(|&i| {
                (!arr.is_null(i as usize)).then(|| arr.value(i as usize))
            })))
        }
        DataType::Utf8 => {
            let arr = col.as_any().downcast_ref::<StringArray>().unwrap();
            Arc::new(StringArray::from_iter(indices.iter().map(|&i| {
                (!arr.is_null(i as usize)).then(|| arr.value(i as usize))
            })))
        }
        other => panic!("unexpected test type {other:?}"),
    }
}

#[tokio::test]
async fn ducklake_keyless_row_id_initial_default_and_tier0_pruning() {
    // 1. Keyless _ducklake_row_id + initial_default + Tier 0 O(1) pruning + 63-bit inlined RowLoc
    let left_schema = Arc::new(Schema::new(vec![Field::new("val", DataType::Utf8, true)]));
    let right_schema = Arc::new(Schema::new(vec![
        Field::new("val", DataType::Utf8, true),
        Field::new("added_col", DataType::Int64, true),
    ]));

    // File 0 (untouched across S1 and S2): row_ids [0, 1]
    let f0_left = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("_ducklake_row_id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![0, 1])),
            Arc::new(StringArray::from(vec![Some("same0"), Some("same1")])),
        ],
    )
    .unwrap();
    let f0_right = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("_ducklake_row_id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, true),
            Field::new("added_col", DataType::Int64, true),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![0, 1])),
            Arc::new(StringArray::from(vec![Some("same0"), Some("same1")])),
            Arc::new(Int64Array::from(vec![Some(77), Some(77)])),
        ],
    )
    .unwrap();

    // Inlined 63-bit row_id > 2^32 in Right (`(1 << 33) + 42`), modified from Left!
    let big_row_id = (1u64 << 33) + 42;
    let (inlined_fidx, inlined_off) = encode_inlined_row_loc(big_row_id).unwrap();
    assert!((inlined_fidx & INLINED_FILE_IDX_BIT) != 0);

    let f1_left = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("_ducklake_row_id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![big_row_id as i64])),
            Arc::new(StringArray::from(vec![Some("before")])),
        ],
    )
    .unwrap();
    let f1_right = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("_ducklake_row_id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, true),
            Field::new("added_col", DataType::Int64, true),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![big_row_id as i64])),
            Arc::new(StringArray::from(vec![Some("after")])),
            // Equals initial_default = 77 -> so ONLY `val` changed, NOT `added_col`!
            Arc::new(Int64Array::from(vec![Some(77)])),
        ],
    )
    .unwrap();

    let mut defaults_right = BTreeMap::new();
    defaults_right.insert("added_col".to_owned(), DefaultScalar::Int(77));

    let mut col_ids = BTreeMap::new();
    col_ids.insert("val".to_owned(), 1);
    col_ids.insert("added_col".to_owned(), 2);

    let left_src = MockDuckLakeSource {
        uri: "ducklake:sqlite:test.db@1".to_owned(),
        batches: vec![
            (0, RowOffsetOrigin::Contiguous(0), f0_left),
            (
                inlined_fidx,
                RowOffsetOrigin::Explicit(vec![inlined_off]),
                f1_left,
            ),
        ],
        diff_meta: DuckLakeDiffMetadata {
            catalog_version: "1.1".to_owned(),
            snapshot_id: 1,
            schema_version: 1,
            next_file_id: 1,
            table_id: 10,
            schema_name: "main".to_owned(),
            table_name: "t".to_owned(),
            is_latest_snapshot: false,
            supports_row_id_key: true,
            files: vec![DuckLakeDataFileDiffMeta {
                data_file_id: 100,
                file_idx: 0,
                file_path: "f0.parquet".to_owned(),
                delete_fingerprint: 0,
                partial_max: None,
                record_count: 2,
                row_id_start: Some(0),
                mapping_id: None,
                has_deletes: false,
            }],
            inlined_tables: vec![],
            file_column_stats: vec![],
            initial_defaults: BTreeMap::new(),
            column_ids: col_ids.clone(),
        },
        snap_meta: TableSnapshotMeta {
            uri: "ducklake:sqlite:test.db@1".to_owned(),
            schema_fields: vec![("val".to_owned(), "Utf8".to_owned())],
            arrow_schema: Some(left_schema),
            total_rows: 3,
            total_files: 1,
            files: vec![FileMeta {
                path: "f0.parquet".to_owned(),
                num_rows: 2,
                num_row_groups: 1,
                file_size_bytes: Some(128),
                row_groups: vec![],
                max_estimated_page_bytes: 0,
                max_estimated_page_column: None,
            }],
            max_rg_uncompressed_bytes: 0,
            est_row_bytes: 0,
            ..Default::default()
        },
        scan_calls: Arc::new(AtomicUsize::new(0)),
    };

    let right_src = MockDuckLakeSource {
        uri: "ducklake:sqlite:test.db@2".to_owned(),
        batches: vec![
            (0, RowOffsetOrigin::Contiguous(0), f0_right),
            (
                inlined_fidx,
                RowOffsetOrigin::Explicit(vec![inlined_off]),
                f1_right,
            ),
        ],
        diff_meta: DuckLakeDiffMetadata {
            catalog_version: "1.1".to_owned(),
            snapshot_id: 2,
            schema_version: 2,
            next_file_id: 1,
            table_id: 10,
            schema_name: "main".to_owned(),
            table_name: "t".to_owned(),
            is_latest_snapshot: true,
            supports_row_id_key: true,
            files: vec![DuckLakeDataFileDiffMeta {
                data_file_id: 100,
                file_idx: 0,
                file_path: "f0.parquet".to_owned(),
                delete_fingerprint: 0,
                partial_max: None,
                record_count: 2,
                row_id_start: Some(0),
                mapping_id: None,
                has_deletes: false,
            }],
            inlined_tables: vec![],
            file_column_stats: vec![],
            initial_defaults: defaults_right,
            column_ids: col_ids,
        },
        snap_meta: TableSnapshotMeta {
            uri: "ducklake:sqlite:test.db@2".to_owned(),
            schema_fields: vec![
                ("val".to_owned(), "Utf8".to_owned()),
                ("added_col".to_owned(), "Int64".to_owned()),
            ],
            arrow_schema: Some(right_schema),
            total_rows: 3,
            total_files: 1,
            files: vec![FileMeta {
                path: "f0.parquet".to_owned(),
                num_rows: 2,
                num_row_groups: 1,
                file_size_bytes: Some(128),
                row_groups: vec![],
                max_estimated_page_bytes: 0,
                max_estimated_page_column: None,
            }],
            max_rg_uncompressed_bytes: 0,
            est_row_bytes: 0,
            ..Default::default()
        },
        scan_calls: Arc::new(AtomicUsize::new(0)),
    };

    let mut opts = DiffOptions::with_budget(Arc::new(MemoryBudget::default()));
    opts.max_diff = Some(MaxDiffThreshold::parse("100%").unwrap());
    // Empty `key_columns` -> auto-select `_ducklake_row_id`!
    let rep = tier2_diff(Some(&left_src), &right_src, &opts)
        .await
        .unwrap();
    assert_eq!(rep.key_columns, vec!["_ducklake_row_id"]);
    assert_eq!(rep.pruned_files, 1);
    assert_eq!(rep.pruned_rows, 2);
    assert_eq!((rep.left_rows, rep.right_rows), (3, 3));
    assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 1));
    assert_eq!(rep.column_attribution.get("val").copied(), Some(1));
    assert_eq!(rep.column_attribution.get("added_col").copied(), None);
    assert_eq!(rep.outcome, ExitOutcome::Clean); // 1 <= 100%
    assert_eq!(rep.attribution_mode, AttributionMode::Exact);
}
