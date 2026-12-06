#![allow(clippy::unwrap_used)]
//! v0.7 contract rules: airlock (`forbid_regex`), conditional rules, exact column comparisons,
//! freshness, `sorted_by` and the duplicate-key ratchet.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int64Array, RecordBatch,
    StringArray, TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use lakediff_core::temporal::AsOf;
use lakediff_core::{LakeDiffError, MemoryBudget};
use lakediff_engine::report::{CheckReport, DuplicateKeySample, OrderedJsonMap, RuleResult};
use lakediff_engine::tier1_check::PrecomputedDuplicates;
use lakediff_engine::{CheckOptions, check};
use lakediff_source::open_source;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

const AS_OF: &str = "2026-12-06T00:00:00Z";

fn write_parquet(path: &Path, batch: &RecordBatch, row_group_size: usize) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(row_group_size))
        .build();
    let file = File::create(path).expect("create parquet");
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).expect("writer");
    writer.write(batch).expect("write");
    writer.close().expect("close");
}

fn batch(fields: Vec<(&str, DataType, bool)>, cols: Vec<ArrayRef>) -> RecordBatch {
    let schema = Arc::new(Schema::new(
        fields
            .into_iter()
            .map(|(n, t, nullable)| Field::new(n, t, nullable))
            .collect::<Vec<_>>(),
    ));
    RecordBatch::try_new(schema, cols).expect("batch")
}

fn utf8(vals: Vec<Option<&str>>) -> ArrayRef {
    Arc::new(StringArray::from(vals))
}

fn i64s(vals: Vec<Option<i64>>) -> ArrayRef {
    Arc::new(Int64Array::from(vals))
}

fn micros(rfc3339: &str) -> i64 {
    let ns = lakediff_core::temporal::AsOf::parse(rfc3339)
        .expect("rfc3339")
        .epoch_ns;
    i64::try_from(ns / 1_000).expect("micros fit i64")
}

fn ts_utc(vals: Vec<Option<i64>>) -> ArrayRef {
    Arc::new(TimestampMicrosecondArray::from(vals).with_timezone("UTC"))
}

fn ts_type() -> DataType {
    DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
}

fn dec(vals: Vec<Option<i128>>) -> ArrayRef {
    Arc::new(
        Decimal128Array::from(vals)
            .with_precision_and_scale(38, 18)
            .expect("decimal"),
    )
}

async fn run_check_full(
    source_path: &Path,
    contract: &str,
    as_of: Option<&str>,
    budget: Arc<MemoryBudget>,
    precomputed: Option<PrecomputedDuplicates>,
) -> Result<CheckReport, LakeDiffError> {
    let cdir = tempfile::tempdir().expect("tempdir");
    let contract_path = cdir.path().join("contract.toml");
    fs::write(&contract_path, contract).expect("write contract");
    let src = open_source(source_path.to_str().expect("utf8 path"))
        .await
        .expect("open source");
    check(
        src.as_ref(),
        &CheckOptions {
            contract_path: Some(contract_path),
            contract_object: None,
            baseline: None,
            save_profile: None,
            budget,
            vector_columns: Vec::new(),
            as_of: as_of.map(|a| AsOf::parse(a).expect("as_of")),
            precomputed_duplicates: precomputed,
        },
    )
    .await
}

async fn run_check(source_path: &Path, contract: &str) -> CheckReport {
    run_check_full(
        source_path,
        contract,
        Some(AS_OF),
        Arc::new(MemoryBudget::default()),
        None,
    )
    .await
    .expect("check")
}

/// Canonical JSON for byte-comparison across runs (the contract temp path differs per run).
fn canon(report: &CheckReport) -> String {
    let mut v = serde_json::to_value(report).unwrap();
    v["contract_path"] = serde_json::Value::Null;
    serde_json::to_string(&v).unwrap()
}

fn rules_by_id<'a>(report: &'a CheckReport, id: &str) -> Vec<&'a RuleResult> {
    report.rules.iter().filter(|r| r.rule_id == id).collect()
}

fn rule<'a>(report: &'a CheckReport, id: &str) -> &'a RuleResult {
    let found = rules_by_id(report, id);
    assert_eq!(
        found.len(),
        1,
        "expected exactly one `{id}` rule, got {:?}",
        report
            .rules
            .iter()
            .map(|r| (&r.rule_id, &r.column))
            .collect::<Vec<_>>()
    );
    found[0]
}

fn rule_named<'a>(report: &'a CheckReport, id: &str, name: &str) -> &'a RuleResult {
    let needle = format!("`{name}`");
    let found: Vec<&RuleResult> = report
        .rules
        .iter()
        .filter(|r| r.rule_id == id && r.message.contains(&needle))
        .collect();
    assert_eq!(found.len(), 1, "rule `{id}` for `{name}` not unique/found");
    found[0]
}

fn sample_rows(r: &RuleResult) -> Vec<u64> {
    r.violation_samples.iter().map(|s| s.row).collect()
}

fn sample_values(r: &RuleResult) -> Vec<Option<String>> {
    r.violation_samples
        .iter()
        .map(|s| s.value.clone())
        .collect()
}

// ---------------------------------------------------------------------------------------------
// forbid_regex (airlock)
// ---------------------------------------------------------------------------------------------

fn airlock_dataset(dir: &Path) -> PathBuf {
    let path = dir.join("notes.parquet");
    let b = batch(
        vec![("note", DataType::Utf8, true)],
        vec![utf8(vec![
            Some("ok"),
            Some("contact bob@example.com now"),
            Some("visit SW1A 1AA today"),
            Some("fine"),
            Some("a@b.co and EC1A 1BB"),
            None,
        ])],
    );
    write_parquet(&path, &b, 2);
    path
}

const AIRLOCK_PATTERNS: &str = r#"forbid_regex = ['[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', '\b[A-Z]{1,2}[0-9][0-9A-Z]? [0-9][A-Z]{2}\b']"#;

#[tokio::test]
async fn forbid_regex_detects_email_and_postcode_with_locations() {
    let dir = tempfile::tempdir().unwrap();
    let path = airlock_dataset(dir.path());
    let report = run_check(&path, &format!("[columns.note]\n{AIRLOCK_PATTERNS}\n")).await;
    let r = rule(&report, "contract.forbid_regex");
    assert!(!r.passed);
    assert_eq!(r.failed_count, 3, "each offending row counted once");
    assert_eq!(r.column.as_deref(), Some("note"));
    assert!(!r.redacted);
    assert_eq!(sample_rows(r), vec![1, 2, 4]);
    let patterns: Vec<_> = r
        .violation_samples
        .iter()
        .map(|s| s.pattern_index)
        .collect();
    // row 4 matches both patterns: the first matching pattern wins.
    assert_eq!(patterns, vec![Some(0), Some(1), Some(0)]);
    assert_eq!(
        sample_values(r),
        vec![
            Some("contact bob@example.com now".to_owned()),
            Some("visit SW1A 1AA today".to_owned()),
            Some("a@b.co and EC1A 1BB".to_owned()),
        ]
    );
    assert!(r.violation_samples.iter().all(|s| {
        s.file
            .as_deref()
            .is_some_and(|f| f.ends_with("notes.parquet"))
    }));
    // Messages carry counts only, never cell text.
    assert!(!r.message.contains("example.com"));
}

#[tokio::test]
async fn redact_samples_never_leaks_matched_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = airlock_dataset(dir.path());
    let report = run_check(
        &path,
        &format!("[columns.note]\nredact_samples = true\n{AIRLOCK_PATTERNS}\nregex = '^zzz'\nallowed_values = [\"only\"]\n"),
    )
    .await;
    let r = rule(&report, "contract.forbid_regex");
    assert_eq!(r.failed_count, 3);
    assert!(r.redacted);
    assert_eq!(
        sample_rows(r),
        vec![1, 2, 4],
        "locations are still reported"
    );
    assert!(r.violation_samples.iter().all(|s| s.value.is_none()));
    let json = serde_json::to_string(&report).unwrap();
    for needle in [
        "bob@example",
        "example.com",
        "SW1A",
        "EC1A",
        "a@b.co",
        "1AA",
    ] {
        assert!(
            !json.contains(needle),
            "redacted report leaked `{needle}`: {json}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// conditional rules
// ---------------------------------------------------------------------------------------------

fn conditional_dataset(dir: &Path) -> PathBuf {
    let path = dir.join("cond.parquet");
    let b = batch(
        vec![
            ("kind", DataType::Utf8, true),
            ("note", DataType::Utf8, true),
            ("code", DataType::Utf8, true),
            ("amount", DataType::Int64, true),
        ],
        vec![
            utf8(vec![
                Some("a"),
                Some("a"),
                Some("b"),
                Some("b"),
                Some("c"),
                None,
                Some("a"),
                Some("b"),
            ]),
            utf8(vec![
                None,
                Some("x"),
                None,
                Some("y"),
                Some("z"),
                None,
                Some(""),
                Some("w"),
            ]),
            utf8(vec![
                Some("C1"),
                None,
                Some("C2"),
                Some("  "),
                Some("C4"),
                Some("C5"),
                Some("bad!"),
                Some("C8"),
            ]),
            i64s(vec![
                Some(5),
                Some(9_007_199_254_740_993),
                Some(7),
                Some(-1),
                Some(100),
                Some(3),
                Some(50),
                Some(9_007_199_254_740_992),
            ]),
        ],
    );
    write_parquet(&path, &b, 3);
    path
}

const CONDITIONAL_CONTRACT: &str = r#"
[[conditional_rules]]
name = "a_no_note"
when_column = "kind"
when_eq = "a"
target_column = "note"
must_be_null = true

[[conditional_rules]]
name = "ab_has_code"
when_column = "kind"
when_in = ["a", "b"]
target_column = "code"
not_null = true

[[conditional_rules]]
name = "known_kind_code_quality"
when_column = "kind"
when_not_null = true
target_column = "code"
forbid_blank = true
regex = '^C[0-9]+$'

[[conditional_rules]]
name = "b_amount_range"
when_column = "kind"
when_eq = "b"
target_column = "amount"
min = 0
max = 9007199254740992

[[conditional_rules]]
name = "a_amount_cap"
when_column = "kind"
when_eq = "a"
target_column = "amount"
max = 9007199254740992

[[conditional_rules]]
name = "c_note_allowed"
when_column = "kind"
when_eq = "c"
target_column = "note"
allowed_values = ["q"]

[[conditional_rules]]
name = "a_code_airlock"
when_column = "kind"
when_eq = "a"
target_column = "code"
forbid_regex = ["bad", "!"]

[[conditional_rules]]
name = "amount_100_no_note"
when_column = "amount"
when_eq = 100
target_column = "note"
must_be_null = true
"#;

#[tokio::test]
async fn conditional_rules_every_condition_and_predicate() {
    let dir = tempfile::tempdir().unwrap();
    let path = conditional_dataset(dir.path());
    let report = run_check(&path, CONDITIONAL_CONTRACT).await;

    let r = rule_named(&report, "contract.conditional.must_be_null", "a_no_note");
    assert_eq!(r.failed_count, 2);
    assert_eq!(r.column.as_deref(), Some("note"));
    assert_eq!(sample_rows(r), vec![1, 6]);
    assert_eq!(
        sample_values(r),
        vec![Some("x".to_owned()), Some(String::new())]
    );

    let r = rule_named(&report, "contract.conditional.not_null", "ab_has_code");
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![1]);
    assert_eq!(sample_values(r), vec![None]);

    let r = rule_named(
        &report,
        "contract.conditional.forbid_blank",
        "known_kind_code_quality",
    );
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![3]);
    let r = rule_named(
        &report,
        "contract.conditional.regex",
        "known_kind_code_quality",
    );
    assert_eq!(r.failed_count, 2);
    assert_eq!(sample_rows(r), vec![3, 6]);

    let r = rule_named(&report, "contract.conditional.min", "b_amount_range");
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![3]);
    let r = rule_named(&report, "contract.conditional.max", "b_amount_range");
    assert!(r.passed, "2^53 itself is within max");

    // 9007199254740993 > 9007199254740992 is invisible to f64 but must fail exactly.
    let r = rule_named(&report, "contract.conditional.max", "a_amount_cap");
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![1]);
    assert_eq!(sample_values(r), vec![Some("9007199254740993".to_owned())]);

    let r = rule_named(
        &report,
        "contract.conditional.allowed_values",
        "c_note_allowed",
    );
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![4]);

    let r = rule_named(
        &report,
        "contract.conditional.forbid_regex",
        "a_code_airlock",
    );
    assert_eq!(r.failed_count, 1);
    assert_eq!(r.violation_samples[0].pattern_index, Some(0));
    assert_eq!(r.violation_samples[0].row, 6);

    let r = rule_named(
        &report,
        "contract.conditional.must_be_null",
        "amount_100_no_note",
    );
    assert_eq!(
        r.failed_count, 1,
        "when_eq on an Int64 column uses the exact display"
    );
    assert_eq!(sample_rows(r), vec![4]);
}

#[tokio::test]
async fn conditional_rule_target_redaction_hides_values() {
    let dir = tempfile::tempdir().unwrap();
    let path = conditional_dataset(dir.path());
    let report = run_check(
        &path,
        r#"
[columns.note]
redact_samples = true

[[conditional_rules]]
name = "a_no_note"
when_column = "kind"
when_eq = "a"
target_column = "note"
must_be_null = true
"#,
    )
    .await;
    let r = rule(&report, "contract.conditional.must_be_null");
    assert_eq!(r.failed_count, 2);
    assert!(r.redacted);
    assert_eq!(sample_rows(r), vec![1, 6]);
    assert!(r.violation_samples.iter().all(|s| s.value.is_none()));
}

#[tokio::test]
async fn missing_rule_columns_reuse_missing_column_rule() {
    let dir = tempfile::tempdir().unwrap();
    let path = conditional_dataset(dir.path());
    let report = run_check(
        &path,
        r#"
[table]
primary_key = ["nope_pk"]
sorted_by = ["nope_sort"]

[[column_comparisons]]
left = "amount"
op = "lte"
right = "nope_cmp"

[[conditional_rules]]
name = "x"
when_column = "kind"
when_eq = "a"
target_column = "nope_target"
not_null = true
"#,
    )
    .await;
    let missing: Vec<&str> = rules_by_id(&report, "contract.missing_column")
        .iter()
        .filter_map(|r| r.column.as_deref())
        .collect();
    for want in ["nope_pk", "nope_sort", "nope_cmp", "nope_target"] {
        assert!(missing.contains(&want), "missing `{want}` in {missing:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// column comparisons
// ---------------------------------------------------------------------------------------------

fn comparison_dataset(dir: &Path) -> PathBuf {
    let path = dir.join("cmp.parquet");
    let day = 20_000_i32;
    let day_us = i64::from(day) * 86_400_000_000;
    let b = batch(
        vec![
            ("big_l", DataType::Int64, true),
            ("big_r", DataType::Int64, true),
            ("dec_a", DataType::Decimal128(38, 18), true),
            ("dec_b", DataType::Decimal128(38, 18), true),
            ("d", DataType::Date32, true),
            ("ts", ts_type(), true),
            ("fl", DataType::Float64, true),
            ("name", DataType::Utf8, true),
            ("flag", DataType::Boolean, true),
        ],
        vec![
            i64s(vec![Some(9_007_199_254_740_993), Some(1), None, Some(5)]),
            i64s(vec![Some(9_007_199_254_740_992), Some(1), Some(7), None]),
            dec(vec![
                Some(1_000_000_000_000_000_001),
                Some(5),
                Some(7),
                None,
            ]),
            dec(vec![
                Some(1_000_000_000_000_000_000),
                Some(5),
                Some(8),
                None,
            ]),
            Arc::new(Date32Array::from(vec![
                Some(day),
                Some(day),
                Some(day),
                None,
            ])),
            ts_utc(vec![Some(day_us), Some(day_us - 1), Some(day_us + 1), None]),
            Arc::new(Float64Array::from(vec![
                Some(9_007_199_254_740_992.0),
                Some(f64::NAN),
                Some(0.5),
                Some(4.5),
            ])),
            utf8(vec![Some("a"), Some("b"), Some("c"), Some("d")]),
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(false),
                None,
                Some(true),
            ])),
        ],
    );
    write_parquet(&path, &b, 2);
    path
}

#[tokio::test]
async fn column_comparisons_are_exact_and_null_aware() {
    let dir = tempfile::tempdir().unwrap();
    let path = comparison_dataset(dir.path());
    let report = run_check(
        &path,
        r#"
[[column_comparisons]]
name = "int_exact"
left = "big_l"
op = "lte"
right = "big_r"

[[column_comparisons]]
name = "int_strict_nulls"
left = "big_l"
op = "lte"
right = "big_r"
allow_either_null = false

[[column_comparisons]]
name = "dec_lte"
left = "dec_a"
op = "lte"
right = "dec_b"

[[column_comparisons]]
name = "dec_neq"
left = "dec_a"
op = "neq"
right = "dec_b"

[[column_comparisons]]
name = "date_vs_ts"
left = "d"
op = "lte"
right = "ts"

[[column_comparisons]]
name = "date_eq_ts"
left = "d"
op = "eq"
right = "ts"
allow_either_null = false

[[column_comparisons]]
name = "int_gt_float"
left = "big_l"
op = "gt"
right = "fl"

[[column_comparisons]]
name = "nan_violates"
left = "fl"
op = "lte"
right = "big_r"

[[column_comparisons]]
name = "text_vs_int"
left = "name"
op = "eq"
right = "big_l"

[[column_comparisons]]
name = "date_vs_int"
left = "d"
op = "lt"
right = "big_l"

"#,
    )
    .await;

    // 2^53+1 <= 2^53 is false exactly (f64 would call them equal).
    let r = rule_named(&report, "contract.column_comparison", "int_exact");
    assert_eq!(r.column.as_deref(), Some("int_exact"));
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![0]);
    let r = rule_named(&report, "contract.column_comparison", "int_strict_nulls");
    assert_eq!(
        r.failed_count, 3,
        "row 0 plus the two rows with a null side"
    );
    assert_eq!(sample_rows(r), vec![0, 2, 3]);

    // Decimal128(38,18) values differing at the 18th fractional digit.
    let r = rule_named(&report, "contract.column_comparison", "dec_lte");
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![0]);
    let r = rule_named(&report, "contract.column_comparison", "dec_neq");
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![1], "equal decimals violate `!=`");

    // Date32 vs Timestamp(us, UTC): row1 ts is 1us before midnight => d <= ts fails.
    let r = rule_named(&report, "contract.column_comparison", "date_vs_ts");
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![1]);
    let r = rule_named(&report, "contract.column_comparison", "date_eq_ts");
    assert_eq!(
        r.failed_count, 3,
        "rows 1,2 differ by 1us; row 3 has a null side"
    );

    // Int64 2^53+1 > Float64 2^53 holds exactly (row 0); the only violation is the NaN row.
    let r = rule_named(&report, "contract.column_comparison", "int_gt_float");
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![1]);

    // NaN on either side is a violation.
    let r = rule_named(&report, "contract.column_comparison", "nan_violates");
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![1]);

    // Incompatible type families fail with failed_count 1 before scanning.
    for name in ["text_vs_int", "date_vs_int"] {
        let r = rule_named(&report, "contract.column_comparison", name);
        assert!(!r.passed);
        assert_eq!(r.failed_count, 1);
        assert!(
            r.message.contains("incompatible type families"),
            "{}",
            r.message
        );
    }
}

// ---------------------------------------------------------------------------------------------
// freshness
// ---------------------------------------------------------------------------------------------

fn freshness_dataset(dir: &Path) -> PathBuf {
    let path = dir.join("fresh.parquet");
    let b = batch(
        vec![
            ("event_ts", ts_type(), true),
            ("future_ts", ts_type(), true),
            ("event_day", DataType::Date32, true),
            ("empty_ts", ts_type(), true),
            ("label", DataType::Utf8, true),
        ],
        vec![
            ts_utc(vec![
                Some(micros("2026-12-05T12:00:00Z")),
                Some(micros("2026-12-01T00:00:00Z")),
            ]),
            ts_utc(vec![
                Some(micros("2026-12-06T00:00:00Z")),
                Some(micros("2026-12-06T00:00:00.000001Z")),
            ]),
            Arc::new(Date32Array::from(vec![
                Some(20_788), // 2026-12-01
                Some(20_792), // 2026-12-05
            ])),
            ts_utc(vec![None, None]),
            utf8(vec![Some("a"), Some("b")]),
        ],
    );
    write_parquet(&path, &b, 1);
    path
}

#[tokio::test]
async fn freshness_max_age_days_is_exact_at_the_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let path = freshness_dataset(dir.path());
    // newest event is exactly 0.5 days before as_of: boundary passes, anything tighter fails.
    for (days, pass) in [(1.0, true), (0.5, true), (0.499, false), (0.25, false)] {
        let report = run_check(
            &path,
            &format!("[columns.event_ts]\nmax_age_days = {days}\n"),
        )
        .await;
        let r = rule(&report, "contract.max_age_days");
        assert_eq!(r.passed, pass, "max_age_days={days}: {}", r.message);
        assert_eq!(r.failed_count, u64::from(!pass));
    }
}

#[tokio::test]
async fn freshness_forbid_future_and_date_bounds() {
    let dir = tempfile::tempdir().unwrap();
    let path = freshness_dataset(dir.path());
    let report = run_check(
        &path,
        r#"
[columns.future_ts]
forbid_future = true

[columns.event_ts]
min_date = "2026-12-01"
max_date = "2026-12-05"

[columns.event_day]
min_date = "2026-12-02"
max_date = "2026-12-04T23:59:59Z"
"#,
    )
    .await;
    let r = rule(&report, "contract.forbid_future");
    assert_eq!(r.failed_count, 1, "only the value 1us after as_of");
    assert_eq!(sample_rows(r), vec![1]);

    let mins = rules_by_id(&report, "contract.min_date");
    let maxs = rules_by_id(&report, "contract.max_date");
    assert_eq!(mins.len(), 2);
    assert_eq!(maxs.len(), 2);
    let by_col = |rs: &[&RuleResult], col: &str| {
        rs.iter()
            .find(|r| r.column.as_deref() == Some(col))
            .map(|r| r.failed_count)
    };
    // event_ts: 2026-12-05T12:00 > max_date 2026-12-05T00:00 (1), min fine.
    assert_eq!(by_col(&mins, "event_ts"), Some(0));
    assert_eq!(by_col(&maxs, "event_ts"), Some(1));
    // event_day: 2026-12-01 < min_date (1); 2026-12-05 > max (1).
    assert_eq!(by_col(&mins, "event_day"), Some(1));
    assert_eq!(by_col(&maxs, "event_day"), Some(1));
}

#[tokio::test]
async fn freshness_unknown_and_non_temporal_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let path = freshness_dataset(dir.path());
    let report = run_check(
        &path,
        r#"
[columns.empty_ts]
max_age_days = 30.0

[columns.label]
min_date = "2020-01-01"
"#,
    )
    .await;
    let r = rule(&report, "contract.max_age_days");
    assert!(!r.passed);
    assert!(r.message.contains("freshness unknown"), "{}", r.message);
    let t = rule(&report, "contract.temporal_type");
    assert!(!t.passed);
    assert_eq!(t.column.as_deref(), Some("label"));
}

#[tokio::test]
async fn relative_freshness_requires_as_of_before_scanning() {
    let dir = tempfile::tempdir().unwrap();
    let path = freshness_dataset(dir.path());
    for body in [
        "[columns.event_ts]\nmax_age_days = 3.0\n",
        "[columns.event_ts]\nforbid_future = true\n",
    ] {
        let err = run_check_full(&path, body, None, Arc::new(MemoryBudget::default()), None)
            .await
            .expect_err("must fail without --as-of");
        match err {
            LakeDiffError::InvalidContract(msg) => assert!(msg.contains("--as-of"), "{msg}"),
            other => panic!("expected InvalidContract, got {other:?}"),
        }
    }
    // min_date / max_date do not need --as-of.
    let ok = run_check_full(
        &path,
        "[columns.event_ts]\nmin_date = \"2026-01-01\"\n",
        None,
        Arc::new(MemoryBudget::default()),
        None,
    )
    .await
    .expect("min_date does not need as_of");
    assert!(rule(&ok, "contract.min_date").passed);
}

// ---------------------------------------------------------------------------------------------
// sorted_by
// ---------------------------------------------------------------------------------------------

fn sorted_file(path: &Path, vals: Vec<Option<i64>>, rg: usize) {
    let b = batch(vec![("k", DataType::Int64, true)], vec![i64s(vals)]);
    write_parquet(path, &b, rg);
}

#[tokio::test]
async fn sorted_by_passes_on_ordered_data_across_row_groups() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s.parquet");
    sorted_file(&path, (0..40).map(Some).collect(), 7);
    let report = run_check(&path, "[table]\nsorted_by = [\"k\"]\n").await;
    let r = rule(&report, "contract.sorted_by");
    assert!(r.passed, "{}", r.message);
    assert_eq!(r.column.as_deref(), Some("k"));
}

#[tokio::test]
async fn sorted_by_detects_inversion_inside_a_row_group() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s.parquet");
    sorted_file(
        &path,
        [1, 2, 3, 2, 5, 6].into_iter().map(Some).collect(),
        100,
    );
    let report = run_check(&path, "[table]\nsorted_by = [\"k\"]\n").await;
    let r = rule(&report, "contract.sorted_by");
    assert!(!r.passed);
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![3]);
}

#[tokio::test]
async fn sorted_by_detects_inversion_across_a_row_group_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s.parquet");
    sorted_file(
        &path,
        [1, 2, 3, 4, 3, 6, 7, 8].into_iter().map(Some).collect(),
        4,
    );
    let report = run_check(&path, "[table]\nsorted_by = [\"k\"]\n").await;
    let r = rule(&report, "contract.sorted_by");
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![4]);
}

#[tokio::test]
async fn sorted_by_detects_inversion_across_files() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("table");
    sorted_file(
        &root.join("part-0.parquet"),
        [1, 2, 3].into_iter().map(Some).collect(),
        2,
    );
    sorted_file(
        &root.join("part-1.parquet"),
        [2, 5].into_iter().map(Some).collect(),
        2,
    );
    let report = run_check(&root, "[table]\nsorted_by = [\"k\"]\n").await;
    let r = rule(&report, "contract.sorted_by");
    assert_eq!(r.failed_count, 1);
    assert_eq!(sample_rows(r), vec![0]);
    assert!(
        r.violation_samples[0]
            .file
            .as_deref()
            .is_some_and(|f| f.ends_with("part-1.parquet")),
        "{:?}",
        r.violation_samples
    );
}

#[tokio::test]
async fn sorted_by_nulls_first_and_last() {
    let dir = tempfile::tempdir().unwrap();
    let nulls_last = dir.path().join("last.parquet");
    sorted_file(&nulls_last, vec![Some(1), Some(2), None], 2);
    let nulls_first = dir.path().join("first.parquet");
    sorted_file(&nulls_first, vec![None, Some(1), Some(2)], 2);

    for (path, order, pass) in [
        (&nulls_last, "last", true),
        (&nulls_last, "first", false),
        (&nulls_first, "first", true),
        (&nulls_first, "last", false),
    ] {
        let report = run_check(
            path,
            &format!("[table]\nsorted_by = [\"k\"]\nnulls_order = \"{order}\"\n"),
        )
        .await;
        let r = rule(&report, "contract.sorted_by");
        assert_eq!(r.passed, pass, "{path:?} nulls {order}: {}", r.message);
        assert_eq!(r.failed_count, u64::from(!pass));
    }
    // default is nulls last
    let report = run_check(&nulls_last, "[table]\nsorted_by = [\"k\"]\n").await;
    assert!(rule(&report, "contract.sorted_by").passed);
}

#[tokio::test]
async fn sorted_by_multi_column_is_lexicographic_and_deterministic() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("table");
    for part in 0..6_i64 {
        let n = 50_i64;
        let a: Vec<Option<i64>> = (0..n).map(|i| Some(part * 10 + i / 5)).collect();
        let c: Vec<Option<&str>> = (0..n)
            .map(|i| Some(["a", "b", "c", "d", "e"][(i % 5) as usize]))
            .collect();
        let b = batch(
            vec![("a", DataType::Int64, true), ("c", DataType::Utf8, true)],
            vec![i64s(a), utf8(c)],
        );
        write_parquet(&root.join(format!("part-{part}.parquet")), &b, 7);
    }
    let contract = "[table]\nsorted_by = [\"a\", \"c\"]\n";
    let first = run_check(&root, contract).await;
    assert!(rule(&first, "contract.sorted_by").passed);
    for _ in 0..4 {
        let again = run_check(&root, contract).await;
        assert_eq!(canon(&first), canon(&again));
    }

    // Break one boundary between two files and one inside a row group.
    let bad_root = dir.path().join("bad");
    for part in 0..6_i64 {
        let mut a: Vec<Option<i64>> = (0..50).map(|i| Some(part * 10 + i / 5)).collect();
        if part == 3 {
            a[20] = Some(0); // inside a row group (and breaks the next boundary too)
        }
        let c: Vec<Option<&str>> = (0..50)
            .map(|i| Some(["a", "b", "c", "d", "e"][(i % 5) as usize]))
            .collect();
        let b = batch(
            vec![("a", DataType::Int64, true), ("c", DataType::Utf8, true)],
            vec![i64s(a), utf8(c)],
        );
        write_parquet(&bad_root.join(format!("part-{part}.parquet")), &b, 7);
    }
    let r1 = run_check(&bad_root, contract).await;
    let r = rule(&r1, "contract.sorted_by");
    assert!(!r.passed);
    assert_eq!(r.failed_count, 1, "only the row that drops back to 0");
    assert_eq!(sample_rows(r), vec![20]);
    for _ in 0..4 {
        let again = run_check(&bad_root, contract).await;
        assert_eq!(canon(&r1), canon(&again));
    }
}

// ---------------------------------------------------------------------------------------------
// duplicate keys / primary_key ratchet
// ---------------------------------------------------------------------------------------------

fn id_file(path: &Path, ids: Vec<i64>, rg: usize) {
    let b = batch(
        vec![("id", DataType::Int64, false)],
        vec![i64s(ids.into_iter().map(Some).collect())],
    );
    write_parquet(path, &b, rg);
}

#[tokio::test]
async fn primary_key_ratchet_passes_within_threshold_and_fails_above() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pk.parquet");
    let mut ids: Vec<i64> = (0..98).collect();
    ids.extend([5, 6]); // 2 excess rows of 100 = 2%
    id_file(&path, ids, 16);

    let ok = run_check(
        &path,
        "[table]\nprimary_key = [\"id\"]\nmax_duplicate_key_pct = 2.5\n",
    )
    .await;
    let r = rule(&ok, "contract.primary_key");
    assert!(r.passed, "{}", r.message);
    assert_eq!(r.failed_count, 0);
    let stats = r.duplicate_stats.as_ref().expect("stats");
    assert_eq!(stats.duplicate_pk_rows, 2);
    assert_eq!(stats.participating_rows, 4);
    assert_eq!(stats.distinct_duplicate_keys, 2);
    assert_eq!(stats.total_rows, 100);
    assert!((stats.observed_pct - 2.0).abs() < 1e-12);
    assert_eq!(stats.max_duplicate_key_pct, Some(2.5));
    assert!(!stats.reused_from_diff);
    assert_eq!(stats.key_columns, vec!["id".to_owned()]);
    assert_eq!(r.duplicate_key_samples.len(), 2);

    let fail = run_check(
        &path,
        "[table]\nprimary_key = [\"id\"]\nmax_duplicate_key_pct = 1.5\n",
    )
    .await;
    let r = rule(&fail, "contract.primary_key");
    assert!(!r.passed);
    assert_eq!(r.failed_count, 2);

    // strict default: any duplicate fails.
    let strict = run_check(&path, "[table]\nprimary_key = [\"id\"]\n").await;
    let r = rule(&strict, "contract.primary_key");
    assert!(!r.passed);
    assert_eq!(
        r.duplicate_stats.as_ref().unwrap().max_duplicate_key_pct,
        Some(0.0)
    );
}

#[tokio::test]
async fn excess_vs_participating_and_sample_ordering_and_limit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pk.parquet");
    let mut ids: Vec<i64> = (100..140).collect();
    ids.extend([7, 7, 7, 9, 9]); // key 7 x3, key 9 x2 (7 and 9 only appear in the extras)
    ids.extend([100, 100]); // 100 x3 total
    id_file(&path, ids, 8);

    let report = run_check(
        &path,
        "[table]\nprimary_key = [\"id\"]\nmax_duplicate_key_pct = 50.0\n",
    )
    .await;
    let r = rule(&report, "contract.primary_key");
    let s = r.duplicate_stats.as_ref().unwrap();
    // 7: 3 rows, 9: 2 rows, 100: 3 rows => excess 2+1+2 = 5, participating 8, distinct 3.
    assert_eq!(s.duplicate_pk_rows, 5);
    assert_eq!(s.participating_rows, 8);
    assert_eq!(s.distinct_duplicate_keys, 3);
    let counts: Vec<u64> = r.duplicate_key_samples.iter().map(|d| d.count).collect();
    assert_eq!(counts, vec![3, 3, 2], "count desc");
    // equal counts are ordered by hash asc: deterministic across runs
    let again = run_check(
        &path,
        "[table]\nprimary_key = [\"id\"]\nmax_duplicate_key_pct = 50.0\n",
    )
    .await;
    assert_eq!(canon(&report), canon(&again));

    let limited = run_check(
        &path,
        "[table]\nprimary_key = [\"id\"]\nmax_duplicate_key_pct = 50.0\nduplicate_key_sample_limit = 1\n",
    )
    .await;
    let r = rule(&limited, "contract.primary_key");
    assert_eq!(r.duplicate_key_samples.len(), 1);
    assert_eq!(r.duplicate_key_samples[0].count, 3);

    let none = run_check(
        &path,
        "[table]\nprimary_key = [\"id\"]\nmax_duplicate_key_pct = 50.0\nduplicate_key_sample_limit = 0\n",
    )
    .await;
    let r = rule(&none, "contract.primary_key");
    assert!(r.duplicate_key_samples.is_empty());
    assert_eq!(r.duplicate_stats.as_ref().unwrap().duplicate_pk_rows, 5);
}

#[tokio::test]
async fn composite_key_samples_serialize_exact_int_and_decimal() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ck.parquet");
    let big = 9_007_199_254_740_993_i64;
    let dec_v = 1_000_000_000_000_000_001_i128; // 1.000000000000000001
    let b = batch(
        vec![
            ("a", DataType::Int64, false),
            ("d", DataType::Decimal128(38, 18), false),
            ("x", DataType::Utf8, true),
        ],
        vec![
            i64s(vec![
                Some(big),
                Some(big),
                Some(big),
                Some(big - 1),
                Some(1),
            ]),
            dec(vec![
                Some(dec_v),
                Some(dec_v),
                Some(dec_v),
                Some(dec_v),
                Some(dec_v - 1),
            ]),
            utf8(vec![Some("p"), Some("q"), Some("r"), Some("s"), Some("t")]),
        ],
    );
    write_parquet(&path, &b, 2);

    // composite_unique keeps strict semantics without a ratchet.
    let report = run_check(&path, "[table]\ncomposite_unique = [[\"a\", \"d\"]]\n").await;
    let r = rule(&report, "contract.composite_unique");
    assert!(!r.passed);
    assert_eq!(r.failed_count, 2);
    let s = r.duplicate_stats.as_ref().unwrap();
    assert_eq!((s.duplicate_pk_rows, s.participating_rows), (2, 3));
    assert_eq!(r.duplicate_key_samples.len(), 1);
    let sample = &r.duplicate_key_samples[0];
    assert_eq!(sample.count, 3);
    assert_eq!(sample.key.0[0].0, "a");
    assert_eq!(sample.key.0[1].0, "d");
    assert_eq!(sample.key.0[0].1.as_i64(), Some(big));
    assert_eq!(sample.key.0[1].1.as_str(), Some("1.000000000000000001"));
    let json = serde_json::to_string(&report).unwrap();
    assert!(
        json.contains(r#""a":9007199254740993"#),
        "exact integer literal missing: {json}"
    );
    assert!(json.contains(r#""d":"1.000000000000000001""#), "{json}");

    // With a ratchet and no primary_key, the threshold applies to composite_unique groups.
    let ratchet = run_check(
        &path,
        "[table]\ncomposite_unique = [[\"a\", \"d\"]]\nmax_duplicate_key_pct = 50.0\n",
    )
    .await;
    assert!(rule(&ratchet, "contract.composite_unique").passed);

    // With a primary_key declared, composite_unique stays all-or-nothing.
    let strict = run_check(
        &path,
        "[table]\nprimary_key = [\"x\"]\ncomposite_unique = [[\"a\", \"d\"]]\nmax_duplicate_key_pct = 50.0\n",
    )
    .await;
    assert!(!rule(&strict, "contract.composite_unique").passed);
    assert!(rule(&strict, "contract.primary_key").passed);
}

#[tokio::test]
async fn single_column_unique_reports_duplicate_stats_and_samples() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("u.parquet");
    id_file(&path, vec![1, 2, 2, 3, 3, 3], 4);
    let report = run_check(&path, "[columns.id]\nunique = true\n").await;
    let r = rule(&report, "contract.unique");
    assert_eq!(r.failed_count, 3);
    let s = r.duplicate_stats.as_ref().unwrap();
    assert_eq!(
        (
            s.duplicate_pk_rows,
            s.participating_rows,
            s.distinct_duplicate_keys
        ),
        (3, 5, 2)
    );
    assert_eq!(r.duplicate_key_samples.len(), 2);
    assert_eq!(r.duplicate_key_samples[0].count, 3);
    assert_eq!(r.duplicate_key_samples[0].key.0[0].1.as_i64(), Some(3));
}

#[tokio::test]
async fn constant_key_tier0_precheck_still_reports_exact_stats() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("const.parquet");
    id_file(&path, vec![7; 20], 5);
    let report = run_check(&path, "[columns.id]\nunique = true\n").await;
    let r = rule(&report, "contract.unique");
    assert_eq!(r.failed_count, 19);
    let s = r.duplicate_stats.as_ref().unwrap();
    assert_eq!(
        (
            s.duplicate_pk_rows,
            s.participating_rows,
            s.distinct_duplicate_keys
        ),
        (19, 20, 1)
    );
    assert_eq!(r.duplicate_key_samples.len(), 1);
    assert_eq!(r.duplicate_key_samples[0].count, 20);
    assert_eq!(r.duplicate_key_samples[0].key.0[0].1.as_i64(), Some(7));
}

#[tokio::test]
async fn redacted_key_columns_emit_hash_only_samples() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("red.parquet");
    let b = batch(
        vec![("email", DataType::Utf8, false)],
        vec![utf8(vec![
            Some("dup@example.com"),
            Some("dup@example.com"),
            Some("solo@example.com"),
        ])],
    );
    write_parquet(&path, &b, 2);
    let report = run_check(
        &path,
        "[table]\nprimary_key = [\"email\"]\n\n[columns.email]\nredact_samples = true\n",
    )
    .await;
    let r = rule(&report, "contract.primary_key");
    assert!(!r.passed);
    assert!(r.redacted);
    assert_eq!(r.duplicate_key_samples.len(), 1);
    let sample = &r.duplicate_key_samples[0];
    assert!(sample.key.0.is_empty());
    assert!(
        sample
            .pk_hash
            .as_deref()
            .is_some_and(|h| h.starts_with("0x"))
    );
    let json = serde_json::to_string(&report).unwrap();
    assert!(!json.contains("example.com"), "{json}");
}

fn spill_dataset(dir: &Path) -> PathBuf {
    let path = dir.join("big.parquet");
    let n = 100_000_i64;
    let mut ids: Vec<i64> = (0..n).collect();
    // id0 x4, id1 x3, id2 x5, id3 x2
    let extras = [0, 0, 0, 1, 1, 2, 2, 2, 2, 3];
    let start = ids.len() - extras.len();
    ids[start..].copy_from_slice(&extras);
    id_file(&path, ids, 10_000);
    path
}

#[tokio::test]
async fn spilled_tracker_matches_in_memory_tracker() {
    let dir = tempfile::tempdir().unwrap();
    let path = spill_dataset(dir.path());
    let contract = "[table]\nprimary_key = [\"id\"]\nmax_duplicate_key_pct = 1.0\n";

    let in_mem = run_check_full(
        &path,
        contract,
        None,
        Arc::new(MemoryBudget::default()),
        None,
    )
    .await
    .unwrap();
    let spilled = run_check_full(
        &path,
        contract,
        None,
        Arc::new(MemoryBudget::new(1024 * 1024)),
        None,
    )
    .await
    .unwrap();
    assert!(!in_mem.unique_spill_triggered);
    assert!(spilled.unique_spill_triggered);

    let a = rule(&in_mem, "contract.primary_key");
    let b = rule(&spilled, "contract.primary_key");
    assert!(a.passed && b.passed);
    let sa = a.duplicate_stats.as_ref().unwrap();
    assert_eq!(sa.duplicate_pk_rows, 10);
    assert_eq!(sa.participating_rows, 14);
    assert_eq!(sa.distinct_duplicate_keys, 4);
    assert_eq!(a.duplicate_stats, b.duplicate_stats);
    assert_eq!(a.duplicate_key_samples, b.duplicate_key_samples);
    let counts: Vec<u64> = a.duplicate_key_samples.iter().map(|d| d.count).collect();
    assert_eq!(counts, vec![5, 4, 3, 2]);
    let keys: Vec<Option<i64>> = a
        .duplicate_key_samples
        .iter()
        .map(|d| d.key.0[0].1.as_i64())
        .collect();
    assert_eq!(keys, vec![Some(2), Some(0), Some(1), Some(3)]);
}

#[tokio::test]
async fn precomputed_duplicates_are_reused_only_when_they_match() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pre.parquet");
    id_file(&path, (0..50).collect(), 10); // genuinely unique
    let pre = |key_columns: Vec<&str>, total_rows: u64| PrecomputedDuplicates {
        key_columns: key_columns.into_iter().map(str::to_owned).collect(),
        total_rows,
        duplicate_pk_rows: 3,
        participating_rows: 6,
        distinct_duplicate_keys: 3,
        samples: vec![DuplicateKeySample {
            key: OrderedJsonMap(vec![("id".to_owned(), serde_json::json!(41))]),
            count: 2,
            pk_hash: None,
        }],
    };
    let contract = "[table]\nprimary_key = [\"id\"]\nmax_duplicate_key_pct = 10.0\n";

    let reused = run_check_full(
        &path,
        contract,
        None,
        Arc::new(MemoryBudget::default()),
        Some(pre(vec!["id"], 50)),
    )
    .await
    .unwrap();
    let r = rule(&reused, "contract.primary_key");
    let s = r.duplicate_stats.as_ref().unwrap();
    assert!(s.reused_from_diff);
    assert_eq!(
        (
            s.duplicate_pk_rows,
            s.participating_rows,
            s.distinct_duplicate_keys
        ),
        (3, 6, 3)
    );
    assert_eq!(r.duplicate_key_samples.len(), 1);
    assert_eq!(r.duplicate_key_samples[0].count, 2);
    assert!(r.passed, "3/50 = 6% <= 10%");

    // Different column set or row count: ignored, real (clean) numbers are computed.
    for p in [pre(vec!["other"], 50), pre(vec!["id"], 49)] {
        let ignored = run_check_full(
            &path,
            contract,
            None,
            Arc::new(MemoryBudget::default()),
            Some(p),
        )
        .await
        .unwrap();
        let r = rule(&ignored, "contract.primary_key");
        let s = r.duplicate_stats.as_ref().unwrap();
        assert!(!s.reused_from_diff);
        assert_eq!(s.duplicate_pk_rows, 0);
        assert!(r.duplicate_key_samples.is_empty());
    }
}

#[tokio::test]
async fn running_check_twice_is_byte_identical() {
    let dir = tempfile::tempdir().unwrap();
    let notes = airlock_dataset(dir.path());
    let cond = conditional_dataset(dir.path());
    let cmp = comparison_dataset(dir.path());
    let cases: Vec<(PathBuf, String)> = vec![
        (notes, format!("[columns.note]\n{AIRLOCK_PATTERNS}\n")),
        (cond, CONDITIONAL_CONTRACT.to_owned()),
        (
            cmp,
            "[[column_comparisons]]\nleft = \"big_l\"\nop = \"lte\"\nright = \"big_r\"\nallow_either_null = false\n"
                .to_owned(),
        ),
    ];
    for (path, contract) in cases {
        let a = canon(&run_check(&path, &contract).await);
        for _ in 0..3 {
            let b = canon(&run_check(&path, &contract).await);
            assert_eq!(a, b);
        }
    }
}

#[tokio::test]
async fn columns_missing_from_one_file_are_checked_as_null_not_skipped() {
    // part-0 lacks `email` entirely; part-1 has it. Rules referencing `email` must treat part-0
    // rows as null (schema-evolution semantics) instead of silently skipping them.
    let dir = tempfile::tempdir().unwrap();
    let part0 = batch(
        vec![("id", DataType::Int64, false)],
        vec![i64s(vec![Some(1), Some(1)])],
    );
    let part1 = batch(
        vec![
            ("id", DataType::Int64, false),
            ("email", DataType::Utf8, true),
        ],
        vec![
            i64s(vec![Some(2)]),
            Arc::new(StringArray::from(vec![Some("x@y.com")])) as ArrayRef,
        ],
    );
    write_parquet(&dir.path().join("part-0.parquet"), &part0, 16);
    write_parquet(&dir.path().join("part-1.parquet"), &part1, 16);
    let contract = r#"
[table]
primary_key = ["id", "email"]

[columns.email]
not_null = true

[[conditional_rules]]
name = "ids_need_email"
when_column = "id"
when_not_null = true
target_column = "email"
not_null = true
"#;
    let rep = run_check(dir.path(), contract).await;
    let rule = |id: &str| rep.rules.iter().find(|r| r.rule_id == id).unwrap();
    let pk = rule("contract.primary_key");
    assert!(!pk.passed, "(1,null) appears twice across part-0");
    assert_eq!(pk.duplicate_stats.as_ref().unwrap().duplicate_pk_rows, 1);
    assert_eq!(rule("contract.not_null").failed_count, 2);
    assert_eq!(rule("contract.conditional.not_null").failed_count, 2);
    let key = serde_json::to_string(&pk.duplicate_key_samples).unwrap();
    assert_eq!(key, r#"[{"key":{"id":1,"email":null},"count":2}]"#);
}

fn rules_for_column<'a>(report: &'a CheckReport, id: &str, column: &str) -> &'a RuleResult {
    report
        .rules
        .iter()
        .find(|r| r.rule_id == id && r.column.as_deref() == Some(column))
        .unwrap_or_else(|| panic!("no {id} result for `{column}` in {:#?}", report.rules))
}

#[tokio::test]
async fn forbid_regex_sees_full_nested_text_and_iso_dates() {
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::{Array, StructArray};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested.parquet");
    let mut lists = ListBuilder::new(StringBuilder::new());
    for _ in 0..300 {
        lists.values().append_value("ok");
    }
    lists.values().append_value("SECRET");
    lists.append(true);
    let long_list: ArrayRef = Arc::new(lists.finish());
    let inner: ArrayRef = utf8(vec![Some(&format!("{}SECRET", "x".repeat(5_000)))]);
    let struct_long: ArrayRef = Arc::new(StructArray::from(vec![(
        Arc::new(Field::new("s", DataType::Utf8, true)),
        inner,
    )]));
    let day: ArrayRef = Arc::new(Date32Array::from(vec![Some(
        i32::try_from(lakediff_core::temporal::days_from_civil(2026, 1, 1)).unwrap(),
    )]));
    let b = batch(
        vec![
            ("long_list", long_list.data_type().clone(), true),
            ("struct_long", struct_long.data_type().clone(), true),
            ("day", DataType::Date32, true),
        ],
        vec![long_list, struct_long, day],
    );
    write_parquet(&path, &b, 8);
    let report = run_check(
        &path,
        "[columns.long_list]\nforbid_regex = 'SECRET'\n\
         [columns.struct_long]\nforbid_regex = 'SECRET'\n\
         [columns.day]\nforbid_regex = '^2026-01-01$'\n",
    )
    .await;
    for col in ["long_list", "struct_long", "day"] {
        let r = rules_for_column(&report, "contract.forbid_regex", col);
        assert!(!r.passed, "{col}: {}", r.message);
        assert_eq!(r.failed_count, 1, "{col}");
    }
}

#[tokio::test]
async fn forbid_regex_on_binary_column_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bin.parquet");
    let blob: ArrayRef = Arc::new(arrow_array::BinaryArray::from(vec![Some(
        b"SECRET".as_slice(),
    )]));
    let b = batch(vec![("blob", DataType::Binary, true)], vec![blob]);
    write_parquet(&path, &b, 8);
    let err = run_check_full(
        &path,
        "[columns.blob]\nforbid_regex = 'SECRET'\n",
        Some(AS_OF),
        Arc::new(MemoryBudget::default()),
        None,
    )
    .await
    .expect_err("forbid_regex cannot inspect binary bytes as text");
    assert!(
        matches!(&err, LakeDiffError::InvalidContract(m) if m.contains("blob")),
        "{err:?}"
    );
}

fn decimal_when_dataset(dir: &Path) -> PathBuf {
    let path = dir.join("dec.parquet");
    let amount: ArrayRef = Arc::new(
        Decimal128Array::from(vec![Some(100_i128), Some(150), Some(200), Some(-150)])
            .with_precision_and_scale(10, 2)
            .unwrap(),
    );
    let b = batch(
        vec![
            ("amount", DataType::Decimal128(10, 2), true),
            ("ratio", DataType::Float64, true),
            ("target", DataType::Utf8, true),
        ],
        vec![
            amount,
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(1.5),
                Some(2.0),
                Some(-1.5),
            ])),
            utf8(vec![Some("a"), Some("b"), Some("c"), Some("d")]),
        ],
    );
    write_parquet(&path, &b, 8);
    path
}

#[tokio::test]
async fn conditional_when_eq_matches_decimal_values_numerically() {
    let dir = tempfile::tempdir().unwrap();
    let path = decimal_when_dataset(dir.path());
    for (literal, expected) in [("1", 1), ("1.5", 1), ("-1.5", 1), ("[1, 2.0]", 2)] {
        let key = if literal.starts_with('[') {
            "when_in"
        } else {
            "when_eq"
        };
        let contract = format!(
            "[[conditional_rules]]\nname = 'r'\nwhen_column = 'amount'\n{key} = {literal}\n\
             target_column = 'target'\nmust_be_null = true\n"
        );
        let report = run_check(&path, &contract).await;
        let r = rule_named(&report, "contract.conditional.must_be_null", "r");
        assert_eq!(r.failed_count, expected, "{key} = {literal}: {}", r.message);
    }
}

#[tokio::test]
async fn conditional_literal_of_the_wrong_type_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = decimal_when_dataset(dir.path());
    for (when_column, literal) in [("ratio", "'1.0'"), ("amount", "'1.50'"), ("target", "1")] {
        let contract = format!(
            "[[conditional_rules]]\nname = 'r'\nwhen_column = '{when_column}'\nwhen_eq = {literal}\n\
             target_column = 'target'\nmust_be_null = true\n"
        );
        let err = run_check_full(
            &path,
            &contract,
            Some(AS_OF),
            Arc::new(MemoryBudget::default()),
            None,
        )
        .await
        .expect_err(
            "a literal that can never equal the column type must not silently match nothing",
        );
        assert!(
            matches!(&err, LakeDiffError::InvalidContract(m) if m.contains("`r`")),
            "{when_column} = {literal}: {err:?}"
        );
    }
}
