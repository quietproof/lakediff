#![allow(clippy::unwrap_used)]

use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BinaryArray, Date32Array, Date64Array, Decimal128Array, DurationMicrosecondArray,
    FixedSizeBinaryArray, Int32Array, Int64Array, RecordBatch, StringArray, Time32SecondArray,
    Time64MicrosecondArray, TimestampMicrosecondArray, TimestampSecondArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use lakediff_core::MemoryBudget;
use lakediff_core::schema::{SchemaCompat, SchemaMode};
use lakediff_engine::report::{ExitOutcome, SampleKind};
use lakediff_engine::tier0_meta::{MetaDiffOptions, inspect, meta_diff};
use lakediff_engine::tier1_check::{CheckOptions, check};
use lakediff_engine::tier2_diff::{DiffOptions, tier2_diff};
use lakediff_source::open_source;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

fn write_parquet_with_props(
    path: &Path,
    schema: Arc<Schema>,
    batch: RecordBatch,
    props: WriterProperties,
) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let file = std::fs::File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn write_parquet(path: &Path, schema: Arc<Schema>, batch: RecordBatch) {
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    write_parquet_with_props(path, schema, batch, props);
}

#[tokio::test]
async fn p0_1_int_vs_decimal_is_lossy_numeric_and_blocked_on_pk() {
    let dir = tempfile::tempdir().unwrap();
    let left_path = dir.path().join("left.parquet");
    let right_path = dir.path().join("right.parquet");

    let l_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("amt", DataType::Int64, false),
    ]));
    let r_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("amt", DataType::Decimal128(18, 0), false),
    ]));

    write_parquet(
        &left_path,
        l_schema.clone(),
        RecordBatch::try_new(
            l_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(Int64Array::from(vec![42, 99])) as ArrayRef,
            ],
        )
        .unwrap(),
    );
    write_parquet(
        &right_path,
        r_schema.clone(),
        RecordBatch::try_new(
            r_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(
                    Decimal128Array::from(vec![42_i128, 99_i128])
                        .with_precision_and_scale(18, 0)
                        .unwrap(),
                ) as ArrayRef,
            ],
        )
        .unwrap(),
    );

    let l_src = open_source(left_path.to_str().unwrap()).await.unwrap();
    let r_src = open_source(right_path.to_str().unwrap()).await.unwrap();

    // Value column emits explicit LossyNumeric warning (never silent).
    let opts = DiffOptions {
        key_columns: vec!["id".to_owned()],
        ..DiffOptions::default()
    };
    let rep = tier2_diff(Some(l_src.as_ref()), r_src.as_ref(), &opts)
        .await
        .unwrap();
    assert!(
        rep.schema_diff
            .changed
            .iter()
            .any(|c| c.name == "amt" && c.compat == SchemaCompat::LossyNumeric)
    );
    assert!(
        rep.findings
            .iter()
            .any(|f| f.rule_id == "diff.lossy_numeric" && f.column.as_deref() == Some("amt"))
    );

    // PK column rejects Int <-> Decimal cleanly.
    let pk_opts = DiffOptions {
        key_columns: vec!["amt".to_owned()],
        ..DiffOptions::default()
    };
    assert!(
        tier2_diff(Some(l_src.as_ref()), r_src.as_ref(), &pk_opts)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn p0_2_non_utf8_binary_and_uuid_unique_check_passes_without_false_precheck() {
    let dir = tempfile::tempdir().unwrap();
    let p_bin = dir.path().join("bin.parquet");
    let c_path = dir.path().join("contract.toml");

    let schema = Arc::new(Schema::new(vec![
        Field::new("raw_bin", DataType::Binary, false),
        Field::new("uuid_bytes", DataType::FixedSizeBinary(16), false),
    ]));
    // Distinct non-UTF-8 byte arrays ([0x80], [0xFF]) that previously collapsed to U+FFFD!
    let bin_arr = Arc::new(BinaryArray::from_vec(vec![&[0x80_u8], &[0xFF_u8]])) as ArrayRef;
    let uuid_arr = Arc::new(
        FixedSizeBinaryArray::try_from_iter(
            vec![[0x80_u8; 16].as_slice(), [0xFF_u8; 16].as_slice()].into_iter(),
        )
        .unwrap(),
    ) as ArrayRef;
    write_parquet(
        &p_bin,
        schema.clone(),
        RecordBatch::try_new(schema, vec![bin_arr, uuid_arr]).unwrap(),
    );

    std::fs::write(
        &c_path,
        "[columns.raw_bin]\nunique = true\n[columns.uuid_bytes]\nunique = true\n",
    )
    .unwrap();

    let src = open_source(p_bin.to_str().unwrap()).await.unwrap();
    let inspect_rep = inspect(src.as_ref()).await.unwrap();
    assert!(
        inspect_rep
            .columns
            .iter()
            .all(|c| c.min_display.as_deref() == Some("0x80")
                || c.min_display.as_deref().unwrap().starts_with("0x80"))
    );

    let chk = check(
        src.as_ref(),
        &CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: Some(c_path),
            contract_object: None,
            baseline: None,
            save_profile: None,
            budget: Arc::new(MemoryBudget::default()),
            vector_columns: Vec::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(chk.outcome, ExitOutcome::Clean);
    assert!(chk.rules.iter().all(|r| r.passed));
}

#[tokio::test]
async fn p0_3_uint64_and_cross_unit_temporal_meta_diff_no_false_disjoint() {
    let dir = tempfile::tempdir().unwrap();
    let p_u64 = dir.path().join("u64.parquet");
    let p_ts_s = dir.path().join("ts_s.parquet");
    let p_ts_us = dir.path().join("ts_us.parquet");

    let u64_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::UInt64, false)]));
    write_parquet(
        &p_u64,
        u64_schema.clone(),
        RecordBatch::try_new(
            u64_schema,
            vec![Arc::new(UInt64Array::from(vec![1_u64, u64::MAX])) as ArrayRef],
        )
        .unwrap(),
    );

    let u64_src = open_source(p_u64.to_str().unwrap()).await.unwrap();
    let self_diff = meta_diff(
        u64_src.as_ref(),
        u64_src.as_ref(),
        &MetaDiffOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(self_diff.outcome, ExitOutcome::Clean);
    assert!(
        self_diff
            .column_stats
            .iter()
            .all(|c| c.bounds_disjoint != Some(true))
    );

    let s_schema = Arc::new(Schema::new(vec![Field::new(
        "ts",
        DataType::Timestamp(TimeUnit::Second, Some("UTC".into())),
        false,
    )]));
    let us_schema = Arc::new(Schema::new(vec![Field::new(
        "ts",
        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        false,
    )]));
    write_parquet(
        &p_ts_s,
        s_schema.clone(),
        RecordBatch::try_new(
            s_schema,
            vec![
                Arc::new(TimestampSecondArray::from(vec![1_700_000_000]).with_timezone("UTC"))
                    as ArrayRef,
            ],
        )
        .unwrap(),
    );
    write_parquet(
        &p_ts_us,
        us_schema.clone(),
        RecordBatch::try_new(
            us_schema,
            vec![Arc::new(
                TimestampMicrosecondArray::from(vec![1_700_000_000_000_000]).with_timezone("UTC"),
            ) as ArrayRef],
        )
        .unwrap(),
    );

    let s_src = open_source(p_ts_s.to_str().unwrap()).await.unwrap();
    let us_src = open_source(p_ts_us.to_str().unwrap()).await.unwrap();
    let ts_diff = meta_diff(s_src.as_ref(), us_src.as_ref(), &MetaDiffOptions::default())
        .await
        .unwrap();
    assert_eq!(ts_diff.outcome, ExitOutcome::Clean);
    assert!(
        ts_diff
            .column_stats
            .iter()
            .all(|c| c.bounds_disjoint != Some(true))
    );
}

#[tokio::test]
async fn p0_4_and_p0_6_date64_non_midnight_time_duration_interval() {
    let dir = tempfile::tempdir().unwrap();
    let left_p = dir.path().join("left.parquet");
    let right_p = dir.path().join("right.parquet");

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d64", DataType::Date64, false),
        Field::new("t32", DataType::Time32(TimeUnit::Second), false),
        Field::new("t64", DataType::Time64(TimeUnit::Microsecond), false),
        Field::new("dur", DataType::Duration(TimeUnit::Microsecond), false),
    ]));

    let day_ms = 20_000_i64 * 86_400_000;
    write_parquet(
        &left_p,
        schema.clone(),
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(Date64Array::from(vec![day_ms, day_ms])) as ArrayRef,
                Arc::new(Time32SecondArray::from(vec![60, 120])) as ArrayRef,
                Arc::new(Time64MicrosecondArray::from(vec![1_000_000, 2_000_000])) as ArrayRef,
                Arc::new(DurationMicrosecondArray::from(vec![5_000, 10_000])) as ArrayRef,
            ],
        )
        .unwrap(),
    );
    // Row 1 changes only Date64 by +1 hour (non-midnight); Row 2 is identical.
    write_parquet(
        &right_p,
        schema.clone(),
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(Date64Array::from(vec![day_ms + 3_600_000, day_ms])) as ArrayRef,
                Arc::new(Time32SecondArray::from(vec![60, 120])) as ArrayRef,
                Arc::new(Time64MicrosecondArray::from(vec![1_000_000, 2_000_000])) as ArrayRef,
                Arc::new(DurationMicrosecondArray::from(vec![5_000, 10_000])) as ArrayRef,
            ],
        )
        .unwrap(),
    );

    let l_src = open_source(left_p.to_str().unwrap()).await.unwrap();
    let r_src = open_source(right_p.to_str().unwrap()).await.unwrap();
    let rep = tier2_diff(
        Some(l_src.as_ref()),
        r_src.as_ref(),
        &DiffOptions {
            key_columns: vec!["id".to_owned()],
            ..DiffOptions::default()
        },
    )
    .await
    .unwrap();
    assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 1));

    // Also verify Date32 == midnight Date64.
    let d32_p = dir.path().join("d32.parquet");
    let d64_p = dir.path().join("d64.parquet");
    let d32_s = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d", DataType::Date32, false),
    ]));
    let d64_s = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d", DataType::Date64, false),
    ]));
    write_parquet(
        &d32_p,
        d32_s.clone(),
        RecordBatch::try_new(
            d32_s,
            vec![
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(Date32Array::from(vec![20_000])) as ArrayRef,
            ],
        )
        .unwrap(),
    );
    write_parquet(
        &d64_p,
        d64_s.clone(),
        RecordBatch::try_new(
            d64_s,
            vec![
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(Date64Array::from(vec![day_ms])) as ArrayRef,
            ],
        )
        .unwrap(),
    );
    let d32_src = open_source(d32_p.to_str().unwrap()).await.unwrap();
    let d64_src = open_source(d64_p.to_str().unwrap()).await.unwrap();
    let date_rep = tier2_diff(
        Some(d32_src.as_ref()),
        d64_src.as_ref(),
        &DiffOptions {
            key_columns: vec!["id".to_owned()],
            ..DiffOptions::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(date_rep.outcome, ExitOutcome::Clean);
}

#[tokio::test]
async fn heterogeneous_hive_directory_mixed_codecs_and_zero_row_parts() {
    let dir = tempfile::tempdir().unwrap();
    let left_dir = dir.path().join("left");
    let right_dir = dir.path().join("right");

    // Left: Hive region=eu (Int32, Snappy, missing `note` col) + region=us (Int64, Zstd, has `note`, plus 0-row Gzip stub).
    let s_old = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
    ]));
    let s_new = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
        Field::new("note", DataType::Utf8, true),
    ]));

    write_parquet_with_props(
        &left_dir.join("region=eu/part-0.parquet"),
        s_old.clone(),
        RecordBatch::try_new(
            s_old,
            vec![
                Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(Int32Array::from(vec![10, 20])) as ArrayRef,
            ],
        )
        .unwrap(),
        WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build(),
    );
    write_parquet_with_props(
        &left_dir.join("region=us/part-0.parquet"),
        s_new.clone(),
        RecordBatch::try_new(
            s_new.clone(),
            vec![
                Arc::new(Int64Array::from(vec![3])) as ArrayRef,
                Arc::new(Int64Array::from(vec![30])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("ok")])) as ArrayRef,
            ],
        )
        .unwrap(),
        WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .build(),
    );
    write_parquet_with_props(
        &left_dir.join("region=us/part-empty.parquet"),
        s_new.clone(),
        RecordBatch::new_empty(s_new.clone()),
        WriterProperties::builder()
            .set_compression(Compression::GZIP(Default::default()))
            .build(),
    );
    std::fs::write(left_dir.join("_SUCCESS"), "").unwrap();

    // Right: identical logical rows under unified schema (id=2 changed val 20->25, id=4 added in region=eu).
    write_parquet(
        &right_dir.join("region=eu/part-0.parquet"),
        s_new.clone(),
        RecordBatch::try_new(
            s_new.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 4])) as ArrayRef,
                Arc::new(Int64Array::from(vec![10, 25, 40])) as ArrayRef,
                Arc::new(StringArray::from(vec![None::<&str>, None, Some("new")])) as ArrayRef,
            ],
        )
        .unwrap(),
    );
    write_parquet(
        &right_dir.join("region=us/part-0.parquet"),
        s_new.clone(),
        RecordBatch::try_new(
            s_new,
            vec![
                Arc::new(Int64Array::from(vec![3])) as ArrayRef,
                Arc::new(Int64Array::from(vec![30])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("ok")])) as ArrayRef,
            ],
        )
        .unwrap(),
    );

    let l_src = open_source(left_dir.to_str().unwrap()).await.unwrap();
    let r_src = open_source(right_dir.to_str().unwrap()).await.unwrap();

    let rep = tier2_diff(
        Some(l_src.as_ref()),
        r_src.as_ref(),
        &DiffOptions {
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            ..DiffOptions::default()
        },
    )
    .await
    .unwrap();
    assert_eq!((rep.added, rep.removed, rep.modified), (1, 0, 1));
    assert!(
        rep.samples.iter().any(|s| s.kind == SampleKind::Added
            && s.values.get("region").map(String::as_str) == Some("eu"))
    );
}

#[tokio::test]
async fn dirty_wide_blobs_null_ambiguity_and_segment_attribution() {
    let dir = tempfile::tempdir().unwrap();
    let left_p = dir.path().join("left.parquet");
    let right_p = dir.path().join("right.parquet");

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("payload", DataType::Utf8, true),
        Field::new("blob", DataType::Binary, true),
        Field::new("score", DataType::Float64, true),
    ]));

    let n = 100usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let regions: Vec<&str> = (0..n).map(|i| if i < 20 { "eu" } else { "us" }).collect();
    let big_str = format!("\x1b[31mALERT\x1b[0m|line1\nline2\0{}", "x".repeat(120_000));
    let big_bin = vec![0xAB_u8; 120_000];

    let l_payloads: Vec<Option<&str>> = (0..n)
        .map(|i| match i {
            0 => None,
            1 => Some(big_str.as_str()),
            _ => Some("ok"),
        })
        .collect();
    let r_payloads: Vec<Option<&str>> = (0..n)
        .map(|i| match i {
            0 => Some("NULL"), // SQL NULL -> literal "NULL"
            1 => Some(""),     // big_str -> empty string ""
            _ => Some("ok"),
        })
        .collect();

    let l_blobs: Vec<Option<&[u8]>> = (0..n)
        .map(|i| {
            if i == 1 {
                Some(big_bin.as_slice())
            } else {
                None
            }
        })
        .collect();
    let r_blobs: Vec<Option<&[u8]>> = vec![None; n];

    // Modify 18 of 20 "eu" rows and 0 "us" rows -> concentrated segment in region="eu"!
    let l_scores: Vec<Option<f64>> = (0..n).map(|i| Some(i as f64)).collect();
    let r_scores: Vec<Option<f64>> = (0..n)
        .map(|i| {
            if i < 18 {
                Some(i as f64 + 10.0)
            } else {
                Some(i as f64)
            }
        })
        .collect();

    write_parquet(
        &left_p,
        schema.clone(),
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids.clone())) as ArrayRef,
                Arc::new(StringArray::from(regions.clone())) as ArrayRef,
                Arc::new(StringArray::from(l_payloads)) as ArrayRef,
                Arc::new(BinaryArray::from_opt_vec(l_blobs)) as ArrayRef,
                Arc::new(arrow_array::Float64Array::from(l_scores)) as ArrayRef,
            ],
        )
        .unwrap(),
    );
    write_parquet(
        &right_p,
        schema.clone(),
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(ids)) as ArrayRef,
                Arc::new(StringArray::from(regions)) as ArrayRef,
                Arc::new(StringArray::from(r_payloads)) as ArrayRef,
                Arc::new(BinaryArray::from_opt_vec(r_blobs)) as ArrayRef,
                Arc::new(arrow_array::Float64Array::from(r_scores)) as ArrayRef,
            ],
        )
        .unwrap(),
    );

    let l_src = open_source(left_p.to_str().unwrap()).await.unwrap();
    let r_src = open_source(right_p.to_str().unwrap()).await.unwrap();
    let rep = tier2_diff(
        Some(l_src.as_ref()),
        r_src.as_ref(),
        &DiffOptions {
            key_columns: vec!["id".to_owned()],
            ..DiffOptions::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(rep.modified, 18);
    // Sample 0 distinguishes NULL vs "NULL"; Sample 1 caps huge string/binary without OOM.
    let s0 = rep.samples.iter().find(|s| s.key == "0").unwrap();
    assert_eq!(
        s0.changed_columns.get("payload"),
        Some(&("NULL".to_owned(), "\"NULL\"".to_owned()))
    );
    let s1 = rep.samples.iter().find(|s| s.key == "1").unwrap();
    let (old_p, new_p) = s1.changed_columns.get("payload").unwrap();
    assert!(old_p.len() < 2000);
    assert_eq!(new_p, "\"\"");

    // Enriched attribution & segment attribution populated.
    let score_attr = rep
        .column_attribution_details
        .iter()
        .find(|d| d.column == "score")
        .unwrap();
    assert_eq!(score_attr.modified_count, 18);
    assert!((score_attr.mean_delta.unwrap() - 10.0).abs() < 1e-6);
    assert!((score_attr.max_abs_delta.unwrap() - 10.0).abs() < 1e-6);

    assert!(
        rep.segment_attribution
            .iter()
            .any(|s| s.column == "region" && s.value == "eu" && s.lift >= 4.0)
    );

    // Tier 1 check on dirty wide blobs & Binary profiling also succeeds cleanly.
    let chk = check(
        l_src.as_ref(),
        &CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: None,
            contract_object: None,
            baseline: None,
            save_profile: None,
            budget: Arc::new(MemoryBudget::default()),
            vector_columns: Vec::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(chk.outcome, ExitOutcome::Clean);
}
