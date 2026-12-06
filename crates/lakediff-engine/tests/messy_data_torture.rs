#![allow(clippy::unwrap_used)]

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BinaryArray, Date32Array, Date64Array, Decimal128Array, DurationMicrosecondArray,
    FixedSizeBinaryArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
    Time32MillisecondArray, Time64MicrosecondArray, TimestampMicrosecondArray,
    TimestampSecondArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use lakediff_core::MemoryBudget;
use lakediff_core::schema::{SchemaCompat, SchemaMode};
use lakediff_engine::report::ExitOutcome;
use lakediff_engine::tier0_meta::{MetaDiffOptions, inspect, meta_diff};
use lakediff_engine::tier1_check::{CheckOptions, check};
use lakediff_engine::tier2_diff::{DiffOptions, tier2_diff};
use lakediff_source::{LocalParquetSource, StatsStatus};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

fn write_parquet_with_props(path: &Path, batch: &RecordBatch, props: WriterProperties) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
}

fn default_props() -> WriterProperties {
    WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .build()
}

#[tokio::test]
async fn torture_p0_1_int_vs_decimal_is_lossy_numeric_and_blocks_pk() {
    let dir = tempfile::tempdir().unwrap();
    let left_p = dir.path().join("left.parquet");
    let right_p = dir.path().join("right.parquet");

    let l_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("amt", DataType::Int64, false),
    ]));
    let r_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("amt", DataType::Decimal128(18, 0), false),
    ]));

    write_parquet_with_props(
        &left_p,
        &RecordBatch::try_new(
            l_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![42, 99])),
            ],
        )
        .unwrap(),
        default_props(),
    );
    write_parquet_with_props(
        &right_p,
        &RecordBatch::try_new(
            r_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(
                    Decimal128Array::from(vec![42_i128, 99_i128])
                        .with_precision_and_scale(18, 0)
                        .unwrap(),
                ),
            ],
        )
        .unwrap(),
        default_props(),
    );

    let left = LocalParquetSource::new(left_p.display().to_string(), &left_p).unwrap();
    let right = LocalParquetSource::new(right_p.display().to_string(), &right_p).unwrap();

    let md = meta_diff(&left, &right, &MetaDiffOptions::default())
        .await
        .unwrap();
    assert!(
        md.schema_diff
            .changed
            .iter()
            .any(|c| c.name == "amt" && c.compat == SchemaCompat::LossyNumeric)
    );

    let strict_opts = DiffOptions {
        key_columns: vec!["amt".to_owned()],
        ..Default::default()
    };
    let err = tier2_diff(Some(&left), &right, &strict_opts)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("lossy") || err.to_string().contains("Lossy"));
}

#[tokio::test]
async fn torture_p0_2_non_utf8_binary_and_uuid_unique_no_false_fail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bin_uuid.parquet");

    let schema = Arc::new(Schema::new(vec![
        Field::new("raw_bin", DataType::Binary, false),
        Field::new("uuid_bin", DataType::FixedSizeBinary(16), false),
    ]));

    let raw_bin = BinaryArray::from_vec(vec![&[0x80_u8, 0x01][..], &[0xFF_u8, 0x02][..]]);
    let uuid_bin =
        FixedSizeBinaryArray::try_from_iter(vec![[0x80_u8; 16], [0xFF_u8; 16]].into_iter())
            .unwrap();
    let batch = RecordBatch::try_new(schema, vec![Arc::new(raw_bin), Arc::new(uuid_bin)]).unwrap();
    write_parquet_with_props(&path, &batch, default_props());

    let src = LocalParquetSource::new(path.display().to_string(), &path).unwrap();
    let ins = inspect(&src).await.unwrap();
    assert_eq!(ins.columns[0].stats_status, StatsStatus::Exact);
    assert!(
        ins.columns[0]
            .min_display
            .as_deref()
            .unwrap()
            .starts_with("0x")
    );

    let contract_path = dir.path().join("contract.toml");
    std::fs::write(
        &contract_path,
        "[columns.raw_bin]\nunique = true\n\n[columns.uuid_bin]\nunique = true\n",
    )
    .unwrap();

    let rep = check(
        &src,
        &CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: Some(contract_path),
            contract_object: None,
            baseline: None,
            save_profile: None,
            budget: Arc::new(MemoryBudget::default()),
            vector_columns: Vec::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(rep.outcome, ExitOutcome::Clean);
}

#[tokio::test]
async fn torture_p0_3_uint64_and_cross_unit_temporal_stats_no_false_disjoint() {
    let dir = tempfile::tempdir().unwrap();
    let uint_p = dir.path().join("uint64.parquet");
    let ts_s_p = dir.path().join("ts_s.parquet");
    let ts_us_p = dir.path().join("ts_us.parquet");

    write_parquet_with_props(
        &uint_p,
        &RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("id", DataType::UInt64, false)])),
            vec![Arc::new(UInt64Array::from(vec![1_u64, u64::MAX]))],
        )
        .unwrap(),
        default_props(),
    );
    write_parquet_with_props(
        &ts_s_p,
        &RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Second, Some("UTC".into())),
                false,
            )])),
            vec![Arc::new(
                TimestampSecondArray::from(vec![1_700_000_000_i64]).with_timezone("UTC"),
            )],
        )
        .unwrap(),
        default_props(),
    );
    write_parquet_with_props(
        &ts_us_p,
        &RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            )])),
            vec![Arc::new(
                TimestampMicrosecondArray::from(vec![1_700_000_000_000_000_i64])
                    .with_timezone("UTC"),
            )],
        )
        .unwrap(),
        default_props(),
    );

    let uint_src = LocalParquetSource::new(uint_p.display().to_string(), &uint_p).unwrap();
    let self_md = meta_diff(&uint_src, &uint_src, &MetaDiffOptions::default())
        .await
        .unwrap();
    assert_eq!(self_md.outcome, ExitOutcome::Clean);
    assert!(
        self_md
            .column_stats
            .iter()
            .all(|c| c.bounds_disjoint != Some(true))
    );

    let ts_s = LocalParquetSource::new(ts_s_p.display().to_string(), &ts_s_p).unwrap();
    let ts_us = LocalParquetSource::new(ts_us_p.display().to_string(), &ts_us_p).unwrap();
    let ts_md = meta_diff(&ts_s, &ts_us, &MetaDiffOptions::default())
        .await
        .unwrap();
    assert_eq!(ts_md.outcome, ExitOutcome::Clean);
    assert!(
        ts_md
            .column_stats
            .iter()
            .all(|c| c.bounds_disjoint != Some(true))
    );
}

#[tokio::test]
async fn torture_p0_4_and_p0_6_date64_non_midnight_and_time_duration_interval() {
    let dir = tempfile::tempdir().unwrap();
    let left_p = dir.path().join("left.parquet");
    let right_p = dir.path().join("right.parquet");

    let l_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d", DataType::Date32, false),
        Field::new("t", DataType::Time32(TimeUnit::Millisecond), false),
        Field::new("dur", DataType::Duration(TimeUnit::Microsecond), false),
    ]));
    let r_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d", DataType::Date64, false),
        Field::new("t", DataType::Time64(TimeUnit::Microsecond), false),
        Field::new("dur", DataType::Duration(TimeUnit::Microsecond), false),
    ]));

    let midnight_ms = 20_000_i64 * 86_400_000;
    write_parquet_with_props(
        &left_p,
        &RecordBatch::try_new(
            l_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Date32Array::from(vec![20_000, 20_000])),
                Arc::new(Time32MillisecondArray::from(vec![1_000, 2_000])),
                Arc::new(DurationMicrosecondArray::from(vec![5_000, 6_000])),
            ],
        )
        .unwrap(),
        default_props(),
    );
    write_parquet_with_props(
        &right_p,
        &RecordBatch::try_new(
            r_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                // id=1 matches midnight Date32; id=2 has +1h non-midnight ms -> must detect modified!
                Arc::new(Date64Array::from(vec![
                    midnight_ms,
                    midnight_ms + 3_600_000,
                ])),
                Arc::new(Time64MicrosecondArray::from(vec![1_000_000, 2_000_000])),
                Arc::new(DurationMicrosecondArray::from(vec![5_000, 6_000])),
            ],
        )
        .unwrap(),
        default_props(),
    );

    let left = LocalParquetSource::new(left_p.display().to_string(), &left_p).unwrap();
    let right = LocalParquetSource::new(right_p.display().to_string(), &right_p).unwrap();
    let opts = DiffOptions {
        key_columns: vec!["id".to_owned()],
        ..Default::default()
    };

    let rep = tier2_diff(Some(&left), &right, &opts).await.unwrap();
    assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 1));
}

#[tokio::test]
async fn torture_heterogeneous_hive_dir_and_mixed_codecs() {
    let dir = tempfile::tempdir().unwrap();
    let left_dir = dir.path().join("left_lake");
    let right_dir = dir.path().join("right_lake");

    // Left: recursive Hive dirs, part-0 missing `extra` + Int32 `val` (SNAPPY), part-1 has `extra` + Int64 `val` (ZSTD), part-2 is 0-row (GZIP)
    let p0 = left_dir.join("dt=2026-12-03/part-0.parquet");
    let p1 = left_dir.join("dt=2026-12-04/part-1.parquet");
    let p2 = left_dir.join("dt=2026-12-05/part-2.parquet");
    std::fs::create_dir_all(left_dir.join("_temporary")).unwrap();

    write_parquet_with_props(
        &p0,
        &RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("val", DataType::Int32, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![Some(10), Some(20)])),
            ],
        )
        .unwrap(),
        WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build(),
    );
    write_parquet_with_props(
        &p1,
        &RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("val", DataType::Int64, true),
                Field::new("extra", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![3])),
                Arc::new(Int64Array::from(vec![Some(30)])),
                Arc::new(StringArray::from(vec![Some("ok")])),
            ],
        )
        .unwrap(),
        WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .build(),
    );
    write_parquet_with_props(
        &p2,
        &RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("val", DataType::Int64, true),
                Field::new("extra", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(Int64Array::from(Vec::<i64>::new())),
                Arc::new(Int64Array::from(Vec::<Option<i64>>::new())),
                Arc::new(StringArray::from(Vec::<Option<&str>>::new())),
            ],
        )
        .unwrap(),
        WriterProperties::builder()
            .set_compression(Compression::GZIP(Default::default()))
            .build(),
    );

    // Right: single consolidated UNCOMPRESSED file with Hive `dt` materialized and id=3 modified
    let r0 = right_dir.join("all.parquet");
    write_parquet_with_props(
        &r0,
        &RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("val", DataType::Int64, true),
                Field::new("extra", DataType::Utf8, true),
                Field::new("dt", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![Some(10), Some(20), Some(31)])),
                Arc::new(StringArray::from(vec![None, None, Some("ok")])),
                Arc::new(StringArray::from(vec![
                    Some("2026-12-03"),
                    Some("2026-12-03"),
                    Some("2026-12-04"),
                ])),
            ],
        )
        .unwrap(),
        WriterProperties::builder()
            .set_compression(Compression::UNCOMPRESSED)
            .build(),
    );

    let left = LocalParquetSource::new(left_dir.display().to_string(), &left_dir).unwrap();
    let right = LocalParquetSource::new(r0.display().to_string(), &r0).unwrap();

    let opts = DiffOptions {
        key_columns: vec!["id".to_owned()],
        schema_mode: SchemaMode::Evolve,
        ..Default::default()
    };
    let rep = tier2_diff(Some(&left), &right, &opts).await.unwrap();
    assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 1));
}

#[tokio::test]
async fn torture_dirty_utf8_200cols_and_triage_attribution() {
    let dir = tempfile::tempdir().unwrap();
    let left_p = dir.path().join("left_dirty.parquet");
    let right_p = dir.path().join("right_dirty.parquet");

    // 200 columns + dirty UTF-8 + skewed segment (`region = eu` drives 100% of modified rows)
    let mut fields = vec![
        Field::new("id", DataType::Int64, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("score", DataType::Float64, true),
        Field::new("dirty_text", DataType::Utf8, true),
    ];
    for c in 0..196 {
        fields.push(Field::new(format!("c_{c:03}"), DataType::Int64, true));
    }
    let schema = Arc::new(Schema::new(fields));

    let n = 100usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let regions: Vec<&str> = (0..n).map(|i| if i < 20 { "eu" } else { "us" }).collect();
    let l_scores: Vec<Option<f64>> = (0..n).map(|i| Some(i as f64)).collect();
    let r_scores: Vec<Option<f64>> = (0..n)
        .map(|i| {
            if i < 20 {
                Some(i as f64 + 10.0)
            } else {
                Some(i as f64)
            }
        })
        .collect();
    let big_dirty = format!("line1|pipe\n\x1b[31mANSI\x1b[0m\0🦀{}", "x".repeat(200_000));
    let l_dirty: Vec<Option<&str>> = (0..n)
        .map(|i| {
            if i == 0 {
                Some(big_dirty.as_str())
            } else {
                Some("ok")
            }
        })
        .collect();

    let mut l_cols: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(ids.clone())),
        Arc::new(StringArray::from(regions.clone())),
        Arc::new(Float64Array::from(l_scores)),
        Arc::new(StringArray::from(l_dirty.clone())),
    ];
    let mut r_cols: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(ids)),
        Arc::new(StringArray::from(regions)),
        Arc::new(Float64Array::from(r_scores)),
        Arc::new(StringArray::from(l_dirty)),
    ];
    let zero_col: ArrayRef = Arc::new(Int64Array::from(vec![Some(1_i64); n]));
    for _ in 0..196 {
        l_cols.push(Arc::clone(&zero_col));
        r_cols.push(Arc::clone(&zero_col));
    }

    write_parquet_with_props(
        &left_p,
        &RecordBatch::try_new(Arc::clone(&schema), l_cols).unwrap(),
        default_props(),
    );
    write_parquet_with_props(
        &right_p,
        &RecordBatch::try_new(schema, r_cols).unwrap(),
        default_props(),
    );

    let left = LocalParquetSource::new(left_p.display().to_string(), &left_p).unwrap();
    let right = LocalParquetSource::new(right_p.display().to_string(), &right_p).unwrap();
    let opts = DiffOptions {
        key_columns: vec!["id".to_owned()],
        ..Default::default()
    };

    let rep = tier2_diff(Some(&left), &right, &opts).await.unwrap();
    assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 20));
    assert!(
        rep.column_attribution_details
            .iter()
            .any(|d| d.column == "score"
                && d.mean_delta == Some(10.0)
                && d.max_abs_delta == Some(10.0))
    );
    assert!(
        rep.segment_attribution
            .iter()
            .any(|s| s.column == "region" && s.value == "eu" && s.lift >= 4.0)
    );
}
