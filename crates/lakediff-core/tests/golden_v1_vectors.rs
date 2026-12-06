use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::builder::{
    FixedSizeBinaryBuilder, Float64Builder, ListBuilder, MapBuilder, StringBuilder,
};
use arrow_array::types::{ArrowPrimitiveType, Float16Type, Int8Type, Int32Type};
use arrow_array::{
    ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array, Decimal32Array,
    Decimal64Array, Decimal128Array, Decimal256Array, DictionaryArray, DurationMillisecondArray,
    FixedSizeListArray, Float16Array, Float32Array, Float64Array, Int8Array, Int16Array,
    Int32Array, Int64Array, IntervalDayTimeArray, IntervalMonthDayNanoArray,
    IntervalYearMonthArray, LargeBinaryArray, LargeListArray, LargeStringArray, ListViewArray,
    NullArray, RecordBatch, RunArray, StringArray, StringViewArray, StructArray, Time32SecondArray,
    Time64NanosecondArray, TimestampMicrosecondArray, TimestampNanosecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_buffer::{
    IntervalDayTime, IntervalMonthDayNano, NullBuffer, OffsetBuffer, ScalarBuffer, i256,
};
use arrow_schema::{DataType, Field, Fields, Schema, TimeUnit};
use lakediff_core::canonical::TzKind;
use lakediff_core::hasher::{ColumnHashSpec, ColumnInput, ColumnarHasher, DefaultScalar};
use serde::{Deserialize, Serialize};

type F16 = <Float16Type as ArrowPrimitiveType>::Native;

const FROZEN_GOLDEN_JSON: &str = include_str!("fixtures/golden_v1_hashes.json");

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct GoldenScenario {
    name: String,
    pk_hashes: Vec<String>,
    val_hashes: Vec<String>,
    canonicalized_float_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct GoldenSuite {
    version: u32,
    scenarios: Vec<GoldenScenario>,
}

fn hex_u128(v: u128) -> String {
    format!("{v:032x}")
}

fn hex_u64(v: u64) -> String {
    format!("{v:016x}")
}

fn build_primitives_and_temporal() -> (
    RecordBatch,
    Vec<usize>,
    Vec<&'static str>,
    Vec<usize>,
    Vec<&'static str>,
) {
    let f16_neg_zero = F16::from_f32(-0.0);
    let f16_pos_1_5 = F16::from_f32(1.5);

    let f32_payload_nan1 = f32::from_bits(0x7fc0_1234);
    let f32_payload_nan2 = f32::from_bits(0x7fa0_0001);
    let f64_payload_nan1 = f64::from_bits(0x7ff8_0000_0000_1234);
    let f64_payload_nan2 = f64::from_bits(0x7ff0_0000_0000_0001);

    let mut fsb_builder = FixedSizeBinaryBuilder::with_capacity(4, 3);
    fsb_builder.append_value([1, 2, 3]).expect("fsb 0");
    fsb_builder.append_null();
    fsb_builder.append_value([4, 5, 6]).expect("fsb 2");
    fsb_builder.append_value([0, 0, 0]).expect("fsb 3");
    let fsb_arr = Arc::new(fsb_builder.finish()) as ArrayRef;

    let dec32_arr = Arc::new(
        Decimal32Array::from(vec![Some(123_400), Some(-500), Some(0), None])
            .with_precision_and_scale(9, 3)
            .expect("dec32"),
    ) as ArrayRef;
    let dec64_arr = Arc::new(
        Decimal64Array::from(vec![Some(123_400), Some(-500), Some(0), None])
            .with_precision_and_scale(18, 3)
            .expect("dec64"),
    ) as ArrayRef;
    let dec128_arr = Arc::new(
        Decimal128Array::from(vec![Some(123_400), Some(-500), Some(0), None])
            .with_precision_and_scale(38, 3)
            .expect("dec128"),
    ) as ArrayRef;
    let dec256_arr = Arc::new(
        Decimal256Array::from(vec![
            Some(i256::from_i128(1234)),
            Some(i256::from_i128(-5)),
            Some(i256::from_i128(0)),
            None,
        ])
        .with_precision_and_scale(76, 1)
        .expect("dec256"),
    ) as ArrayRef;

    let cols: Vec<(&str, ArrayRef)> = vec![
        ("pk_id", Arc::new(Int64Array::from(vec![10, 20, 30, 40]))),
        (
            "pk_str",
            Arc::new(StringArray::from(vec![
                Some("k0"),
                Some("k1"),
                Some("k2"),
                Some("k3"),
            ])),
        ),
        (
            "b",
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(false),
                None,
                Some(true),
            ])),
        ),
        (
            "i8",
            Arc::new(Int8Array::from(vec![Some(-128), Some(0), Some(127), None])),
        ),
        (
            "i16",
            Arc::new(Int16Array::from(vec![
                Some(-32000),
                Some(42),
                None,
                Some(32000),
            ])),
        ),
        (
            "i32",
            Arc::new(Int32Array::from(vec![
                Some(-1_000_000),
                None,
                Some(0),
                Some(999_999),
            ])),
        ),
        (
            "u8",
            Arc::new(UInt8Array::from(vec![Some(0), Some(255), None, Some(7)])),
        ),
        (
            "u16",
            Arc::new(UInt16Array::from(vec![Some(1), Some(65535), Some(0), None])),
        ),
        (
            "u32",
            Arc::new(UInt32Array::from(vec![
                Some(123),
                None,
                Some(u32::MAX),
                Some(0),
            ])),
        ),
        (
            "u64",
            Arc::new(UInt64Array::from(vec![
                Some(0),
                Some(u64::MAX),
                Some(42),
                None,
            ])),
        ),
        (
            "f16",
            Arc::new(Float16Array::from(vec![
                Some(f16_neg_zero),
                Some(F16::NAN),
                Some(f16_pos_1_5),
                None,
            ])),
        ),
        (
            "f32",
            Arc::new(Float32Array::from(vec![
                Some(-0.0_f32),
                Some(f32_payload_nan1),
                Some(0.0_f32),
                Some(f32_payload_nan2),
            ])),
        ),
        (
            "f64",
            Arc::new(Float64Array::from(vec![
                Some(-0.0_f64),
                Some(0.0_f64),
                Some(f64_payload_nan1),
                Some(f64_payload_nan2),
            ])),
        ),
        (
            "d32",
            Arc::new(Date32Array::from(vec![
                Some(0),
                Some(19723),
                None,
                Some(-1),
            ])),
        ),
        (
            "d64",
            Arc::new(Date64Array::from(vec![
                Some(0),
                Some(19723 * 86_400_000),
                None,
                Some(-86_400_000),
            ])),
        ),
        (
            "t32_s",
            Arc::new(Time32SecondArray::from(vec![
                Some(0),
                Some(3661),
                None,
                Some(86399),
            ])),
        ),
        (
            "t64_ns",
            Arc::new(Time64NanosecondArray::from(vec![
                Some(0),
                Some(3_661_000_000_000),
                None,
                Some(42),
            ])),
        ),
        (
            "dur_ms",
            Arc::new(DurationMillisecondArray::from(vec![
                Some(0),
                Some(1500),
                Some(-250),
                None,
            ])),
        ),
        (
            "iv_ym",
            Arc::new(IntervalYearMonthArray::from(vec![
                Some(0),
                Some(14),
                None,
                Some(-3),
            ])),
        ),
        (
            "iv_dt",
            Arc::new(IntervalDayTimeArray::from(vec![
                Some(IntervalDayTime::new(1, 500)),
                None,
                Some(IntervalDayTime::new(-2, -100)),
                Some(IntervalDayTime::new(0, 0)),
            ])),
        ),
        (
            "iv_mdn",
            Arc::new(IntervalMonthDayNanoArray::from(vec![
                Some(IntervalMonthDayNano::new(2, 3, 456_000)),
                Some(IntervalMonthDayNano::new(0, 0, 0)),
                None,
                Some(IntervalMonthDayNano::new(-1, -2, -3)),
            ])),
        ),
        (
            "ts_utc",
            Arc::new(
                TimestampMicrosecondArray::from(vec![
                    Some(1_704_067_200_000_000),
                    None,
                    Some(0),
                    Some(-1_000_000),
                ])
                .with_timezone("UTC"),
            ),
        ),
        (
            "ts_naive",
            Arc::new(TimestampNanosecondArray::from(vec![
                Some(1_704_067_200_000_000_000),
                Some(0),
                None,
                Some(-1_000_000_000),
            ])),
        ),
        (
            "s_large",
            Arc::new(LargeStringArray::from(vec![
                Some("alpha"),
                None,
                Some(""),
                Some("zeta"),
            ])),
        ),
        (
            "s_view",
            Arc::new(StringViewArray::from(vec![
                Some("short"),
                Some("a much longer string view value"),
                None,
                Some(""),
            ])),
        ),
        (
            "bin",
            Arc::new(BinaryArray::from(vec![
                Some(b"\x00\xff".as_slice()),
                None,
                Some(b"".as_slice()),
                Some(b"abc".as_slice()),
            ])),
        ),
        (
            "bin_large",
            Arc::new(LargeBinaryArray::from(vec![
                Some(b"large".as_slice()),
                Some(b"\x01\x02".as_slice()),
                None,
                Some(b"".as_slice()),
            ])),
        ),
        (
            "bin_view",
            Arc::new(BinaryViewArray::from(vec![
                Some(b"view".as_slice()),
                None,
                Some(b"longer-binary-view-payload".as_slice()),
                Some(b"x".as_slice()),
            ])),
        ),
        ("fsb", fsb_arr),
        ("dec32", dec32_arr),
        ("dec64", dec64_arr),
        ("dec128", dec128_arr),
        ("dec256", dec256_arr),
        ("all_null", Arc::new(NullArray::new(4))),
    ];

    let fields: Vec<Field> = cols
        .iter()
        .map(|(name, arr)| Field::new(*name, arr.data_type().clone(), true))
        .collect();
    let arrays: Vec<ArrayRef> = cols.iter().map(|(_, arr)| Arc::clone(arr)).collect();
    let batch =
        RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).expect("primitives batch");

    let pk_indices = vec![0, 1];
    let pk_names = vec!["pk_id", "pk_str"];
    let val_indices: Vec<usize> = (2..batch.num_columns()).collect();
    let val_names: Vec<&'static str> = cols[2..].iter().map(|(n, _)| *n).collect();

    (batch, pk_indices, pk_names, val_indices, val_names)
}

fn build_nested_and_encoded() -> (
    RecordBatch,
    Vec<usize>,
    Vec<&'static str>,
    Vec<usize>,
    Vec<&'static str>,
) {
    let dict_pk_vals = StringArray::from(vec!["pk-a", "pk-b", "pk-c"]);
    let dict_pk = Arc::new(
        DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![Some(0), Some(1), Some(2), Some(0)]),
            Arc::new(dict_pk_vals),
        )
        .expect("dict_pk"),
    ) as ArrayRef;

    let dict_str_vals = StringArray::from(vec!["alpha", "beta"]);
    let dict_str = Arc::new(
        DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![Some(0), None, Some(1), Some(0)]),
            Arc::new(dict_str_vals),
        )
        .expect("dict_str"),
    ) as ArrayRef;

    let dict_f64_vals = Float64Array::from(vec![-0.0, f64::from_bits(0x7ff8_0000_0000_7777), 3.25]);
    let dict_f64 = Arc::new(
        DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![Some(0), Some(1), Some(2), Some(0)]),
            Arc::new(dict_f64_vals),
        )
        .expect("dict_f64"),
    ) as ArrayRef;

    let ree_str = Arc::new(
        RunArray::<Int32Type>::try_new(
            &Int32Array::from(vec![2, 3, 4]),
            &(Arc::new(StringArray::from(vec![Some("r1"), None, Some("r2")])) as ArrayRef),
        )
        .expect("ree_str"),
    ) as ArrayRef;

    let ree_f64 = Arc::new(
        RunArray::<Int32Type>::try_new(
            &Int32Array::from(vec![1, 3, 4]),
            &(Arc::new(Float64Array::from(vec![
                Some(-0.0),
                Some(f64::from_bits(0x7ff8_0000_0000_0042)),
                None,
            ])) as ArrayRef),
        )
        .expect("ree_f64"),
    ) as ArrayRef;

    // List<Float64>: [[-0.0, NaN], [], None, [1.5, -0.0]]
    let mut lb = ListBuilder::new(Float64Builder::new());
    lb.values().append_value(-0.0);
    lb.values()
        .append_value(f64::from_bits(0x7ff8_0000_0000_0009));
    lb.append(true);
    lb.append(true);
    lb.append(false);
    lb.values().append_value(1.5);
    lb.values().append_value(-0.0);
    lb.append(true);
    let list_f64 = Arc::new(lb.finish()) as ArrayRef;

    // LargeList<Int32>
    let ll_item = Arc::new(Field::new("item", DataType::Int32, true));
    let ll_vals = Arc::new(Int32Array::from(vec![Some(1), None, Some(3), Some(4)])) as ArrayRef;
    let large_list_i32 = Arc::new(LargeListArray::new(
        ll_item.clone(),
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i64, 2, 2, 3, 4])),
        ll_vals.clone(),
        Some(NullBuffer::from(vec![true, true, false, true])),
    )) as ArrayRef;

    // ListView<Int32>
    let list_view_i32 = Arc::new(ListViewArray::new(
        Arc::new(Field::new("item", DataType::Int32, true)),
        ScalarBuffer::from(vec![0_i32, 2, 0, 3]),
        ScalarBuffer::from(vec![2_i32, 0, 0, 1]),
        ll_vals,
        Some(NullBuffer::from(vec![true, true, false, true])),
    )) as ArrayRef;

    // FixedSizeList<Int32, 2>
    let fsl_vals = Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50, 60, 70, 80])) as ArrayRef;
    let fixed_list_i32 = Arc::new(FixedSizeListArray::new(
        Arc::new(Field::new("item", DataType::Int32, false)),
        2,
        fsl_vals,
        Some(NullBuffer::from(vec![true, false, true, true])),
    )) as ArrayRef;

    // Struct { z: Float64, a: Utf8 }
    let f_z = Arc::new(Field::new("z", DataType::Float64, true));
    let f_a = Arc::new(Field::new("a", DataType::Utf8, true));
    let c_z = Arc::new(Float64Array::from(vec![
        Some(-0.0),
        Some(f64::NAN),
        None,
        Some(2.5),
    ])) as ArrayRef;
    let c_a = Arc::new(StringArray::from(vec![
        Some("s0"),
        Some("s1"),
        Some("s2"),
        None,
    ])) as ArrayRef;
    let struct_col = Arc::new(StructArray::new(
        Fields::from(vec![f_z, f_a]),
        vec![c_z, c_a],
        Some(NullBuffer::from(vec![true, true, false, true])),
    )) as ArrayRef;

    // Map<Utf8, Float64>
    let mut mb = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    mb.keys().append_value("b");
    mb.values().append_value(-0.0);
    mb.keys().append_value("a");
    mb.values()
        .append_value(f64::from_bits(0x7ff8_0000_0000_00ab));
    mb.append(true).expect("map row 0");
    mb.append(true).expect("map row 1");
    mb.append(false).expect("map row 2");
    mb.keys().append_value("only");
    mb.values().append_null();
    mb.append(true).expect("map row 3");
    let map_col = Arc::new(mb.finish()) as ArrayRef;

    let cols: Vec<(&str, ArrayRef)> = vec![
        ("id", Arc::new(Int64Array::from(vec![1, 2, 3, 4]))),
        ("dict_pk", dict_pk),
        ("dict_str", dict_str),
        ("dict_f64", dict_f64),
        ("ree_str", ree_str),
        ("ree_f64", ree_f64),
        ("list_f64", list_f64),
        ("large_list_i32", large_list_i32),
        ("list_view_i32", list_view_i32),
        ("fixed_list_i32", fixed_list_i32),
        ("struct_col", struct_col),
        ("map_col", map_col),
    ];

    let fields: Vec<Field> = cols
        .iter()
        .map(|(name, arr)| Field::new(*name, arr.data_type().clone(), true))
        .collect();
    let arrays: Vec<ArrayRef> = cols.iter().map(|(_, arr)| Arc::clone(arr)).collect();
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).expect("nested batch");

    let pk_indices = vec![0, 1];
    let pk_names = vec!["id", "dict_pk"];
    let val_indices: Vec<usize> = (2..batch.num_columns()).collect();
    let val_names: Vec<&'static str> = cols[2..].iter().map(|(n, _)| *n).collect();

    (batch, pk_indices, pk_names, val_indices, val_names)
}

fn compute_scenarios() -> GoldenSuite {
    let mut scenarios = Vec::new();

    // Scenario 1: primitives_and_temporal
    {
        let (batch, pk_idx, pk_names, val_idx, val_names) = build_primitives_and_temporal();
        let mut hasher = ColumnarHasher::new();
        let pk_hashes = hasher
            .hash_columns(&batch, &pk_idx, &pk_names)
            .expect("pk hash primitives")
            .iter()
            .copied()
            .map(hex_u128)
            .collect();
        let val_hashes = hasher
            .hash_columns_u64(&batch, &val_idx, &val_names)
            .expect("val hash primitives")
            .iter()
            .copied()
            .map(hex_u64)
            .collect();
        scenarios.push(GoldenScenario {
            name: "primitives_and_temporal".to_owned(),
            pk_hashes,
            val_hashes,
            canonicalized_float_count: hasher.canonicalized_float_count(),
        });
    }

    // Scenario 2: nested_and_encoded
    {
        let (batch, pk_idx, pk_names, val_idx, val_names) = build_nested_and_encoded();
        let mut hasher = ColumnarHasher::new();
        let pk_hashes = hasher
            .hash_columns(&batch, &pk_idx, &pk_names)
            .expect("pk hash nested")
            .iter()
            .copied()
            .map(hex_u128)
            .collect();
        let val_hashes = hasher
            .hash_columns_u64(&batch, &val_idx, &val_names)
            .expect("val hash nested")
            .iter()
            .copied()
            .map(hex_u64)
            .collect();
        scenarios.push(GoldenScenario {
            name: "nested_and_encoded".to_owned(),
            pk_hashes,
            val_hashes,
            canonicalized_float_count: hasher.canonicalized_float_count(),
        });
    }

    // Scenario 3: default_scalars_mix
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![101, 102, 103])),
                Arc::new(StringArray::from(vec![Some("x"), None, Some("z")])),
            ],
        )
        .expect("default batch");

        let d_null = DefaultScalar::Null;
        let d_bool = DefaultScalar::Bool(true);
        let d_int = DefaultScalar::Int(-42);
        let d_uint = DefaultScalar::UInt(9001);
        let d_f32 = DefaultScalar::Float32(-0.0);
        let d_f64 = DefaultScalar::Float64(f64::from_bits(0x7ff8_0000_0000_9999));
        let d_dec = DefaultScalar::decimal128(123_400, 3);
        let d_str = DefaultScalar::String("default-str".to_owned());
        let d_bin = DefaultScalar::Binary(vec![0xde, 0xad, 0xbe, 0xef]);
        let d_date = DefaultScalar::DateDays(19_723);
        let d_ts =
            DefaultScalar::timestamp_from_unit(1_704_067_200, TimeUnit::Second, TzKind::UtcInstant);
        let d_list = DefaultScalar::List(vec![
            DefaultScalar::Float64(-0.0),
            DefaultScalar::Float64(f64::NAN),
            DefaultScalar::Null,
        ]);
        let d_struct = DefaultScalar::Struct(vec![
            ("z".to_owned(), DefaultScalar::Float64(-0.0)),
            ("a".to_owned(), DefaultScalar::String("hi".to_owned())),
        ]);
        let d_map = DefaultScalar::Map(vec![
            (
                DefaultScalar::String("k2".to_owned()),
                DefaultScalar::Float64(f64::NAN),
            ),
            (
                DefaultScalar::String("k1".to_owned()),
                DefaultScalar::Float64(-0.0),
            ),
        ]);

        let pk_specs = vec![
            ColumnHashSpec {
                canonical_name: "d_date",
                input: ColumnInput::Default(&d_date),
            },
            ColumnHashSpec {
                canonical_name: "id",
                input: ColumnInput::BatchCol(0),
            },
        ];
        let val_specs = vec![
            ColumnHashSpec {
                canonical_name: "d_bin",
                input: ColumnInput::Default(&d_bin),
            },
            ColumnHashSpec {
                canonical_name: "d_bool",
                input: ColumnInput::Default(&d_bool),
            },
            ColumnHashSpec {
                canonical_name: "d_dec",
                input: ColumnInput::Default(&d_dec),
            },
            ColumnHashSpec {
                canonical_name: "d_f32",
                input: ColumnInput::Default(&d_f32),
            },
            ColumnHashSpec {
                canonical_name: "d_f64",
                input: ColumnInput::Default(&d_f64),
            },
            ColumnHashSpec {
                canonical_name: "d_int",
                input: ColumnInput::Default(&d_int),
            },
            ColumnHashSpec {
                canonical_name: "d_list",
                input: ColumnInput::Default(&d_list),
            },
            ColumnHashSpec {
                canonical_name: "d_map",
                input: ColumnInput::Default(&d_map),
            },
            ColumnHashSpec {
                canonical_name: "d_null",
                input: ColumnInput::Default(&d_null),
            },
            ColumnHashSpec {
                canonical_name: "d_str",
                input: ColumnInput::Default(&d_str),
            },
            ColumnHashSpec {
                canonical_name: "d_struct",
                input: ColumnInput::Default(&d_struct),
            },
            ColumnHashSpec {
                canonical_name: "d_ts",
                input: ColumnInput::Default(&d_ts),
            },
            ColumnHashSpec {
                canonical_name: "d_uint",
                input: ColumnInput::Default(&d_uint),
            },
            ColumnHashSpec {
                canonical_name: "tag",
                input: ColumnInput::BatchCol(1),
            },
        ];

        let mut hasher = ColumnarHasher::new();
        let pk_hashes = hasher
            .hash_columns_with_defaults(&batch, &pk_specs)
            .expect("pk defaults")
            .iter()
            .copied()
            .map(hex_u128)
            .collect();
        let val_hashes = hasher
            .hash_columns_with_defaults_u64(&batch, &val_specs)
            .expect("val defaults")
            .iter()
            .copied()
            .map(hex_u64)
            .collect();
        scenarios.push(GoldenScenario {
            name: "default_scalars_mix".to_owned(),
            pk_hashes,
            val_hashes,
            canonicalized_float_count: hasher.canonicalized_float_count(),
        });
    }

    // Scenario 4: decimal_mixed_scales
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("pk_dec", DataType::Decimal128(38, 3), false),
            Field::new("val_dec", DataType::Decimal256(76, 1), true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(
                    Decimal128Array::from(vec![123_400, -500, 0, 99_000])
                        .with_precision_and_scale(38, 3)
                        .expect("pk dec128"),
                ),
                Arc::new(
                    Decimal256Array::from(vec![
                        Some(i256::from_i128(1234)),
                        Some(i256::from_i128(-5)),
                        Some(i256::from_i128(0)),
                        None,
                    ])
                    .with_precision_and_scale(76, 1)
                    .expect("val dec256"),
                ),
            ],
        )
        .expect("decimal batch");

        let mut hasher = ColumnarHasher::new();
        let pk_hashes = hasher
            .hash_columns(&batch, &[0], &["pk_dec"])
            .expect("pk decimal")
            .iter()
            .copied()
            .map(hex_u128)
            .collect();
        let val_hashes = hasher
            .hash_columns_u64(&batch, &[1], &["val_dec"])
            .expect("val decimal")
            .iter()
            .copied()
            .map(hex_u64)
            .collect();
        scenarios.push(GoldenScenario {
            name: "decimal_mixed_scales".to_owned(),
            pk_hashes,
            val_hashes,
            canonicalized_float_count: hasher.canonicalized_float_count(),
        });
    }

    GoldenSuite {
        version: 1,
        scenarios,
    }
}

#[test]
fn golden_v1_vectors_match_frozen_hashes() {
    let actual = compute_scenarios();
    let expected: GoldenSuite =
        serde_json::from_str(FROZEN_GOLDEN_JSON).expect("valid frozen golden_v1_hashes.json");

    assert_eq!(actual.version, expected.version);
    assert_eq!(actual.scenarios.len(), expected.scenarios.len());

    let expected_map: BTreeMap<&str, &GoldenScenario> = expected
        .scenarios
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    for scenario in &actual.scenarios {
        let exp = expected_map
            .get(scenario.name.as_str())
            .expect("missing scenario in golden_v1_hashes.json");
        assert_eq!(
            scenario, *exp,
            "golden v1 mismatch in scenario `{}`",
            scenario.name
        );
    }
}

#[test]
fn golden_v1_canonical_equivalences() {
    // 1. Decimal128(123400, 3) == Decimal256(1234, 1)
    let dec128_schema = Arc::new(Schema::new(vec![Field::new(
        "d",
        DataType::Decimal128(38, 3),
        true,
    )]));
    let dec256_schema = Arc::new(Schema::new(vec![Field::new(
        "d",
        DataType::Decimal256(76, 1),
        true,
    )]));
    let b128 = RecordBatch::try_new(
        dec128_schema,
        vec![Arc::new(
            Decimal128Array::from(vec![Some(123_400), Some(-500), Some(0), None])
                .with_precision_and_scale(38, 3)
                .expect("b128"),
        )],
    )
    .expect("batch 128");
    let b256 = RecordBatch::try_new(
        dec256_schema,
        vec![Arc::new(
            Decimal256Array::from(vec![
                Some(i256::from_i128(1234)),
                Some(i256::from_i128(-5)),
                Some(i256::from_i128(0)),
                None,
            ])
            .with_precision_and_scale(76, 1)
            .expect("b256"),
        )],
    )
    .expect("batch 256");
    let mut h1 = ColumnarHasher::new();
    let mut h2 = ColumnarHasher::new();
    assert_eq!(
        h1.hash_columns(&b128, &[0], &["d"]).expect("h1"),
        h2.hash_columns(&b256, &[0], &["d"]).expect("h2")
    );

    // 2. -0.0 == +0.0 and distinct NaN payloads produce identical hashes
    let f_schema = Arc::new(Schema::new(vec![Field::new("f", DataType::Float64, false)]));
    let bf1 = RecordBatch::try_new(
        Arc::clone(&f_schema),
        vec![Arc::new(Float64Array::from(vec![
            -0.0,
            f64::from_bits(0x7ff8_0000_0000_1234),
        ]))],
    )
    .expect("bf1");
    let bf2 = RecordBatch::try_new(
        f_schema,
        vec![Arc::new(Float64Array::from(vec![
            0.0,
            f64::from_bits(0x7ff0_0000_0000_0001),
        ]))],
    )
    .expect("bf2");
    assert_eq!(
        h1.hash_columns(&bf1, &[0], &["f"]).expect("bf1 hash"),
        h2.hash_columns(&bf2, &[0], &["f"]).expect("bf2 hash")
    );

    // 3. Map entry-order invariance & DefaultScalar parity
    let mut mb = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    mb.keys().append_value("k2");
    mb.values().append_value(f64::NAN);
    mb.keys().append_value("k1");
    mb.values().append_value(-0.0);
    mb.append(true).expect("map");
    let map_arr = Arc::new(mb.finish()) as ArrayRef;
    let map_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "m",
            map_arr.data_type().clone(),
            true,
        )])),
        vec![map_arr],
    )
    .expect("map batch");

    let d_map = DefaultScalar::Map(vec![
        (
            DefaultScalar::String("k1".to_owned()),
            DefaultScalar::Float64(0.0),
        ),
        (
            DefaultScalar::String("k2".to_owned()),
            DefaultScalar::Float64(f64::from_bits(0x7ff8_0000_0000_4321)),
        ),
    ]);
    let mut hm1 = ColumnarHasher::new();
    let mut hm2 = ColumnarHasher::new();
    let physical = hm1
        .hash_columns(&map_batch, &[0], &["m"])
        .expect("physical map");
    let defaulted = hm2
        .hash_columns_with_defaults(
            &map_batch,
            &[ColumnHashSpec {
                canonical_name: "m",
                input: ColumnInput::Default(&d_map),
            }],
        )
        .expect("default map");
    assert_eq!(physical, defaulted);
}
