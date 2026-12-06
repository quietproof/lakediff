use std::fmt::Write as _;

use arrow_array::types::{
    ArrowDictionaryKeyType, ArrowPrimitiveType, Date32Type, Date64Type, DurationMicrosecondType,
    DurationMillisecondType, DurationNanosecondType, DurationSecondType, Float32Type, Float64Type,
    Int8Type, Int16Type, Int32Type, Int64Type, RunEndIndexType, Time32MillisecondType,
    Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, Decimal32Array, Decimal64Array,
    Decimal128Array, Decimal256Array, DictionaryArray, FixedSizeBinaryArray, FixedSizeListArray,
    Float16Array, GenericListArray, GenericListViewArray, IntervalDayTimeArray,
    IntervalMonthDayNanoArray, IntervalYearMonthArray, LargeBinaryArray, LargeStringArray,
    MapArray, OffsetSizeTrait, PrimitiveArray, RunArray, StringArray, StringViewArray, StructArray,
};
use arrow_buffer::ArrowNativeType;
use arrow_schema::{DataType, IntervalUnit, TimeUnit};

pub(crate) fn format_hex_bytes(bytes: &[u8], max_bytes: Option<usize>) -> String {
    let limit = max_bytes.unwrap_or(bytes.len()).min(bytes.len());
    let mut out = String::with_capacity(2 + limit * 2 + 3);
    out.push_str("0x");
    for &b in &bytes[..limit] {
        let _ = write!(out, "{b:02x}");
    }
    if limit < bytes.len() {
        out.push_str("...");
    }
    out
}

pub(crate) fn format_decimal_str(raw_int: &str, scale: i8) -> String {
    if scale == 0 {
        return raw_int.to_owned();
    }
    if scale < 0 {
        if raw_int == "0" {
            return "0".to_owned();
        }
        let zeros = usize::from(scale.unsigned_abs());
        let mut out = String::with_capacity(raw_int.len() + zeros);
        out.push_str(raw_int);
        for _ in 0..zeros {
            out.push('0');
        }
        return out;
    }
    let (neg, digits) = match raw_int.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", raw_int),
    };
    let s = usize::from(scale as u8);
    if digits.len() <= s {
        format!("{neg}0.{digits:0>s$}")
    } else {
        let split = digits.len() - s;
        format!("{neg}{}.{}", &digits[..split], &digits[split..])
    }
}

pub(crate) fn format_arrow_cell(
    array: &dyn Array,
    row: usize,
    max_items: usize,
    max_chars: usize,
) -> String {
    format_arrow_cell_depth(array, row, max_items, max_chars, 0, false)
}

/// Exact JSON rendering of one Arrow cell for machine-readable exports and key samples.
///
/// * integers → exact JSON integers (no `f64` rounding above 2^53)
/// * finite floats → JSON numbers; `NaN`/`±inf` → strings
/// * decimals, dates, timestamps, times, durations, intervals, binary, nested → exact strings
/// * dictionary / run-end encoded cells are unwrapped to their logical value
pub(crate) fn arrow_cell_to_json(array: &dyn Array, row: usize) -> serde_json::Value {
    use serde_json::Value;
    if row >= array.len() || array.is_null(row) {
        return Value::Null;
    }
    match array.data_type() {
        DataType::Null => Value::Null,
        DataType::Boolean => array
            .as_any()
            .downcast_ref::<BooleanArray>()
            .map_or(Value::Null, |a| Value::Bool(a.value(row))),
        DataType::Int8 => json_i64::<Int8Type>(array, row),
        DataType::Int16 => json_i64::<Int16Type>(array, row),
        DataType::Int32 => json_i64::<Int32Type>(array, row),
        DataType::Int64 => json_i64::<Int64Type>(array, row),
        DataType::UInt8 => json_u64::<UInt8Type>(array, row),
        DataType::UInt16 => json_u64::<UInt16Type>(array, row),
        DataType::UInt32 => json_u64::<UInt32Type>(array, row),
        DataType::UInt64 => json_u64::<UInt64Type>(array, row),
        DataType::Float16 => array
            .as_any()
            .downcast_ref::<Float16Array>()
            .map_or(Value::Null, |a| json_f64(f64::from(a.value(row).to_f32()))),
        DataType::Float32 => array
            .as_any()
            .downcast_ref::<PrimitiveArray<Float32Type>>()
            .map_or(Value::Null, |a| json_f64(f64::from(a.value(row)))),
        DataType::Float64 => array
            .as_any()
            .downcast_ref::<PrimitiveArray<Float64Type>>()
            .map_or(Value::Null, |a| json_f64(a.value(row))),
        DataType::Utf8 => array
            .as_any()
            .downcast_ref::<StringArray>()
            .map_or(Value::Null, |a| Value::String(a.value(row).to_owned())),
        DataType::LargeUtf8 => array
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .map_or(Value::Null, |a| Value::String(a.value(row).to_owned())),
        DataType::Utf8View => array
            .as_any()
            .downcast_ref::<StringViewArray>()
            .map_or(Value::Null, |a| Value::String(a.value(row).to_owned())),
        DataType::Dictionary(key_dt, _) => match key_dt.as_ref() {
            DataType::Int8 => json_dict::<Int8Type>(array, row),
            DataType::Int16 => json_dict::<Int16Type>(array, row),
            DataType::Int32 => json_dict::<Int32Type>(array, row),
            DataType::Int64 => json_dict::<Int64Type>(array, row),
            DataType::UInt8 => json_dict::<UInt8Type>(array, row),
            DataType::UInt16 => json_dict::<UInt16Type>(array, row),
            DataType::UInt32 => json_dict::<UInt32Type>(array, row),
            DataType::UInt64 => json_dict::<UInt64Type>(array, row),
            _ => Value::String(format_arrow_cell(array, row, usize::MAX, usize::MAX)),
        },
        DataType::RunEndEncoded(run_dt, _) => match run_dt.data_type() {
            DataType::Int16 => json_ree::<arrow_array::types::Int16Type>(array, row),
            DataType::Int32 => json_ree::<Int32Type>(array, row),
            DataType::Int64 => json_ree::<Int64Type>(array, row),
            _ => Value::String(format_arrow_cell(array, row, usize::MAX, usize::MAX)),
        },
        _ => Value::String(format_arrow_cell(array, row, usize::MAX, usize::MAX)),
    }
}

fn json_f64(v: f64) -> serde_json::Value {
    serde_json::Number::from_f64(v).map_or_else(
        || serde_json::Value::String(v.to_string()),
        serde_json::Value::Number,
    )
}

fn json_i64<T: ArrowPrimitiveType>(array: &dyn Array, row: usize) -> serde_json::Value
where
    T::Native: Into<i64>,
{
    array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .map_or(serde_json::Value::Null, |a| {
            serde_json::Value::from(a.value(row).into())
        })
}

fn json_u64<T: ArrowPrimitiveType>(array: &dyn Array, row: usize) -> serde_json::Value
where
    T::Native: Into<u64>,
{
    array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .map_or(serde_json::Value::Null, |a| {
            serde_json::Value::from(a.value(row).into())
        })
}

fn json_dict<K: ArrowDictionaryKeyType>(array: &dyn Array, row: usize) -> serde_json::Value {
    let Some(dict) = array.as_any().downcast_ref::<DictionaryArray<K>>() else {
        return serde_json::Value::Null;
    };
    let Some(idx) = dict.keys().value(row).to_usize() else {
        return serde_json::Value::Null;
    };
    arrow_cell_to_json(dict.values().as_ref(), idx)
}

fn json_ree<R: RunEndIndexType>(array: &dyn Array, row: usize) -> serde_json::Value {
    let Some(run) = array.as_any().downcast_ref::<RunArray<R>>() else {
        return serde_json::Value::Null;
    };
    let physical = run.get_physical_index(row);
    arrow_cell_to_json(run.values().as_ref(), physical)
}

pub(crate) fn format_sample_cell(array: &dyn Array, row: usize, max_chars: usize) -> String {
    format_arrow_cell_depth(array, row, 64, max_chars, 0, true)
}

pub(crate) fn format_truncated_str(s: &str, max_chars: usize) -> String {
    if s.len() <= max_chars {
        return s.to_owned();
    }
    if max_chars == 0 {
        return "…".to_owned();
    }
    let mut out = String::with_capacity(max_chars + 3);
    let mut cut = max_chars.min(s.len());
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    out.push_str(&s[..cut]);
    out.push('…');
    out
}

fn format_str_cell(s: &str, max_chars: usize, quote_ambiguous: bool) -> String {
    if !quote_ambiguous {
        return format_truncated_str(s, max_chars);
    }
    if s.is_empty() {
        return "\"\"".to_owned();
    }
    if s == "NULL" {
        return "\"NULL\"".to_owned();
    }
    let has_edge_ws = s.chars().next().is_some_and(char::is_whitespace)
        || s.chars().next_back().is_some_and(char::is_whitespace);
    let truncated = format_truncated_str(s, max_chars);
    if has_edge_ws {
        format!("\"{truncated}\"")
    } else {
        truncated
    }
}

fn format_arrow_cell_depth(
    array: &dyn Array,
    row: usize,
    max_items: usize,
    max_chars: usize,
    depth: usize,
    quote_ambiguous: bool,
) -> String {
    if row >= array.len() || array.is_null(row) {
        return "NULL".to_owned();
    }
    if depth >= 16 {
        return "...".to_owned();
    }

    match array.data_type() {
        DataType::Null => "NULL".to_owned(),
        DataType::Boolean => array
            .as_any()
            .downcast_ref::<BooleanArray>()
            .map_or_else(|| "NULL".to_owned(), |a| a.value(row).to_string()),
        DataType::Int8 => fmt_prim::<Int8Type>(array, row),
        DataType::Int16 => fmt_prim::<Int16Type>(array, row),
        DataType::Int32 => fmt_prim::<Int32Type>(array, row),
        DataType::Int64 => fmt_prim::<Int64Type>(array, row),
        DataType::UInt8 => fmt_prim::<UInt8Type>(array, row),
        DataType::UInt16 => fmt_prim::<UInt16Type>(array, row),
        DataType::UInt32 => fmt_prim::<UInt32Type>(array, row),
        DataType::UInt64 => fmt_prim::<UInt64Type>(array, row),
        DataType::Float16 => array.as_any().downcast_ref::<Float16Array>().map_or_else(
            || "NULL".to_owned(),
            |a| format!("{}", a.value(row).to_f32()),
        ),
        DataType::Float32 => fmt_prim::<Float32Type>(array, row),
        DataType::Float64 => fmt_prim::<Float64Type>(array, row),
        DataType::Utf8 => array.as_any().downcast_ref::<StringArray>().map_or_else(
            || "NULL".to_owned(),
            |a| format_str_cell(a.value(row), max_chars, quote_ambiguous),
        ),
        DataType::LargeUtf8 => array
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .map_or_else(
                || "NULL".to_owned(),
                |a| format_str_cell(a.value(row), max_chars, quote_ambiguous),
            ),
        DataType::Utf8View => array
            .as_any()
            .downcast_ref::<StringViewArray>()
            .map_or_else(
                || "NULL".to_owned(),
                |a| format_str_cell(a.value(row), max_chars, quote_ambiguous),
            ),
        DataType::Binary => array.as_any().downcast_ref::<BinaryArray>().map_or_else(
            || "NULL".to_owned(),
            |a| format_hex_bytes(a.value(row), Some(max_chars / 2)),
        ),
        DataType::LargeBinary => array
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .map_or_else(
                || "NULL".to_owned(),
                |a| format_hex_bytes(a.value(row), Some(max_chars / 2)),
            ),
        DataType::BinaryView => array
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .map_or_else(
                || "NULL".to_owned(),
                |a| format_hex_bytes(a.value(row), Some(max_chars / 2)),
            ),
        DataType::FixedSizeBinary(_) => array
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .map_or_else(
                || "NULL".to_owned(),
                |a| format_hex_bytes(a.value(row), Some(max_chars / 2)),
            ),
        DataType::Date32 => prim_value::<Date32Type>(array, row)
            .map_or_else(|| "NULL".to_owned(), |d| format_iso_date(i128::from(d))),
        DataType::Date64 => prim_value::<Date64Type>(array, row).map_or_else(
            || "NULL".to_owned(),
            |ms| {
                let ms128 = i128::from(ms);
                if ms128.rem_euclid(86_400_000) == 0 {
                    format_iso_date(ms128.div_euclid(86_400_000))
                } else {
                    format_iso_timestamp_nanos(ms128 * 1_000_000, Some("UTC"))
                }
            },
        ),
        DataType::Time32(unit) => match unit {
            TimeUnit::Second => prim_value::<Time32SecondType>(array, row).map_or_else(
                || "NULL".to_owned(),
                |s| format_iso_time_nanos(i128::from(s) * 1_000_000_000, s),
            ),
            TimeUnit::Millisecond => prim_value::<Time32MillisecondType>(array, row).map_or_else(
                || "NULL".to_owned(),
                |ms| format_iso_time_nanos(i128::from(ms) * 1_000_000, ms),
            ),
            _ => format!("<{:?}[{row}]>", array.data_type()),
        },
        DataType::Time64(unit) => match unit {
            TimeUnit::Microsecond => prim_value::<Time64MicrosecondType>(array, row).map_or_else(
                || "NULL".to_owned(),
                |us| format_iso_time_nanos(i128::from(us) * 1_000, us),
            ),
            TimeUnit::Nanosecond => prim_value::<Time64NanosecondType>(array, row).map_or_else(
                || "NULL".to_owned(),
                |ns| format_iso_time_nanos(i128::from(ns), ns),
            ),
            _ => format!("<{:?}[{row}]>", array.data_type()),
        },
        DataType::Timestamp(unit, tz) => {
            let tz_ref = tz.as_deref();
            match unit {
                TimeUnit::Second => prim_value::<TimestampSecondType>(array, row).map_or_else(
                    || "NULL".to_owned(),
                    |s| format_iso_timestamp_nanos(i128::from(s) * 1_000_000_000, tz_ref),
                ),
                TimeUnit::Millisecond => prim_value::<TimestampMillisecondType>(array, row)
                    .map_or_else(
                        || "NULL".to_owned(),
                        |ms| format_iso_timestamp_nanos(i128::from(ms) * 1_000_000, tz_ref),
                    ),
                TimeUnit::Microsecond => prim_value::<TimestampMicrosecondType>(array, row)
                    .map_or_else(
                        || "NULL".to_owned(),
                        |us| format_iso_timestamp_nanos(i128::from(us) * 1_000, tz_ref),
                    ),
                TimeUnit::Nanosecond => prim_value::<TimestampNanosecondType>(array, row)
                    .map_or_else(
                        || "NULL".to_owned(),
                        |ns| format_iso_timestamp_nanos(i128::from(ns), tz_ref),
                    ),
            }
        }
        DataType::Duration(unit) => match unit {
            TimeUnit::Second => {
                format!("{}s", fmt_prim::<DurationSecondType>(array, row))
            }
            TimeUnit::Millisecond => {
                format!("{}ms", fmt_prim::<DurationMillisecondType>(array, row))
            }
            TimeUnit::Microsecond => {
                format!("{}us", fmt_prim::<DurationMicrosecondType>(array, row))
            }
            TimeUnit::Nanosecond => {
                format!("{}ns", fmt_prim::<DurationNanosecondType>(array, row))
            }
        },
        DataType::Interval(unit) => match unit {
            IntervalUnit::YearMonth => array
                .as_any()
                .downcast_ref::<IntervalYearMonthArray>()
                .map_or_else(|| "NULL".to_owned(), |a| format!("{} months", a.value(row))),
            IntervalUnit::DayTime => array
                .as_any()
                .downcast_ref::<IntervalDayTimeArray>()
                .map_or_else(
                    || "NULL".to_owned(),
                    |a| {
                        let v = a.value(row);
                        format!("{} days {} ms", v.days, v.milliseconds)
                    },
                ),
            IntervalUnit::MonthDayNano => array
                .as_any()
                .downcast_ref::<IntervalMonthDayNanoArray>()
                .map_or_else(
                    || "NULL".to_owned(),
                    |a| {
                        let v = a.value(row);
                        format!("{} months {} days {} ns", v.months, v.days, v.nanoseconds)
                    },
                ),
        },
        DataType::Decimal32(_, scale) => {
            array.as_any().downcast_ref::<Decimal32Array>().map_or_else(
                || "NULL".to_owned(),
                |a| format_decimal_str(&a.value(row).to_string(), *scale),
            )
        }
        DataType::Decimal64(_, scale) => {
            array.as_any().downcast_ref::<Decimal64Array>().map_or_else(
                || "NULL".to_owned(),
                |a| format_decimal_str(&a.value(row).to_string(), *scale),
            )
        }
        DataType::Decimal128(_, scale) => array
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .map_or_else(
                || "NULL".to_owned(),
                |a| format_decimal_str(&a.value(row).to_string(), *scale),
            ),
        DataType::Decimal256(_, scale) => array
            .as_any()
            .downcast_ref::<Decimal256Array>()
            .map_or_else(
                || "NULL".to_owned(),
                |a| format_decimal_str(&a.value(row).to_string(), *scale),
            ),
        DataType::Dictionary(key_dt, _) => match key_dt.as_ref() {
            DataType::Int8 => {
                fmt_dict::<Int8Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            DataType::Int16 => {
                fmt_dict::<Int16Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            DataType::Int32 => {
                fmt_dict::<Int32Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            DataType::Int64 => {
                fmt_dict::<Int64Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            DataType::UInt8 => {
                fmt_dict::<UInt8Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            DataType::UInt16 => {
                fmt_dict::<UInt16Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            DataType::UInt32 => {
                fmt_dict::<UInt32Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            DataType::UInt64 => {
                fmt_dict::<UInt64Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            _ => format!("<{:?}[{row}]>", array.data_type()),
        },
        DataType::RunEndEncoded(re_field, _) => match re_field.data_type() {
            DataType::Int16 => {
                fmt_ree::<Int16Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            DataType::Int32 => {
                fmt_ree::<Int32Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            DataType::Int64 => {
                fmt_ree::<Int64Type>(array, row, max_items, max_chars, depth, quote_ambiguous)
            }
            _ => format!("<{:?}[{row}]>", array.data_type()),
        },
        DataType::List(_) => fmt_generic_list::<i32>(array, row, max_items, max_chars, depth),
        DataType::LargeList(_) => fmt_generic_list::<i64>(array, row, max_items, max_chars, depth),
        DataType::ListView(_) => {
            fmt_generic_list_view::<i32>(array, row, max_items, max_chars, depth)
        }
        DataType::LargeListView(_) => {
            fmt_generic_list_view::<i64>(array, row, max_items, max_chars, depth)
        }
        DataType::FixedSizeList(_, _) => {
            fmt_fixed_size_list(array, row, max_items, max_chars, depth)
        }
        DataType::Struct(_) => fmt_struct(array, row, max_items, max_chars, depth),
        DataType::Map(_, _) => fmt_map(array, row, max_items, max_chars, depth),
        dt => format!("<{dt:?}[{row}]>"),
    }
}

fn fmt_prim<T: ArrowPrimitiveType>(array: &dyn Array, row: usize) -> String
where
    T::Native: std::fmt::Display,
{
    array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .map_or_else(|| "NULL".to_owned(), |a| a.value(row).to_string())
}

fn fmt_dict<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
    row: usize,
    max_items: usize,
    max_chars: usize,
    depth: usize,
    quote_ambiguous: bool,
) -> String {
    let Some(dict) = array.as_any().downcast_ref::<DictionaryArray<K>>() else {
        return "NULL".to_owned();
    };
    let val_idx = dict.keys().value(row).as_usize();
    format_arrow_cell_depth(
        dict.values().as_ref(),
        val_idx,
        max_items,
        max_chars,
        depth + 1,
        quote_ambiguous,
    )
}

fn fmt_ree<R: RunEndIndexType>(
    array: &dyn Array,
    row: usize,
    max_items: usize,
    max_chars: usize,
    depth: usize,
    quote_ambiguous: bool,
) -> String {
    let Some(run) = array.as_any().downcast_ref::<RunArray<R>>() else {
        return "NULL".to_owned();
    };
    let run_ends = run.run_ends();
    let target = row + run_ends.offset();
    let phys_idx = run_ends
        .values()
        .partition_point(|&end| end.as_usize() <= target);
    format_arrow_cell_depth(
        run.values().as_ref(),
        phys_idx,
        max_items,
        max_chars,
        depth + 1,
        quote_ambiguous,
    )
}

fn truncate_utf8_safe(out: &mut String, max_bytes: usize) {
    let mut cut = max_bytes.min(out.len());
    while cut > 0 && !out.is_char_boundary(cut) {
        cut -= 1;
    }
    out.truncate(cut);
}

fn fmt_slice_items(
    values: &dyn Array,
    start: usize,
    len: usize,
    max_items: usize,
    max_chars: usize,
    depth: usize,
) -> String {
    let mut out = String::from("[");
    let count = len.min(max_items);
    for i in 0..count {
        if i > 0 {
            out.push_str(", ");
        }
        let item =
            format_arrow_cell_depth(values, start + i, max_items, max_chars, depth + 1, false);
        out.push_str(&item);
        if out.len() >= max_chars {
            truncate_utf8_safe(&mut out, max_chars);
            out.push_str(", ...]");
            return out;
        }
    }
    if len > count {
        if count > 0 {
            out.push_str(", ");
        }
        out.push_str("...");
    }
    out.push(']');
    out
}

fn fmt_generic_list<O: OffsetSizeTrait>(
    array: &dyn Array,
    row: usize,
    max_items: usize,
    max_chars: usize,
    depth: usize,
) -> String {
    let Some(list) = array.as_any().downcast_ref::<GenericListArray<O>>() else {
        return "NULL".to_owned();
    };
    let offsets = list.value_offsets();
    let start = offsets[row].as_usize();
    let end = offsets[row + 1].as_usize();
    fmt_slice_items(
        list.values().as_ref(),
        start,
        end.saturating_sub(start),
        max_items,
        max_chars,
        depth,
    )
}

fn fmt_generic_list_view<O: OffsetSizeTrait>(
    array: &dyn Array,
    row: usize,
    max_items: usize,
    max_chars: usize,
    depth: usize,
) -> String {
    let Some(lv) = array.as_any().downcast_ref::<GenericListViewArray<O>>() else {
        return "NULL".to_owned();
    };
    let start = lv.value_offset(row).as_usize();
    let len = lv.value_size(row).as_usize();
    fmt_slice_items(
        lv.values().as_ref(),
        start,
        len,
        max_items,
        max_chars,
        depth,
    )
}

fn fmt_fixed_size_list(
    array: &dyn Array,
    row: usize,
    max_items: usize,
    max_chars: usize,
    depth: usize,
) -> String {
    let Some(fsl) = array.as_any().downcast_ref::<FixedSizeListArray>() else {
        return "NULL".to_owned();
    };
    let len = usize::try_from(fsl.value_length()).unwrap_or(0);
    let start = (fsl.offset() + row).saturating_mul(len);
    fmt_slice_items(
        fsl.values().as_ref(),
        start,
        len,
        max_items,
        max_chars,
        depth,
    )
}

fn fmt_struct(
    array: &dyn Array,
    row: usize,
    max_items: usize,
    max_chars: usize,
    depth: usize,
) -> String {
    let Some(st) = array.as_any().downcast_ref::<StructArray>() else {
        return "NULL".to_owned();
    };
    let mut out = String::from("{");
    let count = st.num_columns().min(max_items);
    for i in 0..count {
        if i > 0 {
            out.push_str(", ");
        }
        let fname = st.fields()[i].name();
        let val = format_arrow_cell_depth(
            st.column(i).as_ref(),
            row,
            max_items,
            max_chars,
            depth + 1,
            false,
        );
        let _ = write!(out, "{fname}: {val}");
        if out.len() >= max_chars {
            truncate_utf8_safe(&mut out, max_chars);
            out.push_str(", ...}");
            return out;
        }
    }
    if st.num_columns() > count {
        if count > 0 {
            out.push_str(", ");
        }
        out.push_str("...");
    }
    out.push('}');
    out
}

fn fmt_map(
    array: &dyn Array,
    row: usize,
    max_items: usize,
    max_chars: usize,
    depth: usize,
) -> String {
    let Some(map) = array.as_any().downcast_ref::<MapArray>() else {
        return "NULL".to_owned();
    };
    let offsets = map.offsets();
    let start = offsets[row].as_usize();
    let end = offsets[row + 1].as_usize();
    let len = end.saturating_sub(start);
    let keys = map.keys();
    let vals = map.values();

    let mut out = String::from("{");
    let count = len.min(max_items);
    for i in 0..count {
        if i > 0 {
            out.push_str(", ");
        }
        let k = format_arrow_cell_depth(
            keys.as_ref(),
            start + i,
            max_items,
            max_chars,
            depth + 1,
            false,
        );
        let v = format_arrow_cell_depth(
            vals.as_ref(),
            start + i,
            max_items,
            max_chars,
            depth + 1,
            false,
        );
        let _ = write!(out, "{k}: {v}");
        if out.len() >= max_chars {
            truncate_utf8_safe(&mut out, max_chars);
            out.push_str(", ...}");
            return out;
        }
    }
    if len > count {
        if count > 0 {
            out.push_str(", ");
        }
        out.push_str("...");
    }
    out.push('}');
    out
}

fn prim_value<T>(array: &dyn Array, row: usize) -> Option<T::Native>
where
    T: ArrowPrimitiveType,
{
    array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .map(|a| a.value(row))
}

fn civil_from_days(days_since_epoch: i128) -> (i128, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i128) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i128::from(m <= 2);
    (year, m as u32, d as u32)
}

fn format_iso_date(days_since_epoch: i128) -> String {
    let (year, month, day) = civil_from_days(days_since_epoch);
    if year < 0 {
        format!("-{:04}-{month:02}-{day:02}", year.unsigned_abs())
    } else {
        format!("{year:04}-{month:02}-{day:02}")
    }
}

fn append_hms_nanos(out: &mut String, sod_secs: u64, sub_nanos: u32) {
    let hh = sod_secs / 3600;
    let mm = (sod_secs % 3600) / 60;
    let ss = sod_secs % 60;
    let _ = write!(out, "{hh:02}:{mm:02}:{ss:02}");
    if sub_nanos != 0 {
        let frac = format!("{sub_nanos:09}");
        let trimmed = frac.trim_end_matches('0');
        let _ = write!(out, ".{trimmed}");
    }
}

fn format_iso_time_nanos<V: std::fmt::Display>(nanos: i128, raw: V) -> String {
    if !(0..86_400_000_000_000).contains(&nanos) {
        return raw.to_string();
    }
    let sod_secs = (nanos / 1_000_000_000) as u64;
    let sub_nanos = (nanos % 1_000_000_000) as u32;
    let mut out = String::with_capacity(18);
    append_hms_nanos(&mut out, sod_secs, sub_nanos);
    out
}

fn format_iso_timestamp_nanos(nanos_since_epoch: i128, tz: Option<&str>) -> String {
    const NANOS_PER_DAY: i128 = 86_400_000_000_000;
    let days = nanos_since_epoch.div_euclid(NANOS_PER_DAY);
    let rem_nanos = nanos_since_epoch.rem_euclid(NANOS_PER_DAY);
    let sod_secs = (rem_nanos / 1_000_000_000) as u64;
    let sub_nanos = (rem_nanos % 1_000_000_000) as u32;

    let mut out = format_iso_date(days);
    out.push('T');
    append_hms_nanos(&mut out, sod_secs, sub_nanos);
    if let Some(z) = tz {
        if z.eq_ignore_ascii_case("UTC") || z == "Z" || z == "+00:00" || z == "-00:00" {
            out.push('Z');
        } else {
            let _ = write!(out, "Z[{z}]");
        }
    }
    out
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::sync::Arc;

    use arrow_array::builder::{
        FixedSizeListBuilder, LargeListBuilder, ListBuilder, MapBuilder, StringBuilder,
    };
    use arrow_array::{ArrayRef, LargeStringArray, StringArray, StringViewArray, StructArray};
    use arrow_schema::{DataType, Field, Fields};

    use super::*;

    #[test]
    fn truncate_utf8_safe_handles_all_boundaries() {
        // 2-byte ('é' = 2B), 3-byte ('中' = 3B), 4-byte ('🚀' = 4B)
        for sample in [
            "aé中🚀b".to_owned(),
            "é".repeat(30),
            "中".repeat(20),
            "🚀".repeat(15),
        ] {
            for limit in 0..=sample.len() + 2 {
                let mut s = sample.clone();
                truncate_utf8_safe(&mut s, limit);
                assert!(s.len() <= limit);
                assert!(sample.starts_with(&s));
            }
        }
    }

    #[test]
    fn format_arrow_cell_multibyte_utf8_list_truncation() {
        // Exact reviewer reproducer: ['é' * 26] * 10 crossing max_chars = 512 mid-codepoint.
        let mut lb = ListBuilder::new(StringBuilder::new());
        let item = "é".repeat(26);
        for _ in 0..10 {
            lb.values().append_value(&item);
        }
        lb.append(true);
        let list_arr = lb.finish();

        let formatted = format_arrow_cell(&list_arr, 0, 64, 512);
        assert!(formatted.ends_with(", ...]"));
        assert!(std::str::from_utf8(formatted.as_bytes()).is_ok());

        // Sweep 2-byte, 3-byte, and 4-byte codepoints across every small byte boundary.
        for ch in ["é", "中", "🚀"] {
            let elem = ch.repeat(5);
            let mut lb = ListBuilder::new(StringBuilder::new());
            let mut llb = LargeListBuilder::new(StringBuilder::new());
            let mut fslb = FixedSizeListBuilder::new(StringBuilder::new(), 4);
            for _ in 0..4 {
                lb.values().append_value(&elem);
                llb.values().append_value(&elem);
                fslb.values().append_value(&elem);
            }
            lb.append(true);
            llb.append(true);
            fslb.append(true);

            let l_arr = lb.finish();
            let ll_arr = llb.finish();
            let fsl_arr = fslb.finish();

            for max_chars in 0..=64 {
                for arr in [&l_arr as &dyn Array, &ll_arr, &fsl_arr] {
                    let s = format_arrow_cell(arr, 0, 64, max_chars);
                    assert!(s.ends_with(']'), "unexpected list output `{s}`");
                }
            }
        }
    }

    #[test]
    fn format_arrow_cell_multibyte_utf8_struct_and_map_truncation() {
        for ch in ["é", "中", "🚀"] {
            let val1 = ch.repeat(10);
            let val2 = ch.repeat(10);
            let st_arr = StructArray::new(
                Fields::from(vec![
                    Field::new(format!("f1_{ch}"), DataType::Utf8, false),
                    Field::new(format!("f2_{ch}"), DataType::Utf8, false),
                    Field::new(format!("f3_{ch}"), DataType::Utf8, false),
                ]),
                vec![
                    Arc::new(StringArray::from(vec![val1.as_str()])) as ArrayRef,
                    Arc::new(StringArray::from(vec![val2.as_str()])) as ArrayRef,
                    Arc::new(StringArray::from(vec![val1.as_str()])) as ArrayRef,
                ],
                None,
            );

            let mut mb = MapBuilder::new(None, StringBuilder::new(), StringBuilder::new());
            for idx in 0..4 {
                mb.keys().append_value(format!("k{idx}_{ch}"));
                mb.values().append_value(ch.repeat(8));
            }
            mb.append(true).unwrap();
            let map_arr = mb.finish();

            for max_chars in 0..=128 {
                let s_out = format_arrow_cell(&st_arr, 0, 64, max_chars);
                assert!(s_out.ends_with('}'), "unexpected struct output `{s_out}`");
                let m_out = format_arrow_cell(&map_arr, 0, 64, max_chars);
                assert!(m_out.ends_with('}'), "unexpected map output `{m_out}`");
            }

            // Also verify default 512-byte boundary with large struct/map values.
            let big_val = ch.repeat(200);
            let big_st = StructArray::new(
                Fields::from(vec![
                    Field::new("a", DataType::Utf8, false),
                    Field::new("b", DataType::Utf8, false),
                ]),
                vec![
                    Arc::new(StringArray::from(vec![big_val.as_str()])) as ArrayRef,
                    Arc::new(StringArray::from(vec![big_val.as_str()])) as ArrayRef,
                ],
                None,
            );
            let st_512 = format_arrow_cell(&big_st, 0, 64, 512);
            assert!(st_512.ends_with(", ...}"));
        }
    }

    #[test]
    fn format_arrow_cell_top_level_multibyte_strings() {
        let sample = "café-中文-🚀-end";
        let utf8 = StringArray::from(vec![Some(sample), None]);
        let large = LargeStringArray::from(vec![Some(sample), None]);
        let view = StringViewArray::from(vec![Some(sample), None]);

        for max_chars in [0, 1, 3, 5, 10, 512] {
            for arr in [&utf8 as &dyn Array, &large, &view] {
                let out = format_arrow_cell(arr, 0, 64, max_chars);
                assert!(std::str::from_utf8(out.as_bytes()).is_ok());
                if sample.len() <= max_chars {
                    assert_eq!(out, sample);
                } else {
                    assert!(out.ends_with('…'), "expected ellipsis in `{out}`");
                    assert!(out.len() <= max_chars + '…'.len_utf8());
                }
                assert_eq!(format_arrow_cell(arr, 1, 64, max_chars), "NULL");
            }
        }
    }

    #[test]
    fn format_sample_cell_distinguishes_null_empty_and_whitespace() {
        let arr = StringArray::from(vec![
            None,
            Some(""),
            Some("NULL"),
            Some(" lead"),
            Some("trail "),
            Some("normal"),
        ]);
        assert_eq!(format_sample_cell(&arr, 0, 64), "NULL");
        assert_eq!(format_sample_cell(&arr, 1, 64), "\"\"");
        assert_eq!(format_sample_cell(&arr, 2, 64), "\"NULL\"");
        assert_eq!(format_sample_cell(&arr, 3, 64), "\" lead\"");
        assert_eq!(format_sample_cell(&arr, 4, 64), "\"trail \"");
        assert_eq!(format_sample_cell(&arr, 5, 64), "normal");
    }

    #[test]
    fn format_arrow_cell_caps_binary_hex_and_formats_duration_interval() {
        use arrow_array::{
            BinaryArray, DurationMillisecondArray, IntervalDayTimeArray, IntervalMonthDayNanoArray,
            IntervalYearMonthArray,
        };
        use arrow_buffer::{IntervalDayTime, IntervalMonthDayNano};

        let big_bin = vec![0xABu8; 1024];
        let bin_arr = BinaryArray::from(vec![big_bin.as_slice()]);
        let hex_out = format_sample_cell(&bin_arr, 0, 16);
        assert!(hex_out.starts_with("0x"));
        assert!(hex_out.ends_with("..."));
        assert_eq!(hex_out.len(), 2 + 16 + 3);

        let dur = DurationMillisecondArray::from(vec![Some(250)]);
        assert_eq!(format_sample_cell(&dur, 0, 64), "250ms");

        let ym = IntervalYearMonthArray::from(vec![Some(14)]);
        assert_eq!(format_sample_cell(&ym, 0, 64), "14 months");

        let dt = IntervalDayTimeArray::from(vec![Some(IntervalDayTime::new(2, 500))]);
        assert_eq!(format_sample_cell(&dt, 0, 64), "2 days 500 ms");

        let mdn = IntervalMonthDayNanoArray::from(vec![Some(IntervalMonthDayNano::new(1, 3, 99))]);
        assert_eq!(format_sample_cell(&mdn, 0, 64), "1 months 3 days 99 ns");
    }

    #[test]
    fn format_arrow_cell_formats_temporal_types_as_iso8601() {
        use arrow_array::{
            Date32Array, Date64Array, Time32MillisecondArray, Time32SecondArray,
            Time64MicrosecondArray, Time64NanosecondArray, TimestampMicrosecondArray,
            TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray,
        };

        // Epoch 0 and pre-1970 negative timestamps
        let ts_sec = TimestampSecondArray::from(vec![
            Some(0),
            Some(-1),
            Some(i64::MIN / 2_000_000_000),
            Some(i64::MAX / 2_000_000_000),
        ]);
        assert_eq!(format_sample_cell(&ts_sec, 0, 64), "1970-01-01T00:00:00");
        assert_eq!(format_sample_cell(&ts_sec, 1, 64), "1969-12-31T23:59:59");

        // Real gb-grid-ledger microsecond UTC timestamp (1_794_564_488_000_000)
        let ts_us_utc = TimestampMicrosecondArray::from(vec![
            Some(1_794_564_488_000_000),
            Some(1_794_564_488_123_400),
        ])
        .with_timezone("UTC");
        assert_eq!(
            format_sample_cell(&ts_us_utc, 0, 64),
            "2026-11-13T10:08:08Z"
        );
        assert_eq!(
            format_sample_cell(&ts_us_utc, 1, 64),
            "2026-11-13T10:08:08.1234Z"
        );

        // Millisecond + nanosecond fractional trimming, plus named TZ and naive
        let ts_ms =
            TimestampMillisecondArray::from(vec![Some(1_709_164_800_500)]).with_timezone("+00:00");
        assert_eq!(format_sample_cell(&ts_ms, 0, 64), "2024-02-29T00:00:00.5Z");

        let ts_ns = TimestampNanosecondArray::from(vec![
            Some(1_709_164_800_000_000_007),
            Some(-500_000_000),
            Some(i64::MIN),
            Some(i64::MAX),
        ])
        .with_timezone("Europe/London");
        assert_eq!(
            format_sample_cell(&ts_ns, 0, 64),
            "2024-02-29T00:00:00.000000007Z[Europe/London]"
        );
        assert_eq!(
            format_sample_cell(&ts_ns, 1, 64),
            "1969-12-31T23:59:59.5Z[Europe/London]"
        );
        // Extreme i64::MIN / i64::MAX must be infallible and formatted without panic
        let min_str = format_sample_cell(&ts_ns, 2, 64);
        let max_str = format_sample_cell(&ts_ns, 3, 64);
        assert!(min_str.ends_with("Z[Europe/London]"));
        assert!(max_str.ends_with("Z[Europe/London]"));

        // Date32 (including leap day 2024-02-29 and negative pre-1970)
        let d32 = Date32Array::from(vec![Some(0), Some(19_782), Some(-1), Some(-719_529)]);
        assert_eq!(format_sample_cell(&d32, 0, 64), "1970-01-01");
        assert_eq!(format_sample_cell(&d32, 1, 64), "2024-02-29");
        assert_eq!(format_sample_cell(&d32, 2, 64), "1969-12-31");
        assert!(format_sample_cell(&d32, 3, 64).starts_with('-'));

        // Date64 (exact midnight vs non-midnight)
        let d64 = Date64Array::from(vec![
            Some(19_782 * 86_400_000),
            Some(86_400_000 + 3_661_500),
        ]);
        assert_eq!(format_sample_cell(&d64, 0, 64), "2024-02-29");
        assert_eq!(format_sample_cell(&d64, 1, 64), "1970-01-02T01:01:01.5Z");

        // Time32 / Time64 (including out-of-range fallback)
        let t32s = Time32SecondArray::from(vec![Some(3661), Some(-1)]);
        assert_eq!(format_sample_cell(&t32s, 0, 64), "01:01:01");
        assert_eq!(format_sample_cell(&t32s, 1, 64), "-1");

        let t32ms = Time32MillisecondArray::from(vec![Some(3_661_250)]);
        assert_eq!(format_sample_cell(&t32ms, 0, 64), "01:01:01.25");

        let t64us = Time64MicrosecondArray::from(vec![Some(3_661_000_400)]);
        assert_eq!(format_sample_cell(&t64us, 0, 64), "01:01:01.0004");

        let t64ns =
            Time64NanosecondArray::from(vec![Some(3_661_000_000_009), Some(86_400_000_000_000)]);
        assert_eq!(format_sample_cell(&t64ns, 0, 64), "01:01:01.000000009");
        assert_eq!(format_sample_cell(&t64ns, 1, 64), "86400000000000");
    }
}
