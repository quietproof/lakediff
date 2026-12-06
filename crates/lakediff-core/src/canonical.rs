use arrow_buffer::{IntervalDayTime, IntervalMonthDayNano, i256};
use arrow_schema::{DataType, Field, TimeUnit};
use serde::{Deserialize, Serialize};

/// Canonical IEEE-754 quiet NaN bit pattern for `f32`.
pub const CANONICAL_F32_NAN: u32 = 0x7fc0_0000;
/// Canonical IEEE-754 quiet NaN bit pattern for `f64`.
pub const CANONICAL_F64_NAN: u64 = 0x7ff8_0000_0000_0000;

/// Classification of an Arrow timestamp's timezone semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TzKind {
    /// Timestamp has a non-empty timezone and represents a physical UTC instant.
    UtcInstant,
    /// Timestamp has no timezone (`None` or empty) and represents wall-clock local/naive time.
    LocalNaive,
}

/// Classify and normalize an Arrow timestamp timezone metadata string.
///
/// Equivalent UTC representations (`"UTC"`, `"+00:00"`, `"+0000"`, `"Z"`, `"Etc/UTC"`, `"GMT"`)
/// normalize to `(TzKind::UtcInstant, "UTC")`. Any other non-empty timezone string is classified
/// as `TzKind::UtcInstant` with its trimmed label preserved. `None` (or empty) maps to
/// `TzKind::LocalNaive`.
#[must_use]
pub fn classify_tz(tz: Option<&str>) -> Option<(TzKind, String)> {
    let Some(raw) = tz else {
        return Some((TzKind::LocalNaive, "naive".to_owned()));
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some((TzKind::LocalNaive, "naive".to_owned()));
    }
    let is_utc_alias = matches!(
        trimmed,
        "UTC" | "+00:00" | "+0000" | "+00" | "Z" | "z" | "Etc/UTC" | "GMT" | "Etc/GMT"
    ) || trimmed.eq_ignore_ascii_case("utc");
    if is_utc_alias {
        Some((TzKind::UtcInstant, "UTC".to_owned()))
    } else {
        Some((TzKind::UtcInstant, trimmed.to_owned()))
    }
}

/// Canonical logical type system for cross-engine schema alignment and hashing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogicalType {
    Null,
    Bool,
    Int,
    Float32,
    Float64,
    Decimal,
    String,
    Binary,
    Date,
    Time,
    Timestamp(TzKind),
    Duration,
    Interval,
    List(Box<LogicalType>),
    Struct(Vec<(String, LogicalType)>),
    Map(Box<LogicalType>, Box<LogicalType>),
    Variant,
    Unsupported(String),
}

/// Returns `true` if `field` carries Parquet Variant extension metadata.
#[must_use]
pub fn is_variant_field(field: &Field) -> bool {
    field
        .metadata()
        .get("ARROW:extension:name")
        .is_some_and(|v| v == "arrow.parquet.variant")
        || field
            .metadata()
            .get("lakediff.logical_type")
            .is_some_and(|v| v == "variant")
}

impl LogicalType {
    /// Map an Arrow [`Field`] (including extension metadata such as Parquet Variant) into its
    /// canonical [`LogicalType`].
    #[must_use]
    pub fn from_field(field: &Field) -> Self {
        if is_variant_field(field) {
            Self::Variant
        } else {
            Self::from_arrow(field.data_type())
        }
    }

    /// Map an Arrow [`DataType`] into its canonical [`LogicalType`].
    #[must_use]
    pub fn from_arrow(dt: &DataType) -> Self {
        match dt {
            DataType::Null => Self::Null,
            DataType::Boolean => Self::Bool,
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64 => Self::Int,
            DataType::Float16 | DataType::Float32 => Self::Float32,
            DataType::Float64 => Self::Float64,
            DataType::Decimal32(_, _)
            | DataType::Decimal64(_, _)
            | DataType::Decimal128(_, _)
            | DataType::Decimal256(_, _) => Self::Decimal,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Self::String,
            DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_) => Self::Binary,
            DataType::Date32 | DataType::Date64 => Self::Date,
            DataType::Time32(_) | DataType::Time64(_) => Self::Time,
            DataType::Timestamp(_, tz) => {
                let kind = classify_tz(tz.as_deref()).map_or(TzKind::LocalNaive, |(k, _)| k);
                Self::Timestamp(kind)
            }
            DataType::Duration(_) => Self::Duration,
            DataType::Interval(_) => Self::Interval,
            DataType::List(field)
            | DataType::LargeList(field)
            | DataType::ListView(field)
            | DataType::LargeListView(field)
            | DataType::FixedSizeList(field, _) => Self::List(Box::new(Self::from_field(field))),
            DataType::Struct(fields) => Self::Struct(
                fields
                    .iter()
                    .map(|f| (f.name().clone(), Self::from_field(f)))
                    .collect(),
            ),
            DataType::Map(entries_field, _) => {
                if let DataType::Struct(fields) = entries_field.data_type()
                    && fields.len() == 2
                {
                    Self::Map(
                        Box::new(Self::from_field(&fields[0])),
                        Box::new(Self::from_field(&fields[1])),
                    )
                } else {
                    Self::Unsupported(format!("{dt:?}"))
                }
            }
            DataType::Dictionary(_, value_type) => Self::from_arrow(value_type),
            DataType::RunEndEncoded(_, value_field) => Self::from_field(value_field),
            _ => Self::Unsupported(format!("{dt:?}")),
        }
    }
}

/// Divide an unsigned 256-bit integer (4 little-endian `u64` limbs) by a non-zero `u64`.
#[inline]
fn div_rem_u256_u64(limbs: [u64; 4], divisor: u64) -> ([u64; 4], u64) {
    let mut q = [0u64; 4];
    let mut rem: u128 = 0;
    let d = u128::from(divisor);
    for i in (0..4).rev() {
        let cur = (rem << 64) | u128::from(limbs[i]);
        q[i] = (cur / d) as u64;
        rem = cur % d;
    }
    (q, rem as u64)
}

/// Convert a signed `i128` unscaled decimal and `scale` into canonical
/// `(sign: 0|1|2, magnitude_u256_le, normalized_scale)` using native `u64`/`u128` arithmetic.
#[must_use]
pub fn canonical_decimal128_parts(unscaled: i128, scale: i8) -> (u8, [u8; 32], i16) {
    if unscaled == 0 {
        return (0, [0u8; 32], 0);
    }

    let sign = if unscaled < 0 { 2 } else { 1 };
    let mut mag = unscaled.unsigned_abs();
    let mut norm_scale = i16::from(scale);

    if mag.is_multiple_of(10) {
        if mag <= u128::from(u64::MAX) {
            let mut mag64 = mag as u64;
            while mag64.is_multiple_of(1_000_000_000) {
                mag64 /= 1_000_000_000;
                norm_scale -= 9;
            }
            while mag64.is_multiple_of(10) {
                mag64 /= 10;
                norm_scale -= 1;
            }
            mag = u128::from(mag64);
        } else {
            while mag.is_multiple_of(1_000_000_000) {
                mag /= 1_000_000_000;
                norm_scale -= 9;
            }
            while mag.is_multiple_of(10) {
                mag /= 10;
                norm_scale -= 1;
            }
        }
    }

    let mut mag_le = [0u8; 32];
    mag_le[..16].copy_from_slice(&mag.to_le_bytes());
    (sign, mag_le, norm_scale)
}

/// Alias for [`canonical_decimal128_parts`].
#[must_use]
#[inline]
pub fn canonical_decimal_parts_i128(unscaled: i128, scale: i8) -> (u8, [u8; 32], i16) {
    canonical_decimal128_parts(unscaled, scale)
}

/// Convert a signed `i256` unscaled decimal and `scale` into canonical
/// `(sign: 0|1|2, magnitude_u256_le, normalized_scale)`.
///
/// - `0` (regardless of `scale`) normalizes to `(0, [0; 32], 0)`.
/// - Positive values have `sign = 1`; negative values have `sign = 2`.
/// - Trailing base-10 zeros are stripped from the magnitude while decrementing `scale`.
/// - Handles `i256::MIN` and negative `scale` without overflow.
#[must_use]
pub fn canonical_decimal_parts(unscaled: i256, scale: i8) -> (u8, [u8; 32], i16) {
    if let Some(v) = unscaled.to_i128() {
        return canonical_decimal128_parts(v, scale);
    }
    canonical_decimal_parts_256(unscaled, scale)
}

fn canonical_decimal_parts_256(unscaled: i256, scale: i8) -> (u8, [u8; 32], i16) {
    if unscaled == i256::ZERO {
        return (0, [0u8; 32], 0);
    }

    let (_, high_i128) = unscaled.to_parts();
    let sign = if high_i128 < 0 { 2 } else { 1 };

    // `wrapping_abs()` on `i256::MIN` yields the exact 256-bit unsigned magnitude `2^255`.
    let abs_bytes = unscaled.wrapping_abs().to_le_bytes();
    let mut limbs = [0u64; 4];
    for (i, limb) in limbs.iter_mut().enumerate() {
        let start = i * 8;
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&abs_bytes[start..start + 8]);
        *limb = u64::from_le_bytes(buf);
    }

    let mut norm_scale = i16::from(scale);

    // Strip 9 trailing zeros at a time when divisible by 10^9.
    const TEN_POW_9: u64 = 1_000_000_000;
    loop {
        let (q, rem) = div_rem_u256_u64(limbs, TEN_POW_9);
        if rem != 0 {
            break;
        }
        limbs = q;
        norm_scale -= 9;
    }

    // Strip remaining single trailing base-10 zeros.
    loop {
        let (q, rem) = div_rem_u256_u64(limbs, 10);
        if rem != 0 {
            break;
        }
        limbs = q;
        norm_scale -= 1;
    }

    let mut mag_le = [0u8; 32];
    for (i, &limb) in limbs.iter().enumerate() {
        mag_le[i * 8..(i + 1) * 8].copy_from_slice(&limb.to_le_bytes());
    }

    (sign, mag_le, norm_scale)
}

/// Convert an Arrow timestamp value and [`TimeUnit`] to canonical nanoseconds in `i128`,
/// avoiding `i64` overflow across the full `0001-01-01`..`9999-12-31` range.
#[must_use]
#[inline]
pub fn canonical_timestamp_ns(value: i64, unit: TimeUnit) -> i128 {
    let v = i128::from(value);
    match unit {
        TimeUnit::Second => v * 1_000_000_000,
        TimeUnit::Millisecond => v * 1_000_000,
        TimeUnit::Microsecond => v * 1_000,
        TimeUnit::Nanosecond => v,
    }
}

/// Convert an Arrow `Date32` (days) or `Date64` (ms) value to canonical milliseconds since Unix epoch.
#[must_use]
#[inline]
pub const fn canonical_date_ms(value: i64, is_date64: bool) -> i128 {
    if is_date64 {
        value as i128
    } else {
        (value as i128) * 86_400_000
    }
}

/// Convert an Arrow `Time32` or `Time64` value and [`TimeUnit`] to canonical nanoseconds.
#[must_use]
#[inline]
pub const fn canonical_time_ns(value: i64, unit: TimeUnit) -> i128 {
    let v = value as i128;
    match unit {
        TimeUnit::Second => v * 1_000_000_000,
        TimeUnit::Millisecond => v * 1_000_000,
        TimeUnit::Microsecond => v * 1_000,
        TimeUnit::Nanosecond => v,
    }
}

/// Convert an Arrow `Duration` value and [`TimeUnit`] to canonical nanoseconds.
#[must_use]
#[inline]
pub const fn canonical_duration_ns(value: i64, unit: TimeUnit) -> i128 {
    canonical_time_ns(value, unit)
}

/// Physical Arrow interval value variants for canonical normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntervalValue {
    YearMonth(i32),
    DayTime(IntervalDayTime),
    MonthDayNano(IntervalMonthDayNano),
}

/// Convert an Arrow interval value into canonical `(months, days, nanoseconds)`.
#[must_use]
#[inline]
pub const fn canonical_interval_parts(val: IntervalValue) -> (i32, i32, i128) {
    match val {
        IntervalValue::YearMonth(months) => (months, 0, 0),
        IntervalValue::DayTime(dt) => (0, dt.days, (dt.milliseconds as i128) * 1_000_000),
        IntervalValue::MonthDayNano(mdn) => (mdn.months, mdn.days, mdn.nanoseconds as i128),
    }
}

/// Convert an Arrow `Date32` (days) or `Date64` (ms) value to canonical days since Unix epoch.
#[must_use]
#[inline]
pub fn canonical_date_days(value: i64, is_date64: bool) -> i64 {
    if is_date64 {
        value.div_euclid(86_400_000)
    } else {
        value
    }
}

/// Canonicalize an `f32` bit pattern (`-0.0 == +0.0`, all `NaN`s unified to [`CANONICAL_F32_NAN`]),
/// returning `(canonical_bits, was_canonicalized)` where `was_canonicalized` is `true` for `-0.0`
/// and any `NaN`, and `false` for `+0.0` and all normal finite values.
#[must_use]
#[inline]
pub fn canonical_f32_bits_counted(v: f32) -> (u32, bool) {
    if v.is_nan() {
        (CANONICAL_F32_NAN, true)
    } else if v == 0.0 {
        (0, v.to_bits() != 0)
    } else {
        (v.to_bits(), false)
    }
}

/// Canonicalize an `f32` bit pattern (`-0.0 == +0.0`, all `NaN`s unified to [`CANONICAL_F32_NAN`]).
#[must_use]
#[inline]
pub fn canonical_f32_bits(v: f32) -> u32 {
    canonical_f32_bits_counted(v).0
}

/// Canonicalize an `f64` bit pattern (`-0.0 == +0.0`, all `NaN`s unified to [`CANONICAL_F64_NAN`]),
/// returning `(canonical_bits, was_canonicalized)` where `was_canonicalized` is `true` for `-0.0`
/// and any `NaN`, and `false` for `+0.0` and all normal finite values.
#[must_use]
#[inline]
pub fn canonical_f64_bits_counted(v: f64) -> (u64, bool) {
    if v.is_nan() {
        (CANONICAL_F64_NAN, true)
    } else if v == 0.0 {
        (0, v.to_bits() != 0)
    } else {
        (v.to_bits(), false)
    }
}

/// Canonicalize an `f64` bit pattern (`-0.0 == +0.0`, all `NaN`s unified to [`CANONICAL_F64_NAN`]).
#[must_use]
#[inline]
pub fn canonical_f64_bits(v: f64) -> u64 {
    canonical_f64_bits_counted(v).0
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;
    use arrow_schema::Field;
    use proptest::prelude::*;
    use std::sync::Arc;

    #[test]
    fn tz_classification_normalizes_utc_aliases() {
        for alias in ["UTC", "+00:00", "+0000", "Z", "Etc/UTC", "GMT"] {
            assert_eq!(
                classify_tz(Some(alias)),
                Some((TzKind::UtcInstant, "UTC".to_owned()))
            );
        }
        assert_eq!(
            classify_tz(Some("America/New_York")),
            Some((TzKind::UtcInstant, "America/New_York".to_owned()))
        );
        assert_eq!(
            classify_tz(None),
            Some((TzKind::LocalNaive, "naive".to_owned()))
        );
    }

    #[test]
    fn decimal_parts_normalize_trailing_zeros_and_min() {
        assert_eq!(
            canonical_decimal_parts(i256::from_i128(1230), 2),
            canonical_decimal_parts(i256::from_i128(123), 1)
        );
        assert_eq!(canonical_decimal_parts(i256::ZERO, 5), (0, [0u8; 32], 0));
        assert_eq!(
            canonical_decimal_parts(i256::from_i128(-1200), -2),
            canonical_decimal_parts(i256::from_i128(-12), -4)
        );

        let (sign, mag, scale) = canonical_decimal_parts(i256::MIN, 0);
        assert_eq!(sign, 2);
        assert_eq!(scale, 0);
        assert_eq!(mag[31], 0x80);
    }

    #[test]
    fn logical_type_unwraps_dict_and_ree() {
        let dict = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8View));
        assert_eq!(LogicalType::from_arrow(&dict), LogicalType::String);

        let ree = DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int32, false)),
            Arc::new(Field::new("values", DataType::Float16, true)),
        );
        assert_eq!(LogicalType::from_arrow(&ree), LogicalType::Float32);
    }

    #[test]
    fn float_and_timestamp_canonicalization() {
        assert_eq!(canonical_f32_bits(-0.0), canonical_f32_bits(0.0));
        assert_eq!(canonical_f64_bits(-0.0), canonical_f64_bits(0.0));
        assert_eq!(
            canonical_f64_bits(f64::NAN),
            canonical_f64_bits(f64::from_bits(0x7ff8_0000_0000_0042))
        );
        assert_eq!(canonical_f32_bits_counted(-0.0), (0, true));
        assert_eq!(canonical_f32_bits_counted(0.0), (0, false));
        assert_eq!(
            canonical_f32_bits_counted(f32::NAN),
            (CANONICAL_F32_NAN, true)
        );
        assert_eq!(
            canonical_f32_bits_counted(f32::from_bits(0x7fc0_1234)),
            (CANONICAL_F32_NAN, true)
        );
        assert_eq!(canonical_f32_bits_counted(1.5), (1.5_f32.to_bits(), false));

        assert_eq!(canonical_f64_bits_counted(-0.0), (0, true));
        assert_eq!(canonical_f64_bits_counted(0.0), (0, false));
        assert_eq!(
            canonical_f64_bits_counted(f64::NAN),
            (CANONICAL_F64_NAN, true)
        );
        assert_eq!(
            canonical_f64_bits_counted(f64::from_bits(0x7ff8_0000_0000_0042)),
            (CANONICAL_F64_NAN, true)
        );
        assert_eq!(
            canonical_f64_bits_counted(-42.5),
            ((-42.5_f64).to_bits(), false)
        );

        // 0001-01-01 and 9999-12-31 in seconds without i64 overflow.
        let min_sec = -62_135_596_800_i64;
        let max_sec = 253_402_214_400_i64;
        assert_eq!(
            canonical_timestamp_ns(min_sec, TimeUnit::Second),
            i128::from(min_sec) * 1_000_000_000
        );
        assert_eq!(
            canonical_timestamp_ns(max_sec, TimeUnit::Second),
            i128::from(max_sec) * 1_000_000_000
        );
        assert_eq!(canonical_date_days(86_400_000 * 5, true), 5);
        assert_eq!(canonical_date_days(-86_400_000, true), -1);
        assert_eq!(canonical_date_ms(5, false), 86_400_000 * 5);
        assert_eq!(
            canonical_date_ms(86_400_000 * 5 + 1234, true),
            86_400_000 * 5 + 1234
        );
        assert_ne!(
            canonical_date_ms(86_400_000 * 5 + 1234, true),
            canonical_date_ms(5, false)
        );
        assert_eq!(canonical_time_ns(3, TimeUnit::Second), 3_000_000_000);
        assert_eq!(canonical_duration_ns(3, TimeUnit::Millisecond), 3_000_000);
        assert_eq!(
            canonical_interval_parts(IntervalValue::YearMonth(14)),
            (14, 0, 0)
        );
        assert_eq!(
            canonical_interval_parts(IntervalValue::DayTime(IntervalDayTime::new(2, 500))),
            (0, 2, 500_000_000)
        );
        assert_eq!(
            canonical_interval_parts(IntervalValue::MonthDayNano(IntervalMonthDayNano::new(
                1, 2, 300
            ))),
            (1, 2, 300)
        );

        let mut meta = std::collections::HashMap::new();
        meta.insert(
            "ARROW:extension:name".to_owned(),
            "arrow.parquet.variant".to_owned(),
        );
        let vf = arrow_schema::Field::new("v", DataType::Binary, true).with_metadata(meta);
        assert_eq!(LogicalType::from_field(&vf), LogicalType::Variant);
    }

    proptest! {
        #[test]
        fn prop_decimal_i128_fast_path_matches_256(v in any::<i128>(), s in any::<i8>()) {
            let fast = canonical_decimal128_parts(v, s);
            let via_256 = canonical_decimal_parts(i256::from_i128(v), s);
            let slow_256 = canonical_decimal_parts_256(i256::from_i128(v), s);
            prop_assert_eq!(fast, via_256);
            prop_assert_eq!(fast, slow_256);
        }
    }
}
