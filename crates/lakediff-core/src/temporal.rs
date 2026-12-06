//! Deterministic temporal parsing for freshness contract rules (`--as-of`, `min_date`, `max_date`).
//!
//! All instants are represented as signed nanoseconds since the Unix epoch (`i128`, UTC) so that
//! comparisons against Arrow `Date32/Date64/Timestamp(*)` values are exact. Wall-clock time is
//! never consulted. Parsing is a small strict RFC 3339 implementation (no `chrono` dependency):
//! `YYYY-MM-DDTHH:MM:SS[.f{1,9}](Z|±HH:MM)` with `T`/`t`/space separators; leap seconds (`:60`) are
//! rejected rather than silently normalized.

use crate::error::{LakeDiffError, Result};

/// Nanoseconds in one day.
pub const NANOS_PER_DAY: i128 = 86_400_000_000_000;
const NANOS_PER_SEC: i128 = 1_000_000_000;

/// A deterministic evaluation instant supplied via `--as-of <RFC3339>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsOf {
    /// Normalized RFC 3339 UTC rendering (`YYYY-MM-DDTHH:MM:SS[.fffffffff]Z`).
    pub rfc3339_utc: String,
    /// Nanoseconds since the Unix epoch (UTC).
    pub epoch_ns: i128,
}

impl AsOf {
    /// Parse an RFC 3339 timestamp (any offset is normalized to UTC).
    pub fn parse(raw: &str) -> Result<Self> {
        let epoch_ns = parse_rfc3339_ns(raw.trim()).map_err(|why| {
            LakeDiffError::InvalidContract(format!(
                "invalid --as-of `{raw}`: expected RFC 3339 (e.g. 2026-12-06T00:00:00Z): {why}"
            ))
        })?;
        Ok(Self {
            rfc3339_utc: format_rfc3339_utc(epoch_ns),
            epoch_ns,
        })
    }
}

/// Parse `YYYY-MM-DD` (midnight UTC) or an RFC 3339 instant into epoch nanoseconds.
pub fn parse_date_or_instant_ns(field: &str, raw: &str) -> Result<i128> {
    let trimmed = raw.trim();
    if trimmed.len() == 10 {
        return parse_date_days(trimmed)
            .map(|days| i128::from(days) * NANOS_PER_DAY)
            .map_err(|why| {
                LakeDiffError::InvalidContract(format!(
                    "{field} `{raw}` must be `YYYY-MM-DD` or an RFC 3339 instant: {why}"
                ))
            });
    }
    parse_rfc3339_ns(trimmed).map_err(|why| {
        LakeDiffError::InvalidContract(format!(
            "{field} `{raw}` must be `YYYY-MM-DD` or an RFC 3339 instant: {why}"
        ))
    })
}

/// Days since 1970-01-01 for a proleptic Gregorian civil date (Howard Hinnant's algorithm).
#[must_use]
pub fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Inverse of [`days_from_civil`]: `(year, month, day)`.
#[must_use]
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => {
            let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
            if leap { 29 } else { 28 }
        }
    }
}

fn digits(s: &str, what: &str) -> std::result::Result<u32, String> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("{what} must be digits"));
    }
    s.parse::<u32>().map_err(|e| format!("{what}: {e}"))
}

/// Strict `YYYY-MM-DD` → days since epoch.
fn parse_date_days(s: &str) -> std::result::Result<i64, String> {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return Err("expected YYYY-MM-DD".to_owned());
    }
    let year = i64::from(digits(&s[0..4], "year")?);
    let month = digits(&s[5..7], "month")?;
    let day = digits(&s[8..10], "day")?;
    if !(1..=12).contains(&month) {
        return Err(format!("month {month} out of range"));
    }
    if day == 0 || day > days_in_month(year, month) {
        return Err(format!("day {day} out of range for {year:04}-{month:02}"));
    }
    Ok(days_from_civil(year, month, day))
}

/// Strict RFC 3339 → epoch nanoseconds (UTC).
fn parse_rfc3339_ns(s: &str) -> std::result::Result<i128, String> {
    if s.len() < 20 || !s.is_ascii() {
        return Err("expected YYYY-MM-DDTHH:MM:SS[.fraction](Z|±HH:MM)".to_owned());
    }
    let days = parse_date_days(&s[0..10])?;
    let sep = s.as_bytes()[10];
    if !matches!(sep, b'T' | b't' | b' ') {
        return Err("expected `T` between date and time".to_owned());
    }
    let rest = &s[11..];
    let rb = rest.as_bytes();
    if rb.len() < 9 || rb[2] != b':' || rb[5] != b':' {
        return Err("expected HH:MM:SS".to_owned());
    }
    let hour = digits(&rest[0..2], "hour")?;
    let minute = digits(&rest[3..5], "minute")?;
    let second = digits(&rest[6..8], "second")?;
    if hour > 23 || minute > 59 || second > 59 {
        return Err("time of day out of range (leap seconds are not accepted)".to_owned());
    }
    let mut tail = &rest[8..];
    let mut frac_ns: i128 = 0;
    if let Some(after_dot) = tail.strip_prefix('.') {
        let n = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if n == 0 || n > 9 {
            return Err("fractional seconds must have 1 to 9 digits".to_owned());
        }
        let frac = &after_dot[..n];
        frac_ns = i128::from(digits(frac, "fraction")?) * 10_i128.pow(9 - n as u32);
        tail = &after_dot[n..];
    }
    let offset_secs: i128 = match tail {
        "Z" | "z" => 0,
        _ => {
            let tb = tail.as_bytes();
            if tb.len() != 6 || !matches!(tb[0], b'+' | b'-') || tb[3] != b':' {
                return Err("expected `Z` or a ±HH:MM offset".to_owned());
            }
            let oh = digits(&tail[1..3], "offset hour")?;
            let om = digits(&tail[4..6], "offset minute")?;
            if oh > 23 || om > 59 {
                return Err("offset out of range".to_owned());
            }
            let mag = i128::from(oh * 3600 + om * 60);
            if tb[0] == b'-' { -mag } else { mag }
        }
    };
    let local_secs = i128::from(days) * 86_400
        + i128::from(hour) * 3600
        + i128::from(minute) * 60
        + i128::from(second);
    Ok((local_secs - offset_secs) * NANOS_PER_SEC + frac_ns)
}

/// Render epoch nanoseconds as RFC 3339 UTC (fraction only when non-zero, trailing zeros trimmed).
#[must_use]
pub fn format_rfc3339_utc(epoch_ns: i128) -> String {
    let secs = epoch_ns.div_euclid(NANOS_PER_SEC);
    let frac = epoch_ns.rem_euclid(NANOS_PER_SEC);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(i64::try_from(days).unwrap_or(i64::MAX));
    let (hh, mm, ss) = (sod / 3600, (sod % 3600) / 60, sod % 60);
    let mut out = format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}");
    if frac != 0 {
        let f = format!("{frac:09}");
        out.push('.');
        out.push_str(f.trim_end_matches('0'));
    }
    out.push('Z');
    out
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;

    #[test]
    fn as_of_parses_and_normalizes_to_utc() {
        let a = AsOf::parse("2026-12-06T01:00:00+01:00").unwrap();
        assert_eq!(a.rfc3339_utc, "2026-12-06T00:00:00Z");
        assert_eq!(a.epoch_ns % NANOS_PER_DAY, 0);
        assert!(AsOf::parse("2026-12-06").is_err());
        assert!(AsOf::parse("yesterday").is_err());
        let frac = AsOf::parse("1970-01-01T00:00:00.000000001Z").unwrap();
        assert_eq!(frac.epoch_ns, 1);
        assert_eq!(frac.rfc3339_utc, "1970-01-01T00:00:00.000000001Z");
        let neg = AsOf::parse("1969-12-31T23:59:59.5Z").unwrap();
        assert_eq!(neg.epoch_ns, -500_000_000);
        assert_eq!(neg.rfc3339_utc, "1969-12-31T23:59:59.5Z");
        let west = AsOf::parse("2026-12-05T19:30:00-04:30").unwrap();
        assert_eq!(west.rfc3339_utc, "2026-12-06T00:00:00Z");
    }

    #[test]
    fn rejects_malformed_and_out_of_range() {
        for bad in [
            "2026-02-29T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "2026-12-06T24:00:00Z",
            "2026-12-06T23:59:60Z",
            "2026-12-06T00:00:00",
            "2026-12-06T00:00:00.Z",
            "2026-12-06T00:00:00.1234567890Z",
            "2026-12-06T00:00:00+0100",
            "+2026-12-06T00:00:00Z",
            "2026-12-06T00:00:00Zjunk",
        ] {
            assert!(AsOf::parse(bad).is_err(), "should reject {bad}");
        }
        assert!(AsOf::parse("2024-02-29T00:00:00Z").is_ok());
        assert!(AsOf::parse("2000-02-29t12:00:00z").is_ok());
    }

    #[test]
    fn civil_round_trip_matches_known_epochs() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(2000, 3, 1), 11_017);
        assert_eq!(days_from_civil(1969, 12, 31), -1);
        assert_eq!(
            parse_rfc3339_ns("2023-11-14T22:13:20Z").unwrap(),
            1_700_000_000 * NANOS_PER_SEC
        );
        for d in (-800_000..800_000).step_by(997) {
            let (y, m, dd) = civil_from_days(d);
            assert_eq!(days_from_civil(y, m, dd), d);
        }
    }

    #[test]
    fn parses_dates_and_instants() {
        assert_eq!(
            parse_date_or_instant_ns("min_date", "1970-01-02").unwrap(),
            NANOS_PER_DAY
        );
        assert_eq!(
            parse_date_or_instant_ns("min_date", "1969-12-31").unwrap(),
            -NANOS_PER_DAY
        );
        assert_eq!(
            parse_date_or_instant_ns("max_date", "1970-01-01T00:00:01Z").unwrap(),
            1_000_000_000
        );
        assert!(parse_date_or_instant_ns("max_date", "2026/01/01").is_err());
    }
}
