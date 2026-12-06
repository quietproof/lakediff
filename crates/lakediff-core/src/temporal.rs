//! Deterministic temporal parsing for freshness contract rules (`--as-of`, `min_date`, `max_date`).
//!
//! All instants are represented as signed nanoseconds since the Unix epoch (`i128`, UTC) so that
//! comparisons against Arrow `Date32/Date64/Timestamp(*)` values are exact. Wall-clock time is
//! never consulted.

use chrono::{DateTime, NaiveDate};

use crate::error::{LakeDiffError, Result};

/// Nanoseconds in one day.
pub const NANOS_PER_DAY: i128 = 86_400_000_000_000;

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
        let trimmed = raw.trim();
        let dt = DateTime::parse_from_rfc3339(trimmed).map_err(|err| {
            LakeDiffError::InvalidContract(format!(
                "invalid --as-of `{raw}`: expected RFC 3339 (e.g. 2026-12-06T00:00:00Z): {err}"
            ))
        })?;
        let utc = dt.with_timezone(&chrono::Utc);
        let epoch_ns =
            i128::from(utc.timestamp()) * 1_000_000_000 + i128::from(utc.timestamp_subsec_nanos());
        Ok(Self {
            rfc3339_utc: utc.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true),
            epoch_ns,
        })
    }
}

/// Parse `YYYY-MM-DD` (midnight UTC) or an RFC 3339 instant into epoch nanoseconds.
pub fn parse_date_or_instant_ns(field: &str, raw: &str) -> Result<i128> {
    let trimmed = raw.trim();
    if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        let days = i128::from(
            date.signed_duration_since(NaiveDate::from_ymd_opt(1970, 1, 1).unwrap_or(date))
                .num_days(),
        );
        return Ok(days * NANOS_PER_DAY);
    }
    let dt = DateTime::parse_from_rfc3339(trimmed).map_err(|err| {
        LakeDiffError::InvalidContract(format!(
            "{field} `{raw}` must be `YYYY-MM-DD` or an RFC 3339 instant: {err}"
        ))
    })?;
    let utc = dt.with_timezone(&chrono::Utc);
    Ok(i128::from(utc.timestamp()) * 1_000_000_000 + i128::from(utc.timestamp_subsec_nanos()))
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
