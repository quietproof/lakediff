use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use regex::Regex;
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::{LakeDiffError, Result};
use crate::temporal::parse_date_or_instant_ns;

/// Exact or floating-point numeric bound for contract constraints.
#[derive(Debug, Clone, Copy)]
pub enum NumericBound {
    Int(i128),
    Decimal { unscaled: i128, scale: i8 },
    Float(f64),
}

impl From<f64> for NumericBound {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<i64> for NumericBound {
    fn from(value: i64) -> Self {
        Self::Int(i128::from(value))
    }
}

impl From<i128> for NumericBound {
    fn from(value: i128) -> Self {
        Self::Int(value)
    }
}

impl PartialEq for NumericBound {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp_bound(other) == Some(Ordering::Equal)
    }
}

impl fmt::Display for NumericBound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::Decimal { unscaled, scale } => write!(f, "{}", format_decimal(unscaled, scale)),
        }
    }
}

fn format_decimal(unscaled: i128, scale: i8) -> String {
    if scale == 0 || unscaled == 0 {
        return unscaled.to_string();
    }
    if scale < 0 {
        let zeros = "0".repeat(scale.unsigned_abs() as usize);
        return format!("{unscaled}{zeros}");
    }
    let s = scale as usize;
    let sign = if unscaled < 0 { "-" } else { "" };
    let abs = unscaled.unsigned_abs().to_string();
    if abs.len() <= s {
        let zeros = "0".repeat(s - abs.len());
        format!("{sign}0.{zeros}{abs}")
    } else {
        let split = abs.len() - s;
        format!("{sign}{}.{}", &abs[..split], &abs[split..])
    }
}

fn parse_decimal_bound_str(raw: &str) -> std::result::Result<NumericBound, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty numeric bound string".to_owned());
    }
    let (neg, rest) = if let Some(stripped) = s.strip_prefix('-') {
        (true, stripped)
    } else if let Some(stripped) = s.strip_prefix('+') {
        (false, stripped)
    } else {
        (false, s)
    };
    if rest.is_empty() {
        return Err(format!("invalid numeric bound `{raw}`"));
    }

    if let Some((int_part, frac_part)) = rest.split_once('.') {
        if (int_part.is_empty() && frac_part.is_empty())
            || !int_part.chars().all(|c| c.is_ascii_digit())
            || !frac_part.chars().all(|c| c.is_ascii_digit())
        {
            return Err(format!("invalid numeric bound `{raw}`"));
        }
        let scale = i8::try_from(frac_part.len())
            .map_err(|_| format!("decimal scale too large in `{raw}`"))?;
        let mut combined = String::with_capacity(rest.len() + 1);
        if neg {
            combined.push('-');
        }
        combined.push_str(int_part);
        combined.push_str(frac_part);
        let unscaled = combined
            .parse::<i128>()
            .map_err(|err| format!("invalid decimal bound `{raw}`: {err}"))?;
        if scale == 0 {
            Ok(NumericBound::Int(unscaled))
        } else {
            Ok(NumericBound::Decimal { unscaled, scale })
        }
    } else {
        if !rest.chars().all(|c| c.is_ascii_digit()) {
            return Err(format!("invalid numeric bound `{raw}`"));
        }
        let mut combined = String::with_capacity(rest.len() + 1);
        if neg {
            combined.push('-');
        }
        combined.push_str(rest);
        let val = combined
            .parse::<i128>()
            .map_err(|err| format!("invalid integer bound `{raw}`: {err}"))?;
        Ok(NumericBound::Int(val))
    }
}

fn strip_signed_digits(s: &str) -> (bool, &str) {
    let (neg, rest) = if let Some(stripped) = s.strip_prefix('-') {
        (true, stripped)
    } else if let Some(stripped) = s.strip_prefix('+') {
        (false, stripped)
    } else {
        (false, s)
    };
    let trimmed = rest.trim_start_matches('0');
    (neg, trimmed)
}

/// Compares two signed arbitrary-precision decimal strings (`a` vs `b`).
fn cmp_decimal_strs(a_unscaled: &str, a_scale: i32, b_unscaled: &str, b_scale: i32) -> Ordering {
    let (a_neg, a_digits) = strip_signed_digits(a_unscaled);
    let (b_neg, b_digits) = strip_signed_digits(b_unscaled);

    match (a_digits.is_empty(), b_digits.is_empty()) {
        (true, true) => return Ordering::Equal,
        (true, false) => {
            return if b_neg {
                Ordering::Greater
            } else {
                Ordering::Less
            };
        }
        (false, true) => {
            return if a_neg {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        (false, false) => {}
    }

    if a_neg != b_neg {
        return if a_neg {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }

    let a_exp = (a_digits.len() as i32) - 1 - a_scale;
    let b_exp = (b_digits.len() as i32) - 1 - b_scale;
    let mag_cmp = if a_exp != b_exp {
        a_exp.cmp(&b_exp)
    } else {
        let len = a_digits.len().max(b_digits.len());
        let a_bytes = a_digits.as_bytes();
        let b_bytes = b_digits.as_bytes();
        let mut ord = Ordering::Equal;
        for i in 0..len {
            let ca = a_bytes.get(i).copied().unwrap_or(b'0');
            let cb = b_bytes.get(i).copied().unwrap_or(b'0');
            if ca != cb {
                ord = ca.cmp(&cb);
                break;
            }
        }
        ord
    };

    if a_neg { mag_cmp.reverse() } else { mag_cmp }
}

fn f64_to_decimal_parts(value: f64) -> (String, i32) {
    let s = value.to_string();
    let (neg, unsigned) = if let Some(stripped) = s.strip_prefix('-') {
        (true, stripped)
    } else {
        (false, s.as_str())
    };
    let (mantissa, exp) = match unsigned.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().unwrap_or(0)),
        None => (unsigned, 0),
    };
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let scale = (frac_part.len() as i32) - exp;
    let mut digits = String::with_capacity(mantissa.len() + 1);
    if neg {
        digits.push('-');
    }
    digits.push_str(int_part);
    digits.push_str(frac_part);
    (digits, scale)
}

impl NumericBound {
    pub fn is_finite(&self) -> bool {
        match self {
            Self::Int(_) | Self::Decimal { .. } => true,
            Self::Float(v) => v.is_finite(),
        }
    }

    pub fn partial_cmp_bound(&self, other: &Self) -> Option<Ordering> {
        match (*self, *other) {
            (Self::Int(a), Self::Int(b)) => Some(a.cmp(&b)),
            (Self::Int(a), Self::Decimal { unscaled, scale }) => Some(cmp_decimal_strs(
                &a.to_string(),
                0,
                &unscaled.to_string(),
                i32::from(scale),
            )),
            (Self::Decimal { unscaled, scale }, Self::Int(b)) => Some(cmp_decimal_strs(
                &unscaled.to_string(),
                i32::from(scale),
                &b.to_string(),
                0,
            )),
            (
                Self::Decimal {
                    unscaled: a_u,
                    scale: a_s,
                },
                Self::Decimal {
                    unscaled: b_u,
                    scale: b_s,
                },
            ) => Some(cmp_decimal_strs(
                &a_u.to_string(),
                i32::from(a_s),
                &b_u.to_string(),
                i32::from(b_s),
            )),
            (Self::Float(a), Self::Float(b)) => a.partial_cmp(&b),
            (bound, Self::Float(f)) => bound.cmp_f64(f).map(Ordering::reverse),
            (Self::Float(f), bound) => bound.cmp_f64(f),
        }
    }

    /// Compares `value` against `self` (`value.cmp(self)`).
    pub fn cmp_i128(&self, value: i128) -> Option<Ordering> {
        match *self {
            Self::Int(b) => Some(value.cmp(&b)),
            Self::Decimal { unscaled, scale } => Some(cmp_decimal_strs(
                &value.to_string(),
                0,
                &unscaled.to_string(),
                i32::from(scale),
            )),
            Self::Float(f) => Self::Int(value).partial_cmp_bound(&Self::Float(f)),
        }
    }

    /// Compares `Decimal128(unscaled, scale)` against `self` (`value.cmp(self)`).
    pub fn cmp_decimal128(&self, unscaled: i128, scale: i8) -> Option<Ordering> {
        if unscaled == 0 {
            return match *self {
                Self::Int(b) => Some(0_i128.cmp(&b)),
                Self::Decimal {
                    unscaled: b_u,
                    scale: _,
                } => Some(0_i128.cmp(&b_u)),
                Self::Float(f) => {
                    if f.is_nan() {
                        None
                    } else {
                        0.0_f64.partial_cmp(&f)
                    }
                }
            };
        }
        match *self {
            Self::Int(b) => Some(cmp_decimal_strs(
                &unscaled.to_string(),
                i32::from(scale),
                &b.to_string(),
                0,
            )),
            Self::Decimal {
                unscaled: b_u,
                scale: b_s,
            } => Some(cmp_decimal_strs(
                &unscaled.to_string(),
                i32::from(scale),
                &b_u.to_string(),
                i32::from(b_s),
            )),
            Self::Float(f) => Self::Decimal { unscaled, scale }.partial_cmp_bound(&Self::Float(f)),
        }
    }

    /// Compares `Decimal256(unscaled_str, scale)` against `self` (`value.cmp(self)`).
    pub fn cmp_decimal256(&self, unscaled_str: &str, scale: i8) -> Option<Ordering> {
        match *self {
            Self::Int(b) => Some(cmp_decimal_strs(
                unscaled_str,
                i32::from(scale),
                &b.to_string(),
                0,
            )),
            Self::Decimal {
                unscaled: b_u,
                scale: b_s,
            } => Some(cmp_decimal_strs(
                unscaled_str,
                i32::from(scale),
                &b_u.to_string(),
                i32::from(b_s),
            )),
            Self::Float(f) => {
                if f.is_nan() {
                    return None;
                }
                if f == f64::INFINITY {
                    return Some(Ordering::Less);
                }
                if f == f64::NEG_INFINITY {
                    return Some(Ordering::Greater);
                }
                let (f_digits, f_scale) = f64_to_decimal_parts(f);
                Some(cmp_decimal_strs(
                    unscaled_str,
                    i32::from(scale),
                    &f_digits,
                    f_scale,
                ))
            }
        }
    }

    /// Compares `value: f64` against `self` (`value.cmp(self)`). Returns `None` for `NaN`.
    pub fn cmp_f64(&self, value: f64) -> Option<Ordering> {
        if value.is_nan() {
            return None;
        }
        match *self {
            Self::Float(f) => value.partial_cmp(&f),
            Self::Int(b) => {
                if value == f64::INFINITY
                    || value >= 170_141_183_460_469_231_731_687_303_715_884_105_728.0
                {
                    return Some(Ordering::Greater);
                }
                if value == f64::NEG_INFINITY
                    || value < -170_141_183_460_469_231_731_687_303_715_884_105_728.0
                {
                    return Some(Ordering::Less);
                }
                if value == 0.0 {
                    return Some(0_i128.cmp(&b));
                }
                let trunc_i = value.trunc() as i128;
                match trunc_i.cmp(&b) {
                    Ordering::Equal => {
                        let frac = value.fract();
                        if frac > 0.0 {
                            Some(Ordering::Greater)
                        } else if frac < 0.0 {
                            Some(Ordering::Less)
                        } else {
                            Some(Ordering::Equal)
                        }
                    }
                    ord => Some(ord),
                }
            }
            Self::Decimal { unscaled, scale } => {
                if value == f64::INFINITY {
                    return Some(Ordering::Greater);
                }
                if value == f64::NEG_INFINITY {
                    return Some(Ordering::Less);
                }
                if value == 0.0 {
                    return Some(0_i128.cmp(&unscaled));
                }
                if unscaled == 0 {
                    return value.partial_cmp(&0.0);
                }
                let (v_digits, v_scale) = f64_to_decimal_parts(value);
                Some(cmp_decimal_strs(
                    &v_digits,
                    v_scale,
                    &unscaled.to_string(),
                    i32::from(scale),
                ))
            }
        }
    }
}

impl Serialize for NumericBound {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match *self {
            Self::Int(v) => {
                if let Ok(i) = i64::try_from(v) {
                    serializer.serialize_i64(i)
                } else if let Ok(u) = u64::try_from(v) {
                    serializer.serialize_u64(u)
                } else {
                    serializer.serialize_str(&v.to_string())
                }
            }
            Self::Decimal { unscaled, scale } => {
                serializer.serialize_str(&format_decimal(unscaled, scale))
            }
            Self::Float(v) => serializer.serialize_f64(v),
        }
    }
}

impl<'de> Deserialize<'de> for NumericBound {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct NumericBoundVisitor;

        impl<'de> Visitor<'de> for NumericBoundVisitor {
            type Value = NumericBound;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an integer, float, or numeric decimal string")
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
                Ok(NumericBound::Int(i128::from(v)))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
                Ok(NumericBound::Int(i128::from(v)))
            }

            fn visit_i128<E: de::Error>(self, v: i128) -> std::result::Result<Self::Value, E> {
                Ok(NumericBound::Int(v))
            }

            fn visit_u128<E: de::Error>(self, v: u128) -> std::result::Result<Self::Value, E> {
                i128::try_from(v)
                    .map(NumericBound::Int)
                    .map_err(|_| E::custom(format!("integer bound `{v}` exceeds i128::MAX")))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Self::Value, E> {
                Ok(NumericBound::Float(v))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                parse_decimal_bound_str(v).map_err(E::custom)
            }
        }

        deserializer.deserialize_any(NumericBoundVisitor)
    }
}

/// Top-level data contract loaded from TOML.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    #[serde(default)]
    pub table: TableContract,
    #[serde(default)]
    pub columns: BTreeMap<String, ColumnContract>,
    /// Row-conditional column predicates (`[[conditional_rules]]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditional_rules: Vec<ConditionalRule>,
    /// Exact cross-column comparisons (`[[column_comparisons]]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub column_comparisons: Vec<ColumnComparison>,
}

/// Table-level contract constraints.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TableContract {
    pub row_count_min: Option<u64>,
    pub row_count_max: Option<u64>,
    pub max_row_count_drop_pct: Option<f64>,
    pub max_null_rate: Option<f64>,
    pub schema_mode: Option<String>,
    #[serde(default)]
    pub composite_unique: Vec<Vec<String>>,
    /// Declared primary key. Without `max_duplicate_key_pct` it is enforced as strictly unique.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub primary_key: Vec<String>,
    /// Ratchet ceiling in `[0.0, 100.0]` on `duplicate_pk_rows / total_rows * 100` (excess rows,
    /// same definition as `DiffReport.right_duplicate_pk_count`). Applies to `primary_key`, or to
    /// every `composite_unique` group when `primary_key` is unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_duplicate_key_pct: Option<f64>,
    /// Maximum distinct colliding key tuples reported (default 10, `0` disables samples).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duplicate_key_sample_limit: Option<usize>,
    /// Required lexicographic non-decreasing row order (across files and row groups).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sorted_by: Vec<String>,
    /// Null placement for `sorted_by` (default `last`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nulls_order: Option<NullsOrder>,
}

/// Default number of distinct colliding key tuples reported by duplicate-key rules.
pub const DEFAULT_DUPLICATE_KEY_SAMPLE_LIMIT: usize = 10;

/// Hard cap on `duplicate_key_sample_limit` / `--duplicate-sample-limit`: sample state is held in
/// RAM, so it must stay bounded independently of the dataset.
pub const MAX_DUPLICATE_KEY_SAMPLE_LIMIT: usize = 1_000;

/// Null placement for `[table].sorted_by`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum NullsOrder {
    First,
    #[default]
    Last,
}

/// A single string or a list of strings (`forbid_regex = "x"` or `forbid_regex = ["x", "y"]`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum StringOrList {
    One(String),
    Many(Vec<String>),
}

impl StringOrList {
    /// All patterns in declaration order.
    #[must_use]
    pub fn to_vec(&self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s.clone()],
            Self::Many(v) => v.clone(),
        }
    }
}

/// TOML scalar literal used by `when_eq` / `when_in`, compared against the cell's canonical
/// display string (strings verbatim; integers/decimals/booleans via their exact rendering).
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ScalarLiteral {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

impl ScalarLiteral {
    /// Canonical comparison string for this literal.
    #[must_use]
    pub fn canonical_string(&self) -> String {
        match self {
            Self::Bool(b) => b.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => f.to_string(),
            Self::Str(s) => s.clone(),
        }
    }
}

/// `[[conditional_rules]]`: when `when_column` satisfies the condition, `target_column` must
/// satisfy every configured predicate.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ConditionalRule {
    pub name: String,
    pub when_column: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when_eq: Option<ScalarLiteral>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when_in: Option<Vec<ScalarLiteral>>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub when_not_null: bool,
    pub target_column: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub must_be_null: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub not_null: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub forbid_blank: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forbid_regex: Option<StringOrList>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_values: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<NumericBound>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<NumericBound>,
}

/// Comparison operator for `[[column_comparisons]]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CompareOp {
    Lt,
    Lte,
    Eq,
    Neq,
    Gte,
    Gt,
}

impl CompareOp {
    /// Operator symbol for messages.
    #[must_use]
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Lt => "<",
            Self::Lte => "<=",
            Self::Eq => "==",
            Self::Neq => "!=",
            Self::Gte => ">=",
            Self::Gt => ">",
        }
    }

    /// Whether `ord` (`left.cmp(right)`) satisfies the operator.
    #[must_use]
    pub fn holds(self, ord: Ordering) -> bool {
        match self {
            Self::Lt => ord == Ordering::Less,
            Self::Lte => ord != Ordering::Greater,
            Self::Eq => ord == Ordering::Equal,
            Self::Neq => ord != Ordering::Equal,
            Self::Gte => ord != Ordering::Less,
            Self::Gt => ord == Ordering::Greater,
        }
    }
}

/// `[[column_comparisons]]`: exact row-wise `left <op> right`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnComparison {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub left: String,
    pub op: CompareOp,
    pub right: String,
    /// When `true` (default) rows where either side is null pass; when `false` they fail.
    #[serde(default = "default_true")]
    pub allow_either_null: bool,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(v: &bool) -> bool {
    !*v
}

fn default_true() -> bool {
    true
}

/// Column-level contract constraints and drift thresholds.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ColumnContract {
    #[serde(default)]
    pub not_null: bool,
    #[serde(default)]
    pub forbid_blank: bool,
    #[serde(default)]
    pub unique: bool,
    pub max_null_rate: Option<f64>,
    pub null_requires_non_null: Option<String>,
    pub min: Option<NumericBound>,
    pub max: Option<NumericBound>,
    pub exclusive_min: Option<NumericBound>,
    pub exclusive_max: Option<NumericBound>,
    pub allowed_values: Option<Vec<String>>,
    pub forbid_values: Option<Vec<String>>,
    pub regex: Option<String>,
    pub max_psi: Option<f64>,
    pub max_w1_sigma: Option<f64>,
    pub max_ndv_change_pct: Option<f64>,
    /// Negative regex airlock: fail if any non-null string value matches any pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forbid_regex: Option<StringOrList>,
    /// Never emit matching/offending cell text for this column's rules (counts + locations only).
    #[serde(default, skip_serializing_if = "is_false")]
    pub redact_samples: bool,
    /// Freshness: `MAX(col) >= as_of - max_age_days` (requires `--as-of`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_age_days: Option<f64>,
    /// No value may be later than `--as-of` (requires `--as-of`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub forbid_future: bool,
    /// Inclusive lower bound (`YYYY-MM-DD` = midnight UTC, or RFC 3339 instant).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_date: Option<String>,
    /// Inclusive upper bound (`YYYY-MM-DD` = midnight UTC, or RFC 3339 instant).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_date: Option<String>,
}

impl ColumnContract {
    /// Compiles the column's optional regex pattern.
    pub fn compiled_regex(&self) -> Result<Option<Regex>> {
        match &self.regex {
            Some(pattern) => Regex::new(pattern).map(Some).map_err(|err| {
                LakeDiffError::InvalidContract(format!("invalid regex `{pattern}`: {err}"))
            }),
            None => Ok(None),
        }
    }
}

impl Contract {
    /// Parses and validates a contract from a TOML string.
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let contract: Self = toml::from_str(input).map_err(|err| {
            LakeDiffError::InvalidContract(format!("failed to parse TOML contract: {err}"))
        })?;
        contract.validate()?;
        Ok(contract)
    }

    /// Reads, parses, and validates a contract (`.toml` or ODCS `.yaml`/`.yml`) from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_file_with_object(path, None).map(|(c, _)| c)
    }

    /// Reads, parses, and validates a contract from disk, selecting `object` for multi-object ODCS YAML.
    pub fn from_file_with_object(
        path: &Path,
        object: Option<&str>,
    ) -> Result<(Self, Vec<crate::odcs::OdcsDiagnostic>)> {
        let content = std::fs::read_to_string(path)?;
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("yaml" | "yml") => crate::odcs::parse_odcs_yaml_str(&content, object),
            _ => Self::from_toml_str(&content).map(|c| (c, Vec::new())),
        }
    }

    /// Validates all table-level and column-level constraints.
    pub fn validate(&self) -> Result<()> {
        if let (Some(min), Some(max)) = (self.table.row_count_min, self.table.row_count_max)
            && min > max
        {
            return Err(LakeDiffError::InvalidContract(format!(
                "table.row_count_min ({min}) must be <= table.row_count_max ({max})"
            )));
        }

        if let Some(drop_pct) = self.table.max_row_count_drop_pct {
            validate_non_negative_finite("table.max_row_count_drop_pct", drop_pct)?;
        }

        if let Some(null_rate) = self.table.max_null_rate
            && (!null_rate.is_finite() || !(0.0..=1.0).contains(&null_rate))
        {
            return Err(LakeDiffError::InvalidContract(format!(
                "table.max_null_rate ({null_rate}) must be in [0.0, 1.0]"
            )));
        }

        if let Some(mode) = &self.table.schema_mode {
            match mode.as_str() {
                "evolve" | "intersect" | "strict" => {}
                other => {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "table.schema_mode `{other}` must be one of `evolve`, `intersect`, or `strict`"
                    )));
                }
            }
        }

        for (idx, group) in self.table.composite_unique.iter().enumerate() {
            if group.is_empty() || group.iter().any(|col| col.trim().is_empty()) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "table.composite_unique[{idx}] must contain at least one non-empty column name"
                )));
            }
        }

        for (col_name, col) in &self.columns {
            if let Some(null_rate) = col.max_null_rate
                && (!null_rate.is_finite() || !(0.0..=1.0).contains(&null_rate))
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.max_null_rate ({null_rate}) must be in [0.0, 1.0]"
                )));
            }
            if let Some(ref companion) = col.null_requires_non_null {
                if companion.trim().is_empty() {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "columns.{col_name}.null_requires_non_null must not be empty"
                    )));
                }
                if companion == col_name {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "columns.{col_name}.null_requires_non_null cannot reference itself (`{col_name}`)"
                    )));
                }
            }
            if let Some(min) = col.min
                && !min.is_finite()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.min must be finite"
                )));
            }
            if let Some(max) = col.max
                && !max.is_finite()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.max must be finite"
                )));
            }
            if let Some(ex_min) = col.exclusive_min
                && !ex_min.is_finite()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.exclusive_min must be finite"
                )));
            }
            if let Some(ex_max) = col.exclusive_max
                && !ex_max.is_finite()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.exclusive_max must be finite"
                )));
            }
            if col.min.is_some() && col.exclusive_min.is_some() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name} cannot specify both `min` and `exclusive_min`"
                )));
            }
            if col.max.is_some() && col.exclusive_max.is_some() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name} cannot specify both `max` and `exclusive_max`"
                )));
            }
            if let (Some(min), Some(max)) = (col.min, col.max)
                && matches!(min.partial_cmp_bound(&max), Some(Ordering::Greater))
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.min ({min}) must be <= max ({max})"
                )));
            }
            if let (Some(min), Some(ex_max)) = (col.min, col.exclusive_max)
                && matches!(
                    min.partial_cmp_bound(&ex_max),
                    Some(Ordering::Greater | Ordering::Equal)
                )
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.min ({min}) must be < exclusive_max ({ex_max})"
                )));
            }
            if let (Some(ex_min), Some(max)) = (col.exclusive_min, col.max)
                && matches!(
                    ex_min.partial_cmp_bound(&max),
                    Some(Ordering::Greater | Ordering::Equal)
                )
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.exclusive_min ({ex_min}) must be < max ({max})"
                )));
            }
            if let (Some(ex_min), Some(ex_max)) = (col.exclusive_min, col.exclusive_max)
                && matches!(
                    ex_min.partial_cmp_bound(&ex_max),
                    Some(Ordering::Greater | Ordering::Equal)
                )
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.exclusive_min ({ex_min}) must be < exclusive_max ({ex_max})"
                )));
            }

            if let Some(vals) = &col.forbid_values
                && vals.is_empty()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.forbid_values must not be empty"
                )));
            }
            if let (Some(allowed), Some(forbidden)) = (&col.allowed_values, &col.forbid_values) {
                for val in forbidden {
                    if allowed.contains(val) {
                        return Err(LakeDiffError::InvalidContract(format!(
                            "columns.{col_name} cannot both allow and forbid value `{val}`"
                        )));
                    }
                }
            }

            if let Some(pattern) = &col.regex {
                Regex::new(pattern).map_err(|err| {
                    LakeDiffError::InvalidContract(format!(
                        "columns.{col_name}.regex `{pattern}` failed to compile: {err}"
                    ))
                })?;
            }

            if let Some(psi) = col.max_psi {
                validate_non_negative_finite(&format!("columns.{col_name}.max_psi"), psi)?;
            }
            if let Some(w1) = col.max_w1_sigma {
                validate_non_negative_finite(&format!("columns.{col_name}.max_w1_sigma"), w1)?;
            }
            if let Some(ndv) = col.max_ndv_change_pct {
                validate_non_negative_finite(
                    &format!("columns.{col_name}.max_ndv_change_pct"),
                    ndv,
                )?;
            }
        }

        self.validate_v07()?;

        Ok(())
    }

    /// Validates the v0.7 additions: duplicate-key ratchet, `sorted_by`, airlock/freshness
    /// column rules, `[[conditional_rules]]` and `[[column_comparisons]]`.
    fn validate_v07(&self) -> Result<()> {
        let t = &self.table;
        validate_name_list("table.primary_key", &t.primary_key)?;
        validate_name_list("table.sorted_by", &t.sorted_by)?;
        if let Some(limit) = t.duplicate_key_sample_limit
            && limit > MAX_DUPLICATE_KEY_SAMPLE_LIMIT
        {
            return Err(LakeDiffError::InvalidContract(format!(
                "table.duplicate_key_sample_limit ({limit}) must be <= {MAX_DUPLICATE_KEY_SAMPLE_LIMIT}"
            )));
        }
        if let Some(pct) = t.max_duplicate_key_pct {
            if !pct.is_finite() || !(0.0..=100.0).contains(&pct) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "table.max_duplicate_key_pct ({pct}) must be finite and in [0.0, 100.0]"
                )));
            }
            if t.primary_key.is_empty() && t.composite_unique.is_empty() {
                return Err(LakeDiffError::InvalidContract(
                    "table.max_duplicate_key_pct requires a non-empty table.primary_key or table.composite_unique"
                        .to_owned(),
                ));
            }
        }
        if t.nulls_order.is_some() && t.sorted_by.is_empty() {
            return Err(LakeDiffError::InvalidContract(
                "table.nulls_order requires table.sorted_by".to_owned(),
            ));
        }

        for (col_name, col) in &self.columns {
            if let Some(fr) = &col.forbid_regex {
                validate_pattern_list(&format!("columns.{col_name}.forbid_regex"), fr)?;
            }
            if let Some(age) = col.max_age_days {
                validate_non_negative_finite(&format!("columns.{col_name}.max_age_days"), age)?;
            }
            let min_ns = match &col.min_date {
                Some(raw) => Some(parse_date_or_instant_ns(
                    &format!("columns.{col_name}.min_date"),
                    raw,
                )?),
                None => None,
            };
            let max_ns = match &col.max_date {
                Some(raw) => Some(parse_date_or_instant_ns(
                    &format!("columns.{col_name}.max_date"),
                    raw,
                )?),
                None => None,
            };
            if let (Some(lo), Some(hi)) = (min_ns, max_ns)
                && lo > hi
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "columns.{col_name}.min_date must be <= max_date"
                )));
            }
        }

        let mut seen_rules = std::collections::BTreeSet::new();
        for (idx, rule) in self.conditional_rules.iter().enumerate() {
            validate_conditional_rule(idx, rule)?;
            if !seen_rules.insert(rule.name.as_str()) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "conditional_rules[{idx}].name `{}` is not unique",
                    rule.name
                )));
            }
        }

        let mut seen_cmp = std::collections::BTreeSet::new();
        for (idx, cmp) in self.column_comparisons.iter().enumerate() {
            if cmp.left.trim().is_empty() || cmp.right.trim().is_empty() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "column_comparisons[{idx}].left/right must be non-empty"
                )));
            }
            if cmp.left == cmp.right {
                return Err(LakeDiffError::InvalidContract(format!(
                    "column_comparisons[{idx}].left and right must be different columns"
                )));
            }
            if let Some(name) = &cmp.name {
                if name.trim().is_empty() {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "column_comparisons[{idx}].name must not be empty"
                    )));
                }
                if !seen_cmp.insert(name.as_str()) {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "column_comparisons[{idx}].name `{name}` is not unique"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Returns true if any relative freshness rule (`max_age_days`, `forbid_future`) needs `--as-of`.
    #[must_use]
    pub fn needs_as_of(&self) -> bool {
        self.columns
            .values()
            .any(|c| c.max_age_days.is_some() || c.forbid_future)
    }

    /// Columns whose rule output must never include cell text (`redact_samples = true`).
    #[must_use]
    pub fn redacted_columns(&self) -> Vec<String> {
        self.columns
            .iter()
            .filter(|(_, c)| c.redact_samples)
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Returns true if evaluating this contract requires a full baseline profile
    /// (schema drift or statistical distribution drift) rather than just a row count.
    pub fn needs_full_baseline(&self) -> bool {
        self.table.schema_mode.is_some()
            || self.columns.values().any(|c| {
                c.max_psi.is_some() || c.max_w1_sigma.is_some() || c.max_ndv_change_pct.is_some()
            })
    }
}

fn validate_name_list(field: &str, names: &[String]) -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    for (idx, name) in names.iter().enumerate() {
        if name.trim().is_empty() {
            return Err(LakeDiffError::InvalidContract(format!(
                "{field}[{idx}] must be a non-empty column name"
            )));
        }
        if !seen.insert(name.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "{field} contains duplicate column `{name}`"
            )));
        }
    }
    Ok(())
}

fn validate_pattern_list(field: &str, patterns: &StringOrList) -> Result<()> {
    let list = patterns.to_vec();
    if list.is_empty() {
        return Err(LakeDiffError::InvalidContract(format!(
            "{field} must contain at least one pattern"
        )));
    }
    for (i, pattern) in list.iter().enumerate() {
        if pattern.is_empty() {
            return Err(LakeDiffError::InvalidContract(format!(
                "{field}[{i}] must not be an empty pattern"
            )));
        }
        // The error cites the pattern index; the regex engine's own message may quote it.
        Regex::new(pattern).map_err(|err| {
            LakeDiffError::InvalidContract(format!("{field}[{i}] failed to compile: {err}"))
        })?;
    }
    Ok(())
}

fn validate_conditional_rule(idx: usize, rule: &ConditionalRule) -> Result<()> {
    let at = |field: &str| format!("conditional_rules[{idx}].{field}");
    if rule.name.trim().is_empty() {
        return Err(LakeDiffError::InvalidContract(format!(
            "{} must not be empty",
            at("name")
        )));
    }
    if rule.when_column.trim().is_empty() {
        return Err(LakeDiffError::InvalidContract(format!(
            "{} must not be empty",
            at("when_column")
        )));
    }
    if rule.target_column.trim().is_empty() {
        return Err(LakeDiffError::InvalidContract(format!(
            "{} must not be empty",
            at("target_column")
        )));
    }
    let conditions = usize::from(rule.when_eq.is_some())
        + usize::from(rule.when_in.is_some())
        + usize::from(rule.when_not_null);
    if conditions != 1 {
        return Err(LakeDiffError::InvalidContract(format!(
            "conditional_rules[{idx}] (`{}`) must set exactly one of when_eq, when_in, when_not_null = true (found {conditions})",
            rule.name
        )));
    }
    if let Some(vals) = &rule.when_in
        && vals.is_empty()
    {
        return Err(LakeDiffError::InvalidContract(format!(
            "{} must not be empty",
            at("when_in")
        )));
    }
    let has_value_predicate = rule.forbid_blank
        || rule.forbid_regex.is_some()
        || rule.regex.is_some()
        || rule.allowed_values.is_some()
        || rule.min.is_some()
        || rule.max.is_some();
    if !(rule.must_be_null || rule.not_null || has_value_predicate) {
        return Err(LakeDiffError::InvalidContract(format!(
            "conditional_rules[{idx}] (`{}`) must configure at least one predicate",
            rule.name
        )));
    }
    if rule.must_be_null && (rule.not_null || has_value_predicate) {
        return Err(LakeDiffError::InvalidContract(format!(
            "conditional_rules[{idx}] (`{}`): must_be_null cannot be combined with not_null or value predicates",
            rule.name
        )));
    }
    if let Some(fr) = &rule.forbid_regex {
        validate_pattern_list(&at("forbid_regex"), fr)?;
    }
    if let Some(pattern) = &rule.regex {
        Regex::new(pattern).map_err(|err| {
            LakeDiffError::InvalidContract(format!("{} failed to compile: {err}", at("regex")))
        })?;
    }
    for (field, bound) in [("min", rule.min), ("max", rule.max)] {
        if let Some(b) = bound
            && !b.is_finite()
        {
            return Err(LakeDiffError::InvalidContract(format!(
                "{} must be finite",
                at(field)
            )));
        }
    }
    if let (Some(min), Some(max)) = (rule.min, rule.max)
        && matches!(min.partial_cmp_bound(&max), Some(Ordering::Greater))
    {
        return Err(LakeDiffError::InvalidContract(format!(
            "conditional_rules[{idx}] (`{}`): min ({min}) must be <= max ({max})",
            rule.name
        )));
    }
    if let Some(vals) = &rule.allowed_values
        && vals.is_empty()
    {
        return Err(LakeDiffError::InvalidContract(format!(
            "{} must not be empty",
            at("allowed_values")
        )));
    }
    Ok(())
}

fn validate_non_negative_finite(field: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(LakeDiffError::InvalidContract(format!(
            "{field} ({value}) must be finite and >= 0.0"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn valid_contract_parses() {
        let toml_str = r#"
[table]
row_count_min = 10
row_count_max = 1000
max_row_count_drop_pct = 5.0
max_null_rate = 0.05
schema_mode = "strict"
composite_unique = [["tenant_id", "event_id"]]

[columns.amount]
not_null = true
min = 0.0
max = 10000.0
max_psi = 0.25
max_w1_sigma = 0.5
max_ndv_change_pct = 15.0

[columns.status]
allowed_values = ["pending", "paid", "failed"]
regex = "^(pending|paid|failed)$"
unique = false
"#;
        let contract = Contract::from_toml_str(toml_str).unwrap();
        assert_eq!(contract.table.row_count_min, Some(10));
        assert_eq!(contract.table.schema_mode.as_deref(), Some("strict"));
        assert_eq!(contract.columns.len(), 2);
        assert!(
            contract.columns["status"]
                .compiled_regex()
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn rejects_unknown_fields() {
        let bad_top = r#"
unknown_top = 42
[table]
row_count_min = 1
"#;
        let err = Contract::from_toml_str(bad_top).unwrap_err();
        assert!(matches!(err, LakeDiffError::InvalidContract(_)));

        let bad_table = r#"
[table]
bogus_field = true
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_table),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_col = r#"
[columns.id]
unknown_rule = "nope"
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_col),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn rejects_invalid_constraints() {
        let bad_regex = r#"
[columns.email]
regex = "[unclosed"
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_regex),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_minmax = r#"
[columns.price]
min = 100.0
max = 10.0
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_minmax),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_null_rate = r#"
[table]
max_null_rate = 1.5
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_null_rate),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_schema_mode = r#"
[table]
schema_mode = "invalid_mode"
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_schema_mode),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_threshold = r#"
[columns.score]
max_psi = -0.1
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_threshold),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn loads_from_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("contract.toml");
        std::fs::write(
            &path,
            "[table]\nschema_mode = \"intersect\"\n[columns.id]\nnot_null = true\nunique = true\n",
        )
        .unwrap();
        let contract = Contract::from_file(&path).unwrap();
        assert!(contract.columns["id"].not_null);
        assert!(contract.columns["id"].unique);

        let yaml_path = dir.path().join("odcs.yaml");
        std::fs::write(
            &yaml_path,
            "apiVersion: v3.2.0\nkind: DataContract\nschema:\n  - name: orders\n    properties:\n      - name: amount\n        logicalTypeOptions:\n          exclusiveMinimum: 0\n          exclusiveMaximum: 100\n",
        )
        .unwrap();
        let (odcs_contract, diags) = Contract::from_file_with_object(&yaml_path, None).unwrap();
        assert!(diags.is_empty());
        assert_eq!(
            odcs_contract.columns["amount"].exclusive_min,
            Some(NumericBound::Int(0))
        );
        assert_eq!(
            odcs_contract.columns["amount"].exclusive_max,
            Some(NumericBound::Int(100))
        );
    }

    #[test]
    fn validates_exclusive_bounds_and_col_null_rate() {
        let valid = r#"
[columns.rate]
max_null_rate = 0.25
exclusive_min = 0.0
exclusive_max = 1.0
"#;
        assert!(Contract::from_toml_str(valid).is_ok());

        let both_min = r#"
[columns.x]
min = 0.0
exclusive_min = 0.0
"#;
        assert!(matches!(
            Contract::from_toml_str(both_min),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let ex_min_ge_max = r#"
[columns.x]
exclusive_min = 10.0
max = 10.0
"#;
        assert!(matches!(
            Contract::from_toml_str(ex_min_ge_max),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let bad_col_null_rate = r#"
[columns.x]
max_null_rate = 1.2
"#;
        assert!(matches!(
            Contract::from_toml_str(bad_col_null_rate),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn validates_forbid_blank_and_forbid_values() {
        let valid = r#"
[columns.name]
forbid_blank = true
forbid_values = ["", "N/A"]
"#;
        let contract = Contract::from_toml_str(valid).unwrap();
        assert!(contract.columns["name"].forbid_blank);
        assert_eq!(
            contract.columns["name"].forbid_values.as_deref(),
            Some(&[String::new(), "N/A".to_string()][..])
        );

        let empty_forbid = r#"
[columns.name]
forbid_values = []
"#;
        assert!(matches!(
            Contract::from_toml_str(empty_forbid),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let overlap = r#"
[columns.status]
allowed_values = ["pending", "N/A"]
forbid_values = ["N/A", "unknown"]
"#;
        assert!(matches!(
            Contract::from_toml_str(overlap),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    proptest! {
        #[test]
        fn prop_valid_bounds_and_thresholds_accepted(
            a in -1e6f64..1e6f64,
            b in -1e6f64..1e6f64,
            null_rate in 0.0f64..=1.0f64,
            psi in 0.0f64..100.0f64,
            w1 in 0.0f64..100.0f64,
            ndv in 0.0f64..1000.0f64,
        ) {
            let (min, max) = if a <= b { (a, b) } else { (b, a) };
            let toml_str = format!(
                "[table]\nmax_null_rate = {null_rate}\nschema_mode = \"evolve\"\n[columns.x]\nmin = {min}\nmax = {max}\nmax_psi = {psi}\nmax_w1_sigma = {w1}\nmax_ndv_change_pct = {ndv}\n"
            );
            prop_assert!(Contract::from_toml_str(&toml_str).is_ok());
        }
    }

    #[test]
    fn validates_null_requires_non_null_and_needs_full_baseline() {
        let valid = r#"
[table]
max_row_count_drop_pct = 10.0

[columns.id]
null_requires_non_null = "alt_id"
"#;
        let contract = Contract::from_toml_str(valid).unwrap();
        assert_eq!(
            contract.columns["id"].null_requires_non_null.as_deref(),
            Some("alt_id")
        );
        assert!(!contract.needs_full_baseline());

        let with_psi = r#"
[columns.amount]
max_psi = 0.2
"#;
        assert!(
            Contract::from_toml_str(with_psi)
                .unwrap()
                .needs_full_baseline()
        );

        let empty_companion = r#"
[columns.id]
null_requires_non_null = "   "
"#;
        assert!(matches!(
            Contract::from_toml_str(empty_companion),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let self_ref = r#"
[columns.id]
null_requires_non_null = "id"
"#;
        assert!(matches!(
            Contract::from_toml_str(self_ref),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn numeric_bound_exact_comparisons_and_serde() {
        let toml_str = r#"
[columns.big_int]
min = 9007199254740993

[columns.precise_dec]
exclusive_min = "0.0000000000000000001"
max = "99999999999999999999.99"
"#;
        let contract = Contract::from_toml_str(toml_str).unwrap();
        let big_min = contract.columns["big_int"].min.unwrap();
        assert_eq!(big_min, NumericBound::Int(9_007_199_254_740_993));
        assert_eq!(
            big_min.cmp_i128(9_007_199_254_740_992),
            Some(Ordering::Less)
        );
        assert_eq!(
            big_min.cmp_i128(9_007_199_254_740_993),
            Some(Ordering::Equal)
        );
        assert_eq!(
            big_min.cmp_i128(9_007_199_254_740_994),
            Some(Ordering::Greater)
        );
        assert_eq!(big_min.cmp_f64(f64::NAN), None);

        let dec_min = contract.columns["precise_dec"].exclusive_min.unwrap();
        assert_eq!(dec_min.cmp_decimal128(0, 19), Some(Ordering::Less));
        assert_eq!(dec_min.cmp_decimal128(1, 19), Some(Ordering::Equal));
        assert_eq!(dec_min.cmp_decimal128(2, 19), Some(Ordering::Greater));

        let roundtrip = toml::to_string(&contract).unwrap();
        let parsed = Contract::from_toml_str(&roundtrip).unwrap();
        assert_eq!(parsed, contract);

        let bad_str = r#"
[columns.x]
min = "not_a_number"
"#;
        assert!(Contract::from_toml_str(bad_str).is_err());
    }
    fn invalid(toml_str: &str) -> String {
        match Contract::from_toml_str(toml_str) {
            Err(LakeDiffError::InvalidContract(msg)) => msg,
            other => panic!("expected InvalidContract for\n{toml_str}\ngot {other:?}"),
        }
    }

    #[test]
    fn v07_contract_parses_and_round_trips() {
        let toml_str = r#"
[table]
primary_key = ["id"]
max_duplicate_key_pct = 2.5
duplicate_key_sample_limit = 3
sorted_by = ["ts", "id"]
nulls_order = "first"

[columns.note]
forbid_regex = ["@", "\\d{5}"]
redact_samples = true

[columns.updated_at]
max_age_days = 1.5
forbid_future = true
min_date = "2020-01-01"
max_date = "2030-01-01T00:00:00Z"

[[conditional_rules]]
name = "us_needs_state"
when_column = "country"
when_in = ["US", "CA"]
target_column = "state"
not_null = true
forbid_blank = true

[[conditional_rules]]
name = "paid_amount"
when_column = "status"
when_eq = "paid"
target_column = "amount"
min = 0
max = 9007199254740993

[[column_comparisons]]
name = "start_before_end"
left = "start_at"
op = "lte"
right = "end_at"
allow_either_null = false
"#;
        let c = Contract::from_toml_str(toml_str).unwrap();
        assert_eq!(c.table.primary_key, vec!["id".to_owned()]);
        assert_eq!(c.conditional_rules.len(), 2);
        assert!(!c.column_comparisons[0].allow_either_null);
        assert!(c.needs_as_of());
        assert_eq!(c.redacted_columns(), vec!["note".to_owned()]);
        let back = Contract::from_toml_str(&toml::to_string(&c).unwrap()).unwrap();
        assert_eq!(back, c);
    }

    #[test]
    fn legacy_contract_serialization_is_unchanged() {
        let c = Contract::from_toml_str(
            "[table]\nrow_count_min = 1\ncomposite_unique = [[\"a\"]]\n[columns.a]\nnot_null = true\n",
        )
        .unwrap();
        let out = toml::to_string(&c).unwrap();
        for key in [
            "primary_key",
            "max_duplicate_key_pct",
            "duplicate_key_sample_limit",
            "sorted_by",
            "nulls_order",
            "forbid_regex",
            "redact_samples",
            "max_age_days",
            "forbid_future",
            "min_date",
            "max_date",
            "conditional_rules",
            "column_comparisons",
        ] {
            assert!(!out.contains(key), "legacy output leaked `{key}`:\n{out}");
        }
        assert!(!c.needs_as_of());
        assert!(c.redacted_columns().is_empty());
    }

    #[test]
    fn v07_table_field_validation() {
        for bad in [
            "[table]\nprimary_key = [\"\"]\n",
            "[table]\nprimary_key = [\"a\", \"a\"]\n",
            "[table]\nsorted_by = [\" \"]\n",
            "[table]\nsorted_by = [\"a\", \"a\"]\n",
            "[table]\nnulls_order = \"last\"\n",
            "[table]\nmax_duplicate_key_pct = 1.0\n",
            "[table]\nprimary_key = [\"a\"]\nmax_duplicate_key_pct = 100.5\n",
            "[table]\nprimary_key = [\"a\"]\nmax_duplicate_key_pct = -0.1\n",
            "[table]\nprimary_key = [\"a\"]\nmax_duplicate_key_pct = nan\n",
        ] {
            let msg = invalid(bad);
            assert!(msg.contains("table."), "{msg}");
        }
        // composite_unique alone is enough to carry a ratchet; 0 disables samples.
        Contract::from_toml_str(
            "[table]\ncomposite_unique = [[\"a\"]]\nmax_duplicate_key_pct = 0.0\nduplicate_key_sample_limit = 0\n",
        )
        .unwrap();
    }

    #[test]
    fn v07_column_field_validation() {
        for (bad, needle) in [
            ("[columns.a]\nforbid_regex = []\n", "forbid_regex"),
            ("[columns.a]\nforbid_regex = \"\"\n", "forbid_regex"),
            (
                "[columns.a]\nforbid_regex = [\"ok\", \"[bad\"]\n",
                "forbid_regex[1]",
            ),
            ("[columns.a]\nmax_age_days = -1.0\n", "max_age_days"),
            ("[columns.a]\nmax_age_days = inf\n", "max_age_days"),
            ("[columns.a]\nmin_date = \"yesterday\"\n", "min_date"),
            ("[columns.a]\nmax_date = \"2026/01/01\"\n", "max_date"),
            (
                "[columns.a]\nmin_date = \"2026-02-01\"\nmax_date = \"2026-01-01\"\n",
                "min_date",
            ),
        ] {
            let msg = invalid(bad);
            assert!(msg.contains(needle), "`{needle}` not in `{msg}` for {bad}");
        }
        Contract::from_toml_str(
            "[columns.a]\nmin_date = \"2026-01-01\"\nmax_date = \"2026-01-01T00:00:00Z\"\nmax_age_days = 0.0\n",
        )
        .unwrap();
    }

    #[test]
    fn conditional_rule_validation() {
        let head = |body: &str| {
            format!(
                "[[conditional_rules]]\nname = \"r\"\nwhen_column = \"w\"\ntarget_column = \"t\"\n{body}"
            )
        };
        for (bad, needle) in [
            (head("not_null = true\n"), "exactly one"),
            (
                head("when_eq = \"x\"\nwhen_not_null = true\nnot_null = true\n"),
                "exactly one",
            ),
            (
                head("when_eq = \"x\"\nwhen_in = [\"y\"]\nnot_null = true\n"),
                "exactly one",
            ),
            (head("when_in = []\nnot_null = true\n"), "when_in"),
            (head("when_eq = \"x\"\n"), "at least one predicate"),
            (
                head("when_eq = \"x\"\nmust_be_null = true\nnot_null = true\n"),
                "must_be_null",
            ),
            (
                head("when_eq = \"x\"\nmust_be_null = true\nmin = 1\n"),
                "must_be_null",
            ),
            (head("when_eq = \"x\"\nregex = \"[\"\n"), "regex"),
            (
                head("when_eq = \"x\"\nforbid_regex = [\"a\", \"\"]\n"),
                "forbid_regex[1]",
            ),
            (head("when_eq = \"x\"\nmin = 5\nmax = 1\n"), "min"),
            (
                head("when_eq = \"x\"\nallowed_values = []\n"),
                "allowed_values",
            ),
            (
                "[[conditional_rules]]\nname = \"\"\nwhen_column = \"w\"\nwhen_eq = 1\ntarget_column = \"t\"\nnot_null = true\n"
                    .to_owned(),
                "name",
            ),
            (
                "[[conditional_rules]]\nname = \"r\"\nwhen_column = \"\"\nwhen_eq = 1\ntarget_column = \"t\"\nnot_null = true\n"
                    .to_owned(),
                "when_column",
            ),
            (
                "[[conditional_rules]]\nname = \"r\"\nwhen_column = \"w\"\nwhen_eq = 1\ntarget_column = \"\"\nnot_null = true\n"
                    .to_owned(),
                "target_column",
            ),
        ] {
            let msg = invalid(&bad);
            assert!(msg.contains(needle), "`{needle}` not in `{msg}` for\n{bad}");
        }
        let dup = format!(
            "{}{}",
            head("when_eq = \"x\"\nnot_null = true\n"),
            head("when_eq = \"y\"\nnot_null = true\n")
        );
        assert!(invalid(&dup).contains("not unique"));
        Contract::from_toml_str(&head(
            "when_not_null = true\nnot_null = true\nforbid_blank = true\nmin = 0\nmax = 10\n",
        ))
        .unwrap();
    }

    #[test]
    fn column_comparison_validation() {
        for (bad, needle) in [
            (
                "[[column_comparisons]]\nleft = \"a\"\nop = \"lt\"\nright = \"a\"\n",
                "different",
            ),
            (
                "[[column_comparisons]]\nleft = \"\"\nop = \"lt\"\nright = \"b\"\n",
                "non-empty",
            ),
            (
                "[[column_comparisons]]\nname = \"x\"\nleft = \"a\"\nop = \"lt\"\nright = \"b\"\n[[column_comparisons]]\nname = \"x\"\nleft = \"b\"\nop = \"gt\"\nright = \"c\"\n",
                "not unique",
            ),
        ] {
            let msg = invalid(bad);
            assert!(msg.contains(needle), "`{needle}` not in `{msg}`");
        }
        // duplicate *unnamed* comparisons are allowed
        Contract::from_toml_str(
            "[[column_comparisons]]\nleft = \"a\"\nop = \"lt\"\nright = \"b\"\n[[column_comparisons]]\nleft = \"a\"\nop = \"lt\"\nright = \"b\"\n",
        )
        .unwrap();
    }

    #[test]
    fn compare_op_semantics() {
        use Ordering::{Equal, Greater, Less};
        for (op, expect) in [
            (CompareOp::Lt, [true, false, false]),
            (CompareOp::Lte, [true, true, false]),
            (CompareOp::Eq, [false, true, false]),
            (CompareOp::Neq, [true, false, true]),
            (CompareOp::Gte, [false, true, true]),
            (CompareOp::Gt, [false, false, true]),
        ] {
            assert_eq!([op.holds(Less), op.holds(Equal), op.holds(Greater)], expect);
        }
    }
}
