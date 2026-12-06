//! v0.7 contract rules evaluated inside the single streaming `check` pass.
//!
//! * exact typed value comparison ([`CmpRef`], [`cmp_ref`]) shared by `column_comparisons` and
//!   `sorted_by` (integers in `i128`, decimals rescaled exactly in `i256`, temporals in epoch
//!   nanoseconds, floats via `NumericBound` exact semantics — never `f64` for integers/decimals)
//! * bounded positional violation samples ([`PosSamples`], at most 5, smallest
//!   `(file_idx, row_offset)` first, independent of batch arrival order)
//! * `forbid_regex`, `[[conditional_rules]]`, `[[column_comparisons]]`, freshness and `sorted_by`
//!
//! All per-rule state is O(1) or bounded (samples, per-batch summaries for `sorted_by`).
//! Cell text only ever reaches `RuleViolationSample.value`, and only when the relevant column does
//! not set `redact_samples`; messages carry counts, column names, rule names and indices only.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Date64Type, Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type,
    Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, RunEndIndexType,
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, FixedSizeBinaryArray,
    Float16Array, LargeBinaryArray, LargeStringArray, PrimitiveArray, RecordBatch, RunArray,
    StringArray, StringViewArray, UInt64Array,
};
use arrow_buffer::i256;
use arrow_schema::{ArrowError, DataType, TimeUnit};
use lakediff_core::contract::{
    ColumnComparison, ColumnContract, ConditionalRule, NullsOrder, NumericBound, ScalarLiteral,
};
use lakediff_core::spill::RowOffsetOrigin;
use lakediff_core::temporal::{AsOf, NANOS_PER_DAY, parse_date_or_instant_ns};
use lakediff_core::{LakeDiffError, Result};
use lakediff_source::FileMeta;
use regex::{Regex, RegexSet};

use crate::arrow_fmt::format_arrow_cell;
use crate::report::{RuleResult, RuleViolationSample};
use crate::tier1_check::{CellText, NumericBounds, check_numeric_bounds_inner, visit_str_values};

/// Maximum positional violation samples retained per rule.
pub(crate) const MAX_POS_SAMPLES: usize = 5;

/// Maximum bytes of cell text retained in one violation sample.
const MAX_SAMPLE_TEXT_BYTES: usize = 4096;

pub(crate) fn arrow_err(err: ArrowError) -> LakeDiffError {
    LakeDiffError::External(format!(
        "arrow error during contract rule evaluation: {err}"
    ))
}

// ---------------------------------------------------------------------------------------------
// Batch context
// ---------------------------------------------------------------------------------------------

/// One scanned batch plus its file/row provenance.
pub(crate) struct BatchCtx<'a> {
    pub(crate) file_idx: u32,
    pub(crate) origin: &'a RowOffsetOrigin,
    pub(crate) batch: &'a RecordBatch,
    pub(crate) names: &'a std::collections::HashMap<&'a str, usize>,
}

impl BatchCtx<'_> {
    pub(crate) fn num_rows(&self) -> usize {
        self.batch.num_rows()
    }

    pub(crate) fn pos(&self, row: usize) -> (u32, u32) {
        (self.file_idx, self.origin.row_offset(row))
    }

    pub(crate) fn raw_col(&self, name: &str) -> Option<&ArrayRef> {
        self.names.get(name).map(|&idx| self.batch.column(idx))
    }

    /// Column by name with dictionary / run-end encoding unwrapped to its logical values.
    pub(crate) fn flat_col(&self, name: &str) -> Result<Option<ArrayRef>> {
        match self.names.get(name) {
            Some(&idx) => unwrap_logical(self.batch.column(idx)).map(Some),
            None => Ok(None),
        }
    }
}

/// Unwrap `Dictionary` / `RunEndEncoded` arrays to a flat array of their logical values.
pub(crate) fn unwrap_logical(array: &ArrayRef) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Dictionary(..) => {
            let dict = array.as_any_dictionary();
            let values = unwrap_logical(dict.values())?;
            arrow_select::take::take(values.as_ref(), dict.keys(), None).map_err(arrow_err)
        }
        DataType::RunEndEncoded(run_ends, _) => match run_ends.data_type() {
            DataType::Int16 => ree_to_flat::<arrow_array::types::Int16Type>(array),
            DataType::Int32 => ree_to_flat::<Int32Type>(array),
            DataType::Int64 => ree_to_flat::<Int64Type>(array),
            other => Err(LakeDiffError::Unsupported(format!(
                "run-end index type {other} is not supported by contract rules"
            ))),
        },
        _ => Ok(ArrayRef::clone(array)),
    }
}

fn ree_to_flat<R: RunEndIndexType>(array: &ArrayRef) -> Result<ArrayRef> {
    let run = array
        .as_any()
        .downcast_ref::<RunArray<R>>()
        .ok_or_else(|| LakeDiffError::External("run-end array downcast failed".to_owned()))?;
    let logical: Vec<u64> = (0..run.len() as u64).collect();
    let phys = run.get_physical_indices(&logical).map_err(arrow_err)?;
    let idx = UInt64Array::from_iter_values(phys.iter().map(|&p| p as u64));
    let values = unwrap_logical(run.values())?;
    arrow_select::take::take(values.as_ref(), &idx, None).map_err(arrow_err)
}

// ---------------------------------------------------------------------------------------------
// Exact typed values
// ---------------------------------------------------------------------------------------------

/// Borrowed, exactly comparable cell value.
#[derive(Debug, Clone, Copy)]
pub(crate) enum CmpRef<'a> {
    Int(i128),
    /// Decimal `unscaled / 10^scale`.
    Dec(i256, i8),
    Float(f64),
    /// Epoch nanoseconds (UTC) for `Date32` / `Date64` / `Timestamp(*)`.
    Time(i128),
    Str(&'a str),
    Bytes(&'a [u8]),
    Bool(bool),
}

/// Owned counterpart of [`CmpRef`] for per-batch boundary summaries.
#[derive(Debug, Clone)]
pub(crate) enum OwnedVal {
    Int(i128),
    Dec(i256, i8),
    Float(f64),
    Time(i128),
    Str(String),
    Bytes(Vec<u8>),
    Bool(bool),
}

impl CmpRef<'_> {
    fn to_owned_val(self) -> OwnedVal {
        match self {
            Self::Int(v) => OwnedVal::Int(v),
            Self::Dec(u, s) => OwnedVal::Dec(u, s),
            Self::Float(f) => OwnedVal::Float(f),
            Self::Time(t) => OwnedVal::Time(t),
            Self::Str(s) => OwnedVal::Str(s.to_owned()),
            Self::Bytes(b) => OwnedVal::Bytes(b.to_vec()),
            Self::Bool(b) => OwnedVal::Bool(b),
        }
    }
}

impl OwnedVal {
    fn as_ref(&self) -> CmpRef<'_> {
        match self {
            Self::Int(v) => CmpRef::Int(*v),
            Self::Dec(u, s) => CmpRef::Dec(*u, *s),
            Self::Float(f) => CmpRef::Float(*f),
            Self::Time(t) => CmpRef::Time(*t),
            Self::Str(s) => CmpRef::Str(s),
            Self::Bytes(b) => CmpRef::Bytes(b),
            Self::Bool(b) => CmpRef::Bool(*b),
        }
    }
}

/// Comparable value families; only values of the same family compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    Numeric,
    Temporal,
    Text,
    Binary,
    Bool,
}

impl Family {
    fn label(self) -> &'static str {
        match self {
            Self::Numeric => "numeric",
            Self::Temporal => "temporal",
            Self::Text => "text",
            Self::Binary => "binary",
            Self::Bool => "boolean",
        }
    }
}

/// Family of a data type (dictionary / run-end wrappers are looked through).
pub(crate) fn family_of(dt: &DataType) -> Option<Family> {
    match dt {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64
        | DataType::Decimal32(..)
        | DataType::Decimal64(..)
        | DataType::Decimal128(..)
        | DataType::Decimal256(..) => Some(Family::Numeric),
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(..) => Some(Family::Temporal),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Some(Family::Text),
        DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => Some(Family::Binary),
        DataType::Boolean => Some(Family::Bool),
        DataType::Dictionary(_, v) => family_of(v),
        DataType::RunEndEncoded(_, f) => family_of(f.data_type()),
        _ => None,
    }
}

/// Row accessor over a flat (non-dictionary, non-REE) array.
pub(crate) type Reader<'a> = Box<dyn Fn(usize) -> Option<CmpRef<'a>> + 'a>;

macro_rules! prim_reader {
    ($array:expr, $t:ty, |$v:ident| $conv:expr) => {{
        let a = $array.as_any().downcast_ref::<PrimitiveArray<$t>>()?;
        let r: Reader<'a> = Box::new(move |i| {
            if a.is_null(i) {
                None
            } else {
                let $v = a.value(i);
                Some($conv)
            }
        });
        Some(r)
    }};
}

/// Build a row reader for a flat array. `None` when the type has no exact comparable form.
pub(crate) fn make_reader<'a>(array: &'a dyn Array) -> Option<Reader<'a>> {
    match array.data_type() {
        DataType::Int8 => prim_reader!(array, Int8Type, |v| CmpRef::Int(i128::from(v))),
        DataType::Int16 => prim_reader!(array, Int16Type, |v| CmpRef::Int(i128::from(v))),
        DataType::Int32 => prim_reader!(array, Int32Type, |v| CmpRef::Int(i128::from(v))),
        DataType::Int64 => prim_reader!(array, Int64Type, |v| CmpRef::Int(i128::from(v))),
        DataType::UInt8 => prim_reader!(array, UInt8Type, |v| CmpRef::Int(i128::from(v))),
        DataType::UInt16 => prim_reader!(array, UInt16Type, |v| CmpRef::Int(i128::from(v))),
        DataType::UInt32 => prim_reader!(array, UInt32Type, |v| CmpRef::Int(i128::from(v))),
        DataType::UInt64 => prim_reader!(array, UInt64Type, |v| CmpRef::Int(i128::from(v))),
        DataType::Float16 => {
            let a = array.as_any().downcast_ref::<Float16Array>()?;
            let r: Reader<'a> = Box::new(move |i| {
                if a.is_null(i) {
                    None
                } else {
                    Some(CmpRef::Float(f64::from(a.value(i).to_f32())))
                }
            });
            Some(r)
        }
        DataType::Float32 => prim_reader!(array, Float32Type, |v| CmpRef::Float(f64::from(v))),
        DataType::Float64 => prim_reader!(array, Float64Type, |v| CmpRef::Float(v)),
        DataType::Decimal32(_, s) => {
            let s = *s;
            prim_reader!(array, Decimal32Type, |v| CmpRef::Dec(
                i256::from_i128(i128::from(v)),
                s
            ))
        }
        DataType::Decimal64(_, s) => {
            let s = *s;
            prim_reader!(array, Decimal64Type, |v| CmpRef::Dec(
                i256::from_i128(i128::from(v)),
                s
            ))
        }
        DataType::Decimal128(_, s) => {
            let s = *s;
            prim_reader!(array, Decimal128Type, |v| CmpRef::Dec(
                i256::from_i128(v),
                s
            ))
        }
        DataType::Decimal256(_, s) => {
            let s = *s;
            prim_reader!(array, Decimal256Type, |v| CmpRef::Dec(v, s))
        }
        DataType::Date32 => prim_reader!(array, Date32Type, |v| CmpRef::Time(
            i128::from(v) * NANOS_PER_DAY
        )),
        DataType::Date64 => prim_reader!(array, Date64Type, |v| CmpRef::Time(
            i128::from(v) * 1_000_000
        )),
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => prim_reader!(array, TimestampSecondType, |v| CmpRef::Time(
                i128::from(v) * 1_000_000_000
            )),
            TimeUnit::Millisecond => {
                prim_reader!(array, TimestampMillisecondType, |v| CmpRef::Time(
                    i128::from(v) * 1_000_000
                ))
            }
            TimeUnit::Microsecond => {
                prim_reader!(array, TimestampMicrosecondType, |v| CmpRef::Time(
                    i128::from(v) * 1_000
                ))
            }
            TimeUnit::Nanosecond => {
                prim_reader!(array, TimestampNanosecondType, |v| CmpRef::Time(
                    i128::from(v)
                ))
            }
        },
        DataType::Utf8 => {
            let a = array.as_any().downcast_ref::<StringArray>()?;
            let r: Reader<'a> = Box::new(move |i| (!a.is_null(i)).then(|| CmpRef::Str(a.value(i))));
            Some(r)
        }
        DataType::LargeUtf8 => {
            let a = array.as_any().downcast_ref::<LargeStringArray>()?;
            let r: Reader<'a> = Box::new(move |i| (!a.is_null(i)).then(|| CmpRef::Str(a.value(i))));
            Some(r)
        }
        DataType::Utf8View => {
            let a = array.as_any().downcast_ref::<StringViewArray>()?;
            let r: Reader<'a> = Box::new(move |i| (!a.is_null(i)).then(|| CmpRef::Str(a.value(i))));
            Some(r)
        }
        DataType::Binary => {
            let a = array.as_any().downcast_ref::<BinaryArray>()?;
            let r: Reader<'a> =
                Box::new(move |i| (!a.is_null(i)).then(|| CmpRef::Bytes(a.value(i))));
            Some(r)
        }
        DataType::LargeBinary => {
            let a = array.as_any().downcast_ref::<LargeBinaryArray>()?;
            let r: Reader<'a> =
                Box::new(move |i| (!a.is_null(i)).then(|| CmpRef::Bytes(a.value(i))));
            Some(r)
        }
        DataType::BinaryView => {
            let a = array.as_any().downcast_ref::<BinaryViewArray>()?;
            let r: Reader<'a> =
                Box::new(move |i| (!a.is_null(i)).then(|| CmpRef::Bytes(a.value(i))));
            Some(r)
        }
        DataType::FixedSizeBinary(_) => {
            let a = array.as_any().downcast_ref::<FixedSizeBinaryArray>()?;
            let r: Reader<'a> =
                Box::new(move |i| (!a.is_null(i)).then(|| CmpRef::Bytes(a.value(i))));
            Some(r)
        }
        DataType::Boolean => {
            let a = array.as_any().downcast_ref::<BooleanArray>()?;
            let r: Reader<'a> =
                Box::new(move |i| (!a.is_null(i)).then(|| CmpRef::Bool(a.value(i))));
            Some(r)
        }
        _ => None,
    }
}

fn pow10_i256(exp: u32) -> Option<i256> {
    i256::from_i128(10).checked_pow(exp)
}

/// Exact decimal comparison after rescaling to the larger scale. `None` on `i256` overflow.
fn cmp_dec(a: i256, a_scale: i8, b: i256, b_scale: i8) -> Option<Ordering> {
    if a_scale == b_scale {
        return Some(a.cmp(&b));
    }
    let target = i32::from(a_scale.max(b_scale));
    let ma = pow10_i256(u32::try_from(target - i32::from(a_scale)).ok()?)?;
    let mb = pow10_i256(u32::try_from(target - i32::from(b_scale)).ok()?)?;
    let a2 = a.checked_mul(ma)?;
    let b2 = b.checked_mul(mb)?;
    Some(a2.cmp(&b2))
}

/// `decimal.cmp(float)`; `None` for `NaN`.
fn cmp_dec_float(unscaled: i256, scale: i8, f: f64) -> Option<Ordering> {
    match unscaled.to_i128() {
        Some(v) => NumericBound::Float(f).cmp_decimal128(v, scale),
        None => NumericBound::Float(f).cmp_decimal256(&unscaled.to_string(), scale),
    }
}

/// Exact `left.cmp(right)`. `None` means "not orderable" (NaN, `i256` overflow while rescaling,
/// or incompatible families) and is always treated as a violation by callers (fail closed).
pub(crate) fn cmp_ref(a: CmpRef<'_>, b: CmpRef<'_>) -> Option<Ordering> {
    match (a, b) {
        (CmpRef::Int(x), CmpRef::Int(y)) => Some(x.cmp(&y)),
        (CmpRef::Int(x), CmpRef::Dec(u, s)) => cmp_dec(i256::from_i128(x), 0, u, s),
        (CmpRef::Dec(u, s), CmpRef::Int(y)) => cmp_dec(u, s, i256::from_i128(y), 0),
        (CmpRef::Dec(ua, sa), CmpRef::Dec(ub, sb)) => cmp_dec(ua, sa, ub, sb),
        (CmpRef::Float(x), CmpRef::Float(y)) => x.partial_cmp(&y),
        (CmpRef::Int(i), CmpRef::Float(f)) => NumericBound::Float(f).cmp_i128(i),
        (CmpRef::Float(f), CmpRef::Int(i)) => {
            NumericBound::Float(f).cmp_i128(i).map(Ordering::reverse)
        }
        (CmpRef::Dec(u, s), CmpRef::Float(f)) => cmp_dec_float(u, s, f),
        (CmpRef::Float(f), CmpRef::Dec(u, s)) => cmp_dec_float(u, s, f).map(Ordering::reverse),
        (CmpRef::Time(x), CmpRef::Time(y)) => Some(x.cmp(&y)),
        (CmpRef::Str(x), CmpRef::Str(y)) => Some(x.as_bytes().cmp(y.as_bytes())),
        (CmpRef::Bytes(x), CmpRef::Bytes(y)) => Some(x.cmp(y)),
        (CmpRef::Bool(x), CmpRef::Bool(y)) => Some(x.cmp(&y)),
        _ => None,
    }
}

fn is_nan_ref(v: CmpRef<'_>) -> bool {
    matches!(v, CmpRef::Float(f) if f.is_nan())
}

fn is_numeric_ref(v: CmpRef<'_>) -> bool {
    matches!(v, CmpRef::Int(_) | CmpRef::Dec(..) | CmpRef::Float(_))
}

/// Total order for `sorted_by`: like [`cmp_ref`] but `NaN` sorts after every number (and equals
/// itself).
pub(crate) fn cmp_ref_total(a: CmpRef<'_>, b: CmpRef<'_>) -> Option<Ordering> {
    match (is_nan_ref(a), is_nan_ref(b)) {
        (true, true) => Some(Ordering::Equal),
        (true, false) => is_numeric_ref(b).then_some(Ordering::Greater),
        (false, true) => is_numeric_ref(a).then_some(Ordering::Less),
        (false, false) => cmp_ref(a, b),
    }
}

fn cmp_nullable(
    a: Option<CmpRef<'_>>,
    b: Option<CmpRef<'_>>,
    nulls_first: bool,
) -> Option<Ordering> {
    match (a, b) {
        (None, None) => Some(Ordering::Equal),
        (None, Some(_)) => Some(if nulls_first {
            Ordering::Less
        } else {
            Ordering::Greater
        }),
        (Some(_), None) => Some(if nulls_first {
            Ordering::Greater
        } else {
            Ordering::Less
        }),
        (Some(x), Some(y)) => cmp_ref_total(x, y),
    }
}

// ---------------------------------------------------------------------------------------------
// Bounded positional samples
// ---------------------------------------------------------------------------------------------

/// The `MAX_POS_SAMPLES` smallest `(file_idx, row_offset)` violations, independent of the order
/// in which batches arrive.
#[derive(Debug, Default)]
pub(crate) struct PosSamples {
    items: BTreeMap<(u32, u32), (Option<usize>, Option<String>)>,
}

impl PosSamples {
    pub(crate) fn would_keep(&self, pos: (u32, u32)) -> bool {
        if self.items.contains_key(&pos) {
            return false;
        }
        self.items.len() < MAX_POS_SAMPLES
            || self
                .items
                .keys()
                .next_back()
                .is_some_and(|&worst| pos < worst)
    }

    pub(crate) fn insert(
        &mut self,
        pos: (u32, u32),
        pattern: Option<usize>,
        value: Option<String>,
    ) {
        if !self.would_keep(pos) {
            return;
        }
        self.items.insert(pos, (pattern, value));
        while self.items.len() > MAX_POS_SAMPLES {
            let Some(&worst) = self.items.keys().next_back() else {
                break;
            };
            self.items.remove(&worst);
        }
    }

    /// Offer a violation; `value` is only evaluated when the sample would be kept.
    pub(crate) fn offer(
        &mut self,
        pos: (u32, u32),
        pattern: Option<usize>,
        value: impl FnOnce() -> Option<String>,
    ) {
        if self.would_keep(pos) {
            self.insert(pos, pattern, value());
        }
    }

    pub(crate) fn into_report(self, files: &[FileMeta]) -> Vec<RuleViolationSample> {
        self.items
            .into_iter()
            .map(
                |((file_idx, row), (pattern_index, value))| RuleViolationSample {
                    file: Some(file_display_name(files, file_idx)),
                    row: u64::from(row),
                    pattern_index,
                    value,
                },
            )
            .collect()
    }
}

/// Display name for a scan `file_idx` (`meta.files[idx].path`, else `file#<idx>`).
pub(crate) fn file_display_name(files: &[FileMeta], file_idx: u32) -> String {
    files
        .get(file_idx as usize)
        .map_or_else(|| format!("file#{file_idx}"), |f| f.path.clone())
}

fn cap_text(s: &str) -> String {
    if s.len() <= MAX_SAMPLE_TEXT_BYTES {
        return s.to_owned();
    }
    let mut cut = MAX_SAMPLE_TEXT_BYTES;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    let mut out = s[..cut].to_owned();
    out.push('…');
    out
}

fn cell_text(array: &dyn Array, row: usize) -> String {
    cap_text(&format_arrow_cell(array, row, usize::MAX, usize::MAX))
}

/// The logical value type behind dictionary and run-end encodings.
fn value_type(dt: &DataType) -> &DataType {
    match dt {
        DataType::Dictionary(_, v) => value_type(v),
        DataType::RunEndEncoded(_, f) => value_type(f.data_type()),
        other => other,
    }
}

/// Text rules cannot see inside raw bytes; refuse rather than report the hex rendering as clean.
fn reject_binary_text_rule(dt: &DataType, what: &str) -> Result<()> {
    if matches!(
        value_type(dt),
        DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
    ) {
        return Err(LakeDiffError::InvalidContract(format!(
            "{what}: binary column ({dt}) cannot be matched as text"
        )));
    }
    Ok(())
}

fn literal_fits(lit: &ScalarLiteral, dt: &DataType) -> bool {
    let numeric = dt.is_numeric();
    match lit {
        ScalarLiteral::Bool(_) => matches!(dt, DataType::Boolean),
        ScalarLiteral::Int(_) | ScalarLiteral::Float(_) => numeric,
        ScalarLiteral::Str(_) => !numeric && !matches!(dt, DataType::Boolean),
    }
}

/// `1.50` → `1.5`, `1.00` → `1`: decimal display text in the same form as a TOML number.
fn trim_decimal_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

// ---------------------------------------------------------------------------------------------
// forbid_regex (airlock)
// ---------------------------------------------------------------------------------------------

fn build_regex_set(patterns: &[String]) -> Result<RegexSet> {
    RegexSet::new(patterns).map_err(|err| {
        LakeDiffError::InvalidContract(format!("forbid_regex failed to compile: {err}"))
    })
}

/// Count rows whose value matches any pattern (each row once, first matching pattern recorded).
fn visit_forbid(
    array: &dyn Array,
    set: &RegexSet,
    redact: bool,
    pos_of: &dyn Fn(usize) -> (u32, u32),
    count: &mut u64,
    samples: &mut PosSamples,
) {
    let mut row = 0usize;
    visit_str_values(array, CellText::Exact, |opt| {
        let r = row;
        row += 1;
        if let Some(s) = opt
            && set.is_match(s.as_ref())
        {
            *count += 1;
            let pos = pos_of(r);
            if samples.would_keep(pos) {
                let idx = set.matches(s.as_ref()).iter().next();
                let value = if redact {
                    None
                } else {
                    Some(cap_text(s.as_ref()))
                };
                samples.insert(pos, idx, value);
            }
        }
    });
}

/// `columns.<col>.forbid_regex` → `contract.forbid_regex`.
pub(crate) struct ForbidRegexState {
    column: String,
    patterns: usize,
    set: RegexSet,
    redact: bool,
    count: u64,
    scanned: u64,
    samples: PosSamples,
}

impl ForbidRegexState {
    pub(crate) fn new(column: &str, contract: &ColumnContract) -> Result<Option<Self>> {
        let Some(fr) = &contract.forbid_regex else {
            return Ok(None);
        };
        let patterns = fr.to_vec();
        Ok(Some(Self {
            column: column.to_owned(),
            patterns: patterns.len(),
            set: build_regex_set(&patterns)?,
            redact: contract.redact_samples,
            count: 0,
            scanned: 0,
            samples: PosSamples::default(),
        }))
    }

    pub(crate) fn column(&self) -> &str {
        &self.column
    }

    pub(crate) fn process(&mut self, ctx: &BatchCtx<'_>, array: &dyn Array) -> Result<()> {
        reject_binary_text_rule(
            array.data_type(),
            &format!("forbid_regex on `{}`", self.column),
        )?;
        self.scanned += array.len() as u64;
        let pos_of = |r: usize| ctx.pos(r);
        visit_forbid(
            array,
            &self.set,
            self.redact,
            &pos_of,
            &mut self.count,
            &mut self.samples,
        );
        Ok(())
    }

    pub(crate) fn finish(self, files: &[FileMeta]) -> RuleResult {
        let mut res = RuleResult::new(
            "contract.forbid_regex",
            Some(self.column.clone()),
            self.count == 0,
            self.count,
            format!(
                "{} values matched forbid_regex ({} pattern(s)) on `{}`{}",
                self.count,
                self.patterns,
                self.column,
                if self.redact {
                    " (samples redacted)"
                } else {
                    ""
                }
            ),
        );
        res.redacted = self.redact;
        res.violation_samples = self.samples.into_report(files);
        res
    }
}

// ---------------------------------------------------------------------------------------------
// Conditional rules
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PredKind {
    MustBeNull,
    NotNull,
    ForbidBlank,
    ForbidRegex,
    Regex,
    AllowedValues,
    Min,
    Max,
}

impl PredKind {
    fn name(self) -> &'static str {
        match self {
            Self::MustBeNull => "must_be_null",
            Self::NotNull => "not_null",
            Self::ForbidBlank => "forbid_blank",
            Self::ForbidRegex => "forbid_regex",
            Self::Regex => "regex",
            Self::AllowedValues => "allowed_values",
            Self::Min => "min",
            Self::Max => "max",
        }
    }
}

struct PredSlot {
    kind: PredKind,
    failed: u64,
    samples: PosSamples,
}

/// One `[[conditional_rules]]` entry.
pub(crate) struct ConditionalState {
    rule: ConditionalRule,
    when_set: Option<HashSet<String>>,
    forbid: Option<RegexSet>,
    regex: Option<Regex>,
    allowed: Option<HashSet<String>>,
    redact: bool,
    matched_rows: u64,
    non_numeric: bool,
    types_checked: bool,
    slots: Vec<PredSlot>,
}

impl ConditionalState {
    pub(crate) fn new(rule: &ConditionalRule, target_redacted: bool) -> Result<Self> {
        let when_set: Option<HashSet<String>> = if let Some(v) = &rule.when_eq {
            Some(std::iter::once(ScalarLiteral::canonical_string(v)).collect())
        } else {
            rule.when_in
                .as_ref()
                .map(|vals| vals.iter().map(ScalarLiteral::canonical_string).collect())
        };
        let forbid = match &rule.forbid_regex {
            Some(fr) => Some(build_regex_set(&fr.to_vec())?),
            None => None,
        };
        let regex = match &rule.regex {
            Some(p) => Some(Regex::new(p).map_err(|err| {
                LakeDiffError::InvalidContract(format!(
                    "conditional rule `{}` regex failed to compile: {err}",
                    rule.name
                ))
            })?),
            None => None,
        };
        let mut kinds = Vec::new();
        if rule.must_be_null {
            kinds.push(PredKind::MustBeNull);
        }
        if rule.not_null {
            kinds.push(PredKind::NotNull);
        }
        if rule.forbid_blank {
            kinds.push(PredKind::ForbidBlank);
        }
        if rule.forbid_regex.is_some() {
            kinds.push(PredKind::ForbidRegex);
        }
        if rule.regex.is_some() {
            kinds.push(PredKind::Regex);
        }
        if rule.allowed_values.is_some() {
            kinds.push(PredKind::AllowedValues);
        }
        if rule.min.is_some() {
            kinds.push(PredKind::Min);
        }
        if rule.max.is_some() {
            kinds.push(PredKind::Max);
        }
        Ok(Self {
            allowed: rule
                .allowed_values
                .as_ref()
                .map(|v| v.iter().cloned().collect()),
            rule: rule.clone(),
            when_set,
            forbid,
            regex,
            redact: target_redacted,
            matched_rows: 0,
            non_numeric: false,
            types_checked: false,
            slots: kinds
                .into_iter()
                .map(|kind| PredSlot {
                    kind,
                    failed: 0,
                    samples: PosSamples::default(),
                })
                .collect(),
        })
    }

    /// Fail closed on literals that can never equal a `when_column` value, and on text
    /// predicates over binary targets, instead of silently matching nothing.
    fn check_types(&self, when_dt: &DataType, target_dt: &DataType) -> Result<()> {
        let rule = &self.rule;
        let literals = rule.when_eq.iter().chain(rule.when_in.iter().flatten());
        for lit in literals {
            if !literal_fits(lit, value_type(when_dt)) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "conditional rule `{}`: literal {} can never equal `{}` ({when_dt}); \
                     quote text, temporal and nested values, leave numbers and booleans bare",
                    rule.name,
                    lit.canonical_string(),
                    rule.when_column,
                )));
            }
        }
        if rule.forbid_regex.is_some() || rule.regex.is_some() {
            reject_binary_text_rule(
                target_dt,
                &format!(
                    "conditional rule `{}` regex on `{}`",
                    rule.name, rule.target_column
                ),
            )?;
        }
        Ok(())
    }

    pub(crate) fn process(&mut self, ctx: &BatchCtx<'_>) -> Result<()> {
        let (Some(when), Some(target)) = (
            ctx.flat_col(&self.rule.when_column)?,
            ctx.flat_col(&self.rule.target_column)?,
        ) else {
            return Ok(());
        };
        if !self.types_checked {
            self.check_types(when.data_type(), target.data_type())?;
            self.types_checked = true;
        }
        let n = ctx.num_rows();
        let mut sel: Vec<usize> = Vec::new();
        match &self.when_set {
            Some(set) => {
                let decimal = matches!(
                    value_type(when.data_type()),
                    DataType::Decimal32(..)
                        | DataType::Decimal64(..)
                        | DataType::Decimal128(..)
                        | DataType::Decimal256(..)
                );
                let mut i = 0usize;
                visit_str_values(when.as_ref(), CellText::Exact, |s| {
                    if let Some(s) = s {
                        let s = if decimal {
                            trim_decimal_zeros(&s)
                        } else {
                            s.as_ref()
                        };
                        if set.contains(s) {
                            sel.push(i);
                        }
                    }
                    i += 1;
                });
            }
            None => {
                for i in 0..n {
                    if when.is_valid(i) {
                        sel.push(i);
                    }
                }
            }
        }
        if sel.is_empty() {
            return Ok(());
        }
        self.matched_rows += sel.len() as u64;
        let mut mask = vec![false; n];
        for &i in &sel {
            mask[i] = true;
        }
        let filtered = arrow_select::filter::filter(target.as_ref(), &BooleanArray::from(mask))
            .map_err(arrow_err)?;
        let filtered = filtered.as_ref();
        let pos_of = |j: usize| ctx.pos(sel[j]);
        let redact = self.redact;
        let value_text = |j: usize| (!redact).then(|| cell_text(filtered, j));

        let needs_numeric = self
            .slots
            .iter()
            .any(|s| matches!(s.kind, PredKind::Min | PredKind::Max));
        if needs_numeric && !self.non_numeric {
            let bounds = NumericBounds {
                min: self.rule.min,
                max: self.rule.max,
                exclusive_min: None,
                exclusive_max: None,
            };
            let mut fails = [0u64; 2];
            // Rows arrive in ascending order within the batch and PosSamples keeps the smallest
            // positions, so only the first MAX_POS_SAMPLES hits per bound can ever be kept.
            let mut hits: Vec<(usize, [bool; 2])> = Vec::new();
            let mut kept = [0usize; 2];
            let mut row = 0usize;
            let ok = check_numeric_bounds_inner(filtered, &bounds, &mut |flags, count| {
                if let Some(f) = flags {
                    let count_us = usize::try_from(count).unwrap_or(usize::MAX);
                    for k in 0..count_us.min(MAX_POS_SAMPLES) {
                        let want = [
                            f[0] && kept[0] < MAX_POS_SAMPLES,
                            f[1] && kept[1] < MAX_POS_SAMPLES,
                        ];
                        if want[0] || want[1] {
                            hits.push((row + k, want));
                            kept[0] += usize::from(want[0]);
                            kept[1] += usize::from(want[1]);
                        }
                    }
                    if f[0] {
                        fails[0] += count;
                    }
                    if f[1] {
                        fails[1] += count;
                    }
                }
                row += usize::try_from(count).unwrap_or(0);
            });
            if ok {
                for slot in &mut self.slots {
                    let idx = match slot.kind {
                        PredKind::Min => 0,
                        PredKind::Max => 1,
                        _ => continue,
                    };
                    slot.failed += fails[idx];
                    for &(j, f) in &hits {
                        if f[idx] {
                            slot.samples.offer(pos_of(j), None, || value_text(j));
                        }
                    }
                }
            } else {
                self.non_numeric = true;
            }
        }

        for slot in &mut self.slots {
            match slot.kind {
                PredKind::MustBeNull => {
                    for j in 0..filtered.len() {
                        if filtered.is_valid(j) {
                            slot.failed += 1;
                            slot.samples.offer(pos_of(j), None, || value_text(j));
                        }
                    }
                }
                PredKind::NotNull => {
                    for j in 0..filtered.len() {
                        if filtered.is_null(j) {
                            slot.failed += 1;
                            slot.samples.offer(pos_of(j), None, || None);
                        }
                    }
                }
                PredKind::ForbidBlank => {
                    let mut j = 0usize;
                    visit_str_values(filtered, CellText::Exact, |opt| {
                        let r = j;
                        j += 1;
                        if let Some(s) = opt
                            && s.trim().is_empty()
                        {
                            slot.failed += 1;
                            slot.samples
                                .offer(pos_of(r), None, || (!redact).then(|| cap_text(&s)));
                        }
                    });
                }
                PredKind::ForbidRegex => {
                    if let Some(set) = &self.forbid {
                        visit_forbid(
                            filtered,
                            set,
                            redact,
                            &pos_of,
                            &mut slot.failed,
                            &mut slot.samples,
                        );
                    }
                }
                PredKind::Regex => {
                    if let Some(re) = &self.regex {
                        let mut j = 0usize;
                        visit_str_values(filtered, CellText::Exact, |opt| {
                            let r = j;
                            j += 1;
                            if let Some(s) = opt
                                && !re.is_match(s.as_ref())
                            {
                                slot.failed += 1;
                                slot.samples
                                    .offer(pos_of(r), None, || (!redact).then(|| cap_text(&s)));
                            }
                        });
                    }
                }
                PredKind::AllowedValues => {
                    if let Some(set) = &self.allowed {
                        let mut j = 0usize;
                        visit_str_values(filtered, CellText::Exact, |opt| {
                            let r = j;
                            j += 1;
                            if let Some(s) = opt
                                && !set.contains(s.as_ref())
                            {
                                slot.failed += 1;
                                slot.samples
                                    .offer(pos_of(r), None, || (!redact).then(|| cap_text(&s)));
                            }
                        });
                    }
                }
                PredKind::Min | PredKind::Max => {}
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self, files: &[FileMeta]) -> Vec<RuleResult> {
        let rule = &self.rule;
        let when_desc = if rule.when_not_null {
            format!("`{}` is not null", rule.when_column)
        } else {
            format!("`{}` matches the configured condition", rule.when_column)
        };
        let mut out = Vec::with_capacity(self.slots.len());
        for slot in self.slots {
            let rule_id = format!("contract.conditional.{}", slot.kind.name());
            let column = Some(rule.target_column.clone());
            if self.non_numeric && matches!(slot.kind, PredKind::Min | PredKind::Max) {
                out.push(RuleResult::new(
                    rule_id,
                    column,
                    false,
                    1,
                    format!(
                        "conditional rule `{}`: min/max configured on non-numeric target column `{}`",
                        rule.name, rule.target_column
                    ),
                ));
                continue;
            }
            let mut res = RuleResult::new(
                rule_id,
                column,
                slot.failed == 0,
                slot.failed,
                format!(
                    "conditional rule `{}`: {} of {} rows where {} violate {} on `{}`{}",
                    rule.name,
                    slot.failed,
                    self.matched_rows,
                    when_desc,
                    slot.kind.name(),
                    rule.target_column,
                    if self.redact {
                        " (samples redacted)"
                    } else {
                        ""
                    }
                ),
            );
            res.redacted = self.redact;
            res.violation_samples = slot.samples.into_report(files);
            out.push(res);
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Column comparisons
// ---------------------------------------------------------------------------------------------

/// Schema-time compatibility of two column types (`None` = comparable).
pub(crate) fn comparison_incompatibility(
    label: &str,
    left: &DataType,
    right: &DataType,
) -> Option<String> {
    match (family_of(left), family_of(right)) {
        (Some(a), Some(b)) if a == b => None,
        (Some(a), Some(b)) => Some(format!(
            "column comparison `{label}`: incompatible type families ({} {left} vs {} {right})",
            a.label(),
            b.label()
        )),
        _ => Some(format!(
            "column comparison `{label}`: unsupported column type(s) ({left} vs {right})"
        )),
    }
}

/// One `[[column_comparisons]]` entry.
pub(crate) struct ComparisonState {
    cmp: ColumnComparison,
    label: String,
    incompatible: Option<String>,
    rows: u64,
    failed: u64,
    samples: PosSamples,
}

impl ComparisonState {
    /// `left_ty` / `right_ty` come from the dataset schema when known, so incompatible type
    /// families fail before any row is scanned.
    pub(crate) fn new(
        cmp: &ColumnComparison,
        left_ty: Option<&DataType>,
        right_ty: Option<&DataType>,
    ) -> Self {
        let label = cmp
            .name
            .clone()
            .unwrap_or_else(|| format!("{} {} {}", cmp.left, cmp.op.symbol(), cmp.right));
        let incompatible = match (left_ty, right_ty) {
            (Some(l), Some(r)) => comparison_incompatibility(&label, l, r),
            _ => None,
        };
        Self {
            cmp: cmp.clone(),
            label,
            incompatible,
            rows: 0,
            failed: 0,
            samples: PosSamples::default(),
        }
    }

    pub(crate) fn process(&mut self, ctx: &BatchCtx<'_>) -> Result<()> {
        if self.incompatible.is_some() {
            return Ok(());
        }
        let (Some(l), Some(r)) = (
            ctx.flat_col(&self.cmp.left)?,
            ctx.flat_col(&self.cmp.right)?,
        ) else {
            return Ok(());
        };
        if let Some(msg) = comparison_incompatibility(&self.label, l.data_type(), r.data_type()) {
            self.incompatible = Some(msg);
            return Ok(());
        }
        let (Some(lr), Some(rr)) = (make_reader(l.as_ref()), make_reader(r.as_ref())) else {
            self.incompatible = Some(format!(
                "column comparison `{}`: unsupported column array type",
                self.label
            ));
            return Ok(());
        };
        let allow_null = self.cmp.allow_either_null;
        let op = self.cmp.op;
        for i in 0..ctx.num_rows() {
            self.rows += 1;
            let violated = match (lr(i), rr(i)) {
                (Some(a), Some(b)) => cmp_ref(a, b).is_none_or(|ord| !op.holds(ord)),
                _ => !allow_null,
            };
            if violated {
                self.failed += 1;
                self.samples.offer(ctx.pos(i), None, || None);
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self, files: &[FileMeta]) -> RuleResult {
        let column = Some(self.label.clone());
        if let Some(msg) = self.incompatible {
            return RuleResult::new("contract.column_comparison", column, false, 1, msg);
        }
        let mut res = RuleResult::new(
            "contract.column_comparison",
            column,
            self.failed == 0,
            self.failed,
            format!(
                "column comparison `{}`: {} of {} rows violate `{} {} {}` (allow_either_null={})",
                self.label,
                self.failed,
                self.rows,
                self.cmp.left,
                self.cmp.op.symbol(),
                self.cmp.right,
                self.cmp.allow_either_null
            ),
        );
        res.violation_samples = self.samples.into_report(files);
        res
    }
}

// ---------------------------------------------------------------------------------------------
// Freshness / date bounds
// ---------------------------------------------------------------------------------------------

/// Freshness and date-bound rules for one temporal column. All arithmetic is exact `i128`
/// epoch nanoseconds; naive timestamps are interpreted as UTC wall clock; dates are midnight UTC.
pub(crate) struct FreshState {
    column: String,
    redact: bool,
    max_age_days: Option<f64>,
    forbid_future: bool,
    min_ns: Option<i128>,
    max_ns: Option<i128>,
    as_of: Option<AsOf>,
    non_temporal: bool,
    max_seen: Option<i128>,
    future: u64,
    below_min: u64,
    above_max: u64,
    s_future: PosSamples,
    s_min: PosSamples,
    s_max: PosSamples,
}

impl FreshState {
    pub(crate) fn new(
        column: &str,
        c: &ColumnContract,
        as_of: Option<&AsOf>,
        schema_type: Option<&DataType>,
    ) -> Result<Option<Self>> {
        if c.max_age_days.is_none()
            && !c.forbid_future
            && c.min_date.is_none()
            && c.max_date.is_none()
        {
            return Ok(None);
        }
        let min_ns = match &c.min_date {
            Some(raw) => Some(parse_date_or_instant_ns(
                &format!("columns.{column}.min_date"),
                raw,
            )?),
            None => None,
        };
        let max_ns = match &c.max_date {
            Some(raw) => Some(parse_date_or_instant_ns(
                &format!("columns.{column}.max_date"),
                raw,
            )?),
            None => None,
        };
        Ok(Some(Self {
            column: column.to_owned(),
            redact: c.redact_samples,
            max_age_days: c.max_age_days,
            forbid_future: c.forbid_future,
            min_ns,
            max_ns,
            as_of: as_of.cloned(),
            non_temporal: schema_type.is_some_and(|dt| family_of(dt) != Some(Family::Temporal)),
            max_seen: None,
            future: 0,
            below_min: 0,
            above_max: 0,
            s_future: PosSamples::default(),
            s_min: PosSamples::default(),
            s_max: PosSamples::default(),
        }))
    }

    pub(crate) fn column(&self) -> &str {
        &self.column
    }

    pub(crate) fn process(&mut self, ctx: &BatchCtx<'_>, array: &ArrayRef) -> Result<()> {
        if self.non_temporal {
            return Ok(());
        }
        let flat = unwrap_logical(array)?;
        if family_of(flat.data_type()) != Some(Family::Temporal) {
            self.non_temporal = true;
            return Ok(());
        }
        let Some(reader) = make_reader(flat.as_ref()) else {
            self.non_temporal = true;
            return Ok(());
        };
        let as_of_ns = self.as_of.as_ref().map(|a| a.epoch_ns);
        for i in 0..flat.len() {
            let Some(CmpRef::Time(ns)) = reader(i) else {
                continue;
            };
            self.max_seen = Some(self.max_seen.map_or(ns, |m| m.max(ns)));
            if self.forbid_future
                && let Some(ao) = as_of_ns
                && ns > ao
            {
                self.future += 1;
                self.s_future.offer(ctx.pos(i), None, || None);
            }
            if let Some(lo) = self.min_ns
                && ns < lo
            {
                self.below_min += 1;
                self.s_min.offer(ctx.pos(i), None, || None);
            }
            if let Some(hi) = self.max_ns
                && ns > hi
            {
                self.above_max += 1;
                self.s_max.offer(ctx.pos(i), None, || None);
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self, files: &[FileMeta]) -> Vec<RuleResult> {
        let col = self.column.clone();
        let column = Some(col.clone());
        if self.non_temporal {
            return vec![RuleResult::new(
                "contract.temporal_type",
                column,
                false,
                1,
                format!(
                    "freshness/date rules (max_age_days, forbid_future, min_date, max_date) configured on non-temporal column `{col}`"
                ),
            )];
        }
        let mut out = Vec::new();
        if let Some(days) = self.max_age_days {
            let as_of_label = self
                .as_of
                .as_ref()
                .map_or_else(String::new, |a| a.rfc3339_utc.clone());
            let res = match (self.max_seen, self.as_of.as_ref()) {
                (Some(max_ns), Some(a)) => {
                    let window = (days * NANOS_PER_DAY as f64).round() as i128;
                    let threshold = a.epoch_ns.saturating_sub(window);
                    let passed = max_ns >= threshold;
                    let detail = if self.redact {
                        String::new()
                    } else {
                        let age = (a.epoch_ns - max_ns) as f64 / NANOS_PER_DAY as f64;
                        format!("; newest value is {age:.6} days before --as-of")
                    };
                    RuleResult::new(
                        "contract.max_age_days",
                        column.clone(),
                        passed,
                        u64::from(!passed),
                        format!(
                            "freshness on `{col}`: max_age_days={days} as_of={as_of_label} -> {}{detail}",
                            if passed { "fresh" } else { "stale" }
                        ),
                    )
                }
                _ => RuleResult::new(
                    "contract.max_age_days",
                    column.clone(),
                    false,
                    1,
                    format!(
                        "freshness unknown on `{col}`: no non-null values to evaluate max_age_days"
                    ),
                ),
            };
            out.push(res);
        }
        if self.forbid_future {
            let mut res = RuleResult::new(
                "contract.forbid_future",
                column.clone(),
                self.future == 0,
                self.future,
                format!(
                    "{} values later than --as-of {} on `{col}`",
                    self.future,
                    self.as_of.as_ref().map_or("", |a| a.rfc3339_utc.as_str())
                ),
            );
            res.violation_samples = self.s_future.into_report(files);
            out.push(res);
        }
        if self.min_ns.is_some() {
            let mut res = RuleResult::new(
                "contract.min_date",
                column.clone(),
                self.below_min == 0,
                self.below_min,
                format!("{} values earlier than min_date on `{col}`", self.below_min),
            );
            res.violation_samples = self.s_min.into_report(files);
            out.push(res);
        }
        if self.max_ns.is_some() {
            let mut res = RuleResult::new(
                "contract.max_date",
                column,
                self.above_max == 0,
                self.above_max,
                format!("{} values later than max_date on `{col}`", self.above_max),
            );
            res.violation_samples = self.s_max.into_report(files);
            out.push(res);
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// sorted_by
// ---------------------------------------------------------------------------------------------

struct BatchSummary {
    file_idx: u32,
    first_off: u32,
    last_off: u32,
    first: Vec<Option<OwnedVal>>,
    last: Vec<Option<OwnedVal>>,
}

impl BatchSummary {
    fn heap_bytes(&self) -> usize {
        let val = |v: &Option<OwnedVal>| match v {
            Some(OwnedVal::Str(s)) => s.len(),
            Some(OwnedVal::Bytes(b)) => b.len(),
            _ => 0,
        };
        std::mem::size_of::<Self>()
            + self.first.iter().chain(&self.last).map(val).sum::<usize>()
            + (self.first.len() + self.last.len()) * std::mem::size_of::<Option<OwnedVal>>()
    }
}

/// Lexicographic non-decreasing order over the whole dataset in canonical order
/// (`file_idx` asc, then row offset asc). Batches may arrive in any order: each batch records a
/// boundary summary and internal inversions; summaries are sorted and stitched in `finish`.
pub(crate) struct SortedByState {
    columns: Vec<String>,
    nulls_first: bool,
    /// Boundary summaries keyed by `(file_idx, first_off)`; row-contiguous neighbours are
    /// stitched and coalesced eagerly, so in-order delivery keeps O(files + readers) entries.
    summaries: std::collections::BTreeMap<(u32, u32), BatchSummary>,
    retained_bytes: usize,
    max_state_bytes: usize,
    inversions: u64,
    rows: u64,
    samples: PosSamples,
}

impl SortedByState {
    pub(crate) fn new(
        columns: &[String],
        nulls_order: Option<NullsOrder>,
        max_state_bytes: usize,
    ) -> Self {
        Self {
            columns: columns.to_vec(),
            nulls_first: matches!(nulls_order, Some(NullsOrder::First)),
            summaries: std::collections::BTreeMap::new(),
            retained_bytes: 0,
            max_state_bytes,
            inversions: 0,
            rows: 0,
            samples: PosSamples::default(),
        }
    }

    pub(crate) fn process(&mut self, ctx: &BatchCtx<'_>) -> Result<()> {
        let n = ctx.num_rows();
        if n == 0 {
            return Ok(());
        }
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(self.columns.len());
        for name in &self.columns {
            match ctx.flat_col(name)? {
                Some(a) => arrays.push(a),
                None => return Ok(()),
            }
        }
        let mut readers: Vec<Reader<'_>> = Vec::with_capacity(arrays.len());
        for (name, a) in self.columns.iter().zip(&arrays) {
            let Some(r) = make_reader(a.as_ref()) else {
                return Err(LakeDiffError::Unsupported(format!(
                    "sorted_by column `{name}` has an unsupported type ({})",
                    a.data_type()
                )));
            };
            readers.push(r);
        }
        if let RowOffsetOrigin::Explicit(offs) = ctx.origin
            && offs.windows(2).any(|w| w[0] > w[1])
        {
            return Err(LakeDiffError::External(
                "cannot verify sorted_by: scan batch rows are not in ascending row-offset order"
                    .to_owned(),
            ));
        }
        self.rows += n as u64;
        let nulls_first = self.nulls_first;
        let key_cmp = |i: usize, j: usize| -> Option<Ordering> {
            for r in &readers {
                match cmp_nullable(r(i), r(j), nulls_first) {
                    Some(Ordering::Equal) => {}
                    other => return other,
                }
            }
            Some(Ordering::Equal)
        };
        for i in 1..n {
            if key_cmp(i - 1, i).is_none_or(|o| o == Ordering::Greater) {
                self.inversions += 1;
                self.samples.offer(ctx.pos(i), None, || None);
            }
        }
        let owned = |row: usize| -> Vec<Option<OwnedVal>> {
            readers
                .iter()
                .map(|r| r(row).map(CmpRef::to_owned_val))
                .collect()
        };
        let summary = BatchSummary {
            file_idx: ctx.file_idx,
            first_off: ctx.origin.row_offset(0),
            last_off: ctx.origin.row_offset(n - 1),
            first: owned(0),
            last: owned(n - 1),
        };
        self.insert_summary(summary);
        if self.retained_bytes > self.max_state_bytes {
            return Err(LakeDiffError::BudgetExceeded(format!(
                "sorted_by boundary state ({} bytes across {} out-of-order batch runs) exceeds its {} byte state budget",
                self.retained_bytes,
                self.summaries.len(),
                self.max_state_bytes
            )));
        }
        Ok(())
    }

    /// `true` when `prev`'s last row and `next`'s first row are out of order.
    fn boundary_inverted(&self, prev: &BatchSummary, next: &BatchSummary) -> bool {
        let mut ord = Some(Ordering::Equal);
        for (a, b) in prev.last.iter().zip(&next.first) {
            ord = cmp_nullable(
                a.as_ref().map(OwnedVal::as_ref),
                b.as_ref().map(OwnedVal::as_ref),
                self.nulls_first,
            );
            if ord != Some(Ordering::Equal) {
                break;
            }
        }
        ord.is_none_or(|o| o == Ordering::Greater)
    }

    /// Insert a batch summary, eagerly stitching it to row-contiguous neighbours in the same file
    /// (no other batch can sit between them in canonical order) and coalescing the run.
    fn insert_summary(&mut self, mut summary: BatchSummary) {
        // Predecessor: same file, ends exactly one row before this batch starts.
        let pred_key = self
            .summaries
            .range(..(summary.file_idx, summary.first_off))
            .next_back()
            .filter(|(_, p)| {
                p.file_idx == summary.file_idx
                    && p.last_off.checked_add(1) == Some(summary.first_off)
            })
            .map(|(k, _)| *k);
        if let Some(key) = pred_key
            && let Some(pred) = self.summaries.remove(&key)
        {
            self.retained_bytes = self.retained_bytes.saturating_sub(pred.heap_bytes());
            if self.boundary_inverted(&pred, &summary) {
                self.inversions += 1;
                self.samples
                    .offer((summary.file_idx, summary.first_off), None, || None);
            }
            summary.first_off = pred.first_off;
            summary.first = pred.first;
        }
        // Successor: same file, starts exactly one row after this batch ends.
        let succ_key = summary
            .last_off
            .checked_add(1)
            .map(|next_off| (summary.file_idx, next_off))
            .filter(|k| self.summaries.contains_key(k));
        if let Some(key) = succ_key
            && let Some(succ) = self.summaries.remove(&key)
        {
            self.retained_bytes = self.retained_bytes.saturating_sub(succ.heap_bytes());
            if self.boundary_inverted(&summary, &succ) {
                self.inversions += 1;
                self.samples
                    .offer((succ.file_idx, succ.first_off), None, || None);
            }
            summary.last_off = succ.last_off;
            summary.last = succ.last;
        }
        self.retained_bytes = self.retained_bytes.saturating_add(summary.heap_bytes());
        self.summaries
            .insert((summary.file_idx, summary.first_off), summary);
    }

    pub(crate) fn finish(mut self, files: &[FileMeta]) -> RuleResult {
        let summaries: Vec<BatchSummary> =
            std::mem::take(&mut self.summaries).into_values().collect();
        for w in summaries.windows(2) {
            let (prev, next) = (&w[0], &w[1]);
            if self.boundary_inverted(prev, next) {
                self.inversions += 1;
                self.samples
                    .offer((next.file_idx, next.first_off), None, || None);
            }
        }
        let label = self.columns.join(",");
        let mut res = RuleResult::new(
            "contract.sorted_by",
            Some(label.clone()),
            self.inversions == 0,
            self.inversions,
            format!(
                "{} adjacent out-of-order row pairs over {} rows on sorted_by `{label}` (nulls {})",
                self.inversions,
                self.rows,
                if self.nulls_first { "first" } else { "last" }
            ),
        );
        res.violation_samples = self.samples.into_report(files);
        res
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;

    fn dec(v: i128, s: i8) -> CmpRef<'static> {
        CmpRef::Dec(i256::from_i128(v), s)
    }

    #[test]
    fn integers_are_exact_beyond_f64() {
        let a = CmpRef::Int(9_007_199_254_740_993);
        let b = CmpRef::Int(9_007_199_254_740_992);
        assert_eq!(cmp_ref(a, b), Some(Ordering::Greater));
        // Int vs float: 2^53 + 1 is strictly above the float 2^53.
        assert_eq!(
            cmp_ref(a, CmpRef::Float(9_007_199_254_740_992.0)),
            Some(Ordering::Greater)
        );
    }

    #[test]
    fn decimals_rescale_exactly() {
        // 1.10 == 1.1
        assert_eq!(cmp_ref(dec(110, 2), dec(11, 1)), Some(Ordering::Equal));
        // differ at the 18th digit
        let a = dec(1_000_000_000_000_000_001, 18);
        let b = dec(1_000_000_000_000_000_000, 18);
        assert_eq!(cmp_ref(a, b), Some(Ordering::Greater));
        // int vs decimal
        assert_eq!(cmp_ref(CmpRef::Int(2), dec(200, 2)), Some(Ordering::Equal));
        assert_eq!(cmp_ref(CmpRef::Int(2), dec(201, 2)), Some(Ordering::Less));
        // overflow while rescaling is "not orderable"
        let huge = CmpRef::Dec(
            i256::from_i128(i128::MAX)
                .checked_mul(i256::from_i128(i128::MAX))
                .unwrap(),
            0,
        );
        assert_eq!(cmp_ref(huge, dec(1, 40)), None);
    }

    #[test]
    fn floats_and_nan() {
        assert_eq!(cmp_ref(CmpRef::Float(f64::NAN), CmpRef::Int(1)), None);
        assert_eq!(cmp_ref(CmpRef::Int(1), CmpRef::Float(f64::NAN)), None);
        assert_eq!(
            cmp_ref_total(CmpRef::Float(f64::NAN), CmpRef::Float(1.0)),
            Some(Ordering::Greater)
        );
        assert_eq!(
            cmp_ref_total(CmpRef::Float(1.0), CmpRef::Float(f64::NAN)),
            Some(Ordering::Less)
        );
        assert_eq!(
            cmp_ref_total(CmpRef::Float(f64::NAN), CmpRef::Float(f64::NAN)),
            Some(Ordering::Equal)
        );
        assert_eq!(
            cmp_ref(dec(15, 1), CmpRef::Float(1.5)),
            Some(Ordering::Equal)
        );
        assert_eq!(
            cmp_ref(CmpRef::Float(1.6), dec(15, 1)),
            Some(Ordering::Greater)
        );
    }

    #[test]
    fn incompatible_families_are_not_orderable() {
        assert_eq!(cmp_ref(CmpRef::Str("a"), CmpRef::Int(1)), None);
        assert_eq!(cmp_ref(CmpRef::Time(1), CmpRef::Int(1)), None);
    }

    #[test]
    fn pos_samples_keep_smallest_regardless_of_order() {
        let mut fwd = PosSamples::default();
        let mut rev = PosSamples::default();
        let positions: Vec<(u32, u32)> = (0..20).map(|i| (i % 3, i * 7 % 11)).collect();
        for &p in &positions {
            fwd.insert(p, None, None);
        }
        for &p in positions.iter().rev() {
            rev.insert(p, None, None);
        }
        let a: Vec<_> = fwd.items.keys().copied().collect();
        let b: Vec<_> = rev.items.keys().copied().collect();
        assert_eq!(a, b);
        assert_eq!(a.len(), MAX_POS_SAMPLES);
        assert!(a.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn cap_text_respects_char_boundaries() {
        let s = "é".repeat(MAX_SAMPLE_TEXT_BYTES);
        let c = cap_text(&s);
        assert!(c.len() <= MAX_SAMPLE_TEXT_BYTES + 3);
        assert!(c.ends_with('…'));
    }
    fn feed(state: &mut SortedByState, file_idx: u32, start: u32, vals: &[Option<f64>]) {
        let b = RecordBatch::try_from_iter([(
            "k",
            std::sync::Arc::new(arrow_array::Float64Array::from(vals.to_vec())) as ArrayRef,
        )])
        .unwrap();
        let names: std::collections::HashMap<&str, usize> = [("k", 0usize)].into();
        let origin = RowOffsetOrigin::Contiguous(start);
        let ctx = BatchCtx {
            file_idx,
            origin: &origin,
            batch: &b,
            names: &names,
        };
        state.process(&ctx).unwrap();
    }

    fn permutations(n: usize) -> Vec<Vec<usize>> {
        fn rec(cur: &mut Vec<usize>, used: &mut Vec<bool>, n: usize, out: &mut Vec<Vec<usize>>) {
            if cur.len() == n {
                out.push(cur.clone());
                return;
            }
            for i in 0..n {
                if !used[i] {
                    used[i] = true;
                    cur.push(i);
                    rec(cur, used, n, out);
                    cur.pop();
                    used[i] = false;
                }
            }
        }
        let mut out = Vec::new();
        rec(&mut Vec::new(), &mut vec![false; n], n, &mut out);
        out
    }

    #[test]
    fn sorted_by_result_is_independent_of_batch_arrival_order() {
        let chunks: Vec<(u32, u32, Vec<Option<f64>>)> = vec![
            (0, 0, vec![Some(1.0), Some(2.0), Some(3.0)]),
            (0, 3, vec![Some(4.0), Some(5.0), Some(6.0)]),
            (0, 6, vec![Some(5.0), Some(8.0)]),
            (1, 0, vec![Some(1.0), Some(2.0)]),
            (1, 2, vec![Some(3.0), None]),
        ];
        let mut baseline: Option<(u64, Vec<RuleViolationSample>)> = None;
        for perm in permutations(chunks.len()) {
            let mut st = SortedByState::new(&["k".to_owned()], None, usize::MAX);
            for &i in &perm {
                let (f, o, v) = &chunks[i];
                feed(&mut st, *f, *o, v);
            }
            let res = st.finish(&[]);
            let got = (res.failed_count, res.violation_samples.clone());
            match &baseline {
                None => baseline = Some(got),
                Some(b) => assert_eq!(&got, b, "arrival order {perm:?} changed the result"),
            }
        }
        let (count, samples) = baseline.unwrap();
        // 6 -> 5 (inside file 0, across batches) and 8 -> 1 (across files).
        assert_eq!(count, 2);
        let rows: Vec<(Option<&str>, u64)> =
            samples.iter().map(|s| (s.file.as_deref(), s.row)).collect();
        assert_eq!(rows, vec![(Some("file#0"), 6), (Some("file#1"), 0)]);
    }

    #[test]
    fn sorted_by_nan_sorts_after_numbers_and_nulls_follow_nulls_order() {
        let mut ok = SortedByState::new(&["k".to_owned()], None, usize::MAX);
        feed(
            &mut ok,
            0,
            0,
            &[Some(1.0), Some(f64::NAN), Some(f64::NAN), None],
        );
        assert_eq!(ok.finish(&[]).failed_count, 0);
        let mut bad = SortedByState::new(&["k".to_owned()], Some(NullsOrder::First), usize::MAX);
        feed(&mut bad, 0, 0, &[Some(1.0), Some(f64::NAN), None]);
        assert_eq!(bad.finish(&[]).failed_count, 1);
    }

    #[test]
    fn explicit_offsets_must_ascend() {
        let b = RecordBatch::try_from_iter([(
            "k",
            std::sync::Arc::new(arrow_array::Int64Array::from(vec![1, 2])) as ArrayRef,
        )])
        .unwrap();
        let names: std::collections::HashMap<&str, usize> = [("k", 0usize)].into();
        let origin = RowOffsetOrigin::Explicit(vec![5, 3]);
        let ctx = BatchCtx {
            file_idx: 0,
            origin: &origin,
            batch: &b,
            names: &names,
        };
        let mut st = SortedByState::new(&["k".to_owned()], None, usize::MAX);
        assert!(st.process(&ctx).is_err());
    }

    #[test]
    fn unwrap_logical_flattens_dictionary_and_run_end_arrays() {
        use arrow_array::types::Int32Type;
        let dict: arrow_array::DictionaryArray<Int32Type> =
            vec![Some("a"), None, Some("b"), Some("a")]
                .into_iter()
                .collect();
        let flat = unwrap_logical(&(std::sync::Arc::new(dict) as ArrayRef)).unwrap();
        let strs = flat.as_string::<i32>();
        assert_eq!(
            strs.iter().collect::<Vec<_>>(),
            vec![Some("a"), None, Some("b"), Some("a")]
        );

        let run = arrow_array::RunArray::<Int32Type>::try_new(
            &arrow_array::Int32Array::from(vec![2, 5]),
            &arrow_array::Int64Array::from(vec![10, 20]),
        )
        .unwrap();
        let flat = unwrap_logical(&(std::sync::Arc::new(run) as ArrayRef)).unwrap();
        let ints = flat.as_primitive::<arrow_array::types::Int64Type>();
        assert_eq!(ints.values().to_vec(), vec![10, 10, 20, 20, 20]);
    }
}
