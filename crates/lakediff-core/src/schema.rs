use std::collections::{BTreeMap, HashMap, HashSet};

use arrow_schema::{DataType, Field, Schema};
use serde::{Deserialize, Serialize};
use twox_hash::xxhash3_128::Hasher as Xxh3_128;

use crate::canonical::{LogicalType, TzKind, is_variant_field};
use crate::error::{LakeDiffError, Result};
use crate::hasher::{ColumnHashSpec, ColumnInput, DefaultScalar};

const PARQUET_FIELD_ID_KEY: &str = "PARQUET:field_id";
const SCHEMA_FINGERPRINT_SEED: u64 = 0x4C4B_5343_4845_4D41;
const KEY_FINGERPRINT_SEED: u64 = 0x4C4B_4B45_5953_4554;

/// Schema alignment mode controlling how schema differences affect diff execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SchemaMode {
    /// Allow added/removed columns and compatible type evolution (default).
    #[default]
    Evolve,
    /// Diff only the intersection of shared columns.
    Intersect,
    /// Fail if columns are added/removed or have non-representation type changes.
    Strict,
}

/// Compatibility classification between a left and right column type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SchemaCompat {
    Exact,
    RepresentationDiff,
    Widening,
    LossyNumeric,
    TimezoneMismatch,
    Incompatible,
}

impl SchemaCompat {
    /// Return the more severe compatibility status when combining nested fields.
    #[must_use]
    const fn combine(self, other: Self) -> Self {
        use SchemaCompat::{
            Exact, Incompatible, LossyNumeric, RepresentationDiff, TimezoneMismatch, Widening,
        };
        const fn rank(c: SchemaCompat) -> u8 {
            match c {
                Exact => 0,
                RepresentationDiff => 1,
                Widening => 2,
                TimezoneMismatch => 3,
                LossyNumeric => 4,
                Incompatible => 5,
            }
        }
        if rank(self) >= rank(other) {
            self
        } else {
            other
        }
    }
}

/// Options governing schema alignment and diffing.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SchemaAlignOptions {
    pub mode: SchemaMode,
    pub ignore_columns: Vec<String>,
    /// Maps `right_column_name -> left_column_name`.
    pub renames: BTreeMap<String, String>,
    /// Treat `Timestamp(UtcInstant) <-> Timestamp(LocalNaive)` as `RepresentationDiff`.
    pub coerce_naive_utc: bool,
}

/// Type change detected for a matched column.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnTypeChange {
    pub name: String,
    pub left_type: String,
    pub right_type: String,
    pub compat: SchemaCompat,
}

/// Deterministic summary of differences between two Arrow schemas.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SchemaDiff {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub changed: Vec<ColumnTypeChange>,
    pub shared_columns: Vec<String>,
}

impl SchemaDiff {
    /// Returns `true` if the schema differences are breaking under `mode`.
    #[must_use]
    pub fn is_breaking(&self, mode: SchemaMode) -> bool {
        let has_incompatible = self
            .changed
            .iter()
            .any(|c| c.compat == SchemaCompat::Incompatible);
        match mode {
            SchemaMode::Evolve | SchemaMode::Intersect => has_incompatible,
            SchemaMode::Strict => {
                !self.added.is_empty()
                    || !self.removed.is_empty()
                    || self.changed.iter().any(|c| {
                        !matches!(
                            c.compat,
                            SchemaCompat::Exact | SchemaCompat::RepresentationDiff
                        )
                    })
            }
        }
    }

    /// Returns `true` if any matched column has a lossy numeric or timezone mismatch warning.
    #[must_use]
    pub fn has_lossy_or_tz_warnings(&self) -> bool {
        self.changed.iter().any(|c| {
            matches!(
                c.compat,
                SchemaCompat::LossyNumeric | SchemaCompat::TimezoneMismatch
            )
        })
    }
}

fn parquet_field_id(field: &Field) -> Option<&str> {
    field
        .metadata()
        .get(PARQUET_FIELD_ID_KEY)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
}

fn unwrap_encoding(mut dt: &DataType) -> &DataType {
    loop {
        match dt {
            DataType::Dictionary(_, v) => dt = v.as_ref(),
            DataType::RunEndEncoded(_, f) => dt = f.data_type(),
            _ => return dt,
        }
    }
}

fn int_bitwidth_and_signed(dt: &DataType) -> Option<(u8, bool)> {
    match dt {
        DataType::Int8 => Some((8, true)),
        DataType::Int16 => Some((16, true)),
        DataType::Int32 => Some((32, true)),
        DataType::Int64 => Some((64, true)),
        DataType::UInt8 => Some((8, false)),
        DataType::UInt16 => Some((16, false)),
        DataType::UInt32 => Some((32, false)),
        DataType::UInt64 => Some((64, false)),
        _ => None,
    }
}

fn float_bitwidth(dt: &DataType) -> Option<u8> {
    match dt {
        DataType::Float16 => Some(16),
        DataType::Float32 => Some(32),
        DataType::Float64 => Some(64),
        _ => None,
    }
}

/// Classify compatibility between two Arrow fields, preserving field metadata (e.g. Variant).
#[must_use]
pub fn classify_field_compat(left: &Field, right: &Field, coerce_naive_utc: bool) -> SchemaCompat {
    let l_var = is_variant_field(left);
    let r_var = is_variant_field(right);
    if l_var && r_var {
        return if left.data_type() == right.data_type() {
            SchemaCompat::Exact
        } else {
            SchemaCompat::RepresentationDiff
        };
    }
    if l_var != r_var {
        return SchemaCompat::Incompatible;
    }

    let l_unwrapped = unwrap_encoding(left.data_type());
    let r_unwrapped = unwrap_encoding(right.data_type());
    match (l_unwrapped, r_unwrapped) {
        (
            DataType::List(lf)
            | DataType::LargeList(lf)
            | DataType::ListView(lf)
            | DataType::LargeListView(lf)
            | DataType::FixedSizeList(lf, _),
            DataType::List(rf)
            | DataType::LargeList(rf)
            | DataType::ListView(rf)
            | DataType::LargeListView(rf)
            | DataType::FixedSizeList(rf, _),
        ) => {
            let inner = classify_field_compat(lf, rf, coerce_naive_utc);
            if left.data_type() == right.data_type() && inner == SchemaCompat::Exact {
                SchemaCompat::Exact
            } else if inner == SchemaCompat::Exact {
                SchemaCompat::RepresentationDiff
            } else {
                inner
            }
        }
        (DataType::Struct(l_fields), DataType::Struct(r_fields)) => {
            if l_fields.len() != r_fields.len() {
                return SchemaCompat::Incompatible;
            }
            let r_map: HashMap<&str, &Field> = r_fields
                .iter()
                .map(|f| (f.name().as_str(), f.as_ref()))
                .collect();
            let mut combined = SchemaCompat::Exact;
            for lf in l_fields {
                let Some(rf) = r_map.get(lf.name().as_str()) else {
                    return SchemaCompat::Incompatible;
                };
                combined = combined.combine(classify_field_compat(lf, rf, coerce_naive_utc));
            }
            if left.data_type() == right.data_type() && combined == SchemaCompat::Exact {
                SchemaCompat::Exact
            } else if combined == SchemaCompat::Exact {
                SchemaCompat::RepresentationDiff
            } else {
                combined
            }
        }
        (DataType::Map(l_entry, _), DataType::Map(r_entry, _)) => {
            if let (DataType::Struct(lf), DataType::Struct(rf)) =
                (l_entry.data_type(), r_entry.data_type())
                && lf.len() == 2
                && rf.len() == 2
            {
                let k_compat = classify_field_compat(&lf[0], &rf[0], coerce_naive_utc);
                let v_compat = classify_field_compat(&lf[1], &rf[1], coerce_naive_utc);
                let combined = k_compat.combine(v_compat);
                if left.data_type() == right.data_type() && combined == SchemaCompat::Exact {
                    SchemaCompat::Exact
                } else if combined == SchemaCompat::Exact {
                    SchemaCompat::RepresentationDiff
                } else {
                    combined
                }
            } else {
                SchemaCompat::Incompatible
            }
        }
        _ => classify_compat(left.data_type(), right.data_type(), coerce_naive_utc),
    }
}

/// Classify compatibility between two Arrow data types.
#[must_use]
pub fn classify_compat(
    left_dt: &DataType,
    right_dt: &DataType,
    coerce_naive_utc: bool,
) -> SchemaCompat {
    if left_dt == right_dt {
        return SchemaCompat::Exact;
    }

    let l_unwrapped = unwrap_encoding(left_dt);
    let r_unwrapped = unwrap_encoding(right_dt);
    if l_unwrapped == r_unwrapped {
        return SchemaCompat::RepresentationDiff;
    }

    // Handle recursive Arrow nested containers directly so exact inner matches stay RepresentationDiff.
    match (l_unwrapped, r_unwrapped) {
        (
            DataType::List(lf)
            | DataType::LargeList(lf)
            | DataType::ListView(lf)
            | DataType::LargeListView(lf)
            | DataType::FixedSizeList(lf, _),
            DataType::List(rf)
            | DataType::LargeList(rf)
            | DataType::ListView(rf)
            | DataType::LargeListView(rf)
            | DataType::FixedSizeList(rf, _),
        ) => {
            let inner = classify_compat(lf.data_type(), rf.data_type(), coerce_naive_utc);
            return if inner == SchemaCompat::Exact {
                SchemaCompat::RepresentationDiff
            } else {
                inner
            };
        }
        (DataType::Struct(l_fields), DataType::Struct(r_fields)) => {
            if l_fields.len() != r_fields.len() {
                return SchemaCompat::Incompatible;
            }
            let r_map: HashMap<&str, &Field> = r_fields
                .iter()
                .map(|f| (f.name().as_str(), f.as_ref()))
                .collect();
            let mut combined = SchemaCompat::Exact;
            for lf in l_fields {
                let Some(rf) = r_map.get(lf.name().as_str()) else {
                    return SchemaCompat::Incompatible;
                };
                combined = combined.combine(classify_compat(
                    lf.data_type(),
                    rf.data_type(),
                    coerce_naive_utc,
                ));
            }
            return if combined == SchemaCompat::Exact {
                SchemaCompat::RepresentationDiff
            } else {
                combined
            };
        }
        (DataType::Map(l_entry, _), DataType::Map(r_entry, _)) => {
            if let (DataType::Struct(lf), DataType::Struct(rf)) =
                (l_entry.data_type(), r_entry.data_type())
                && lf.len() == 2
                && rf.len() == 2
            {
                let k_compat =
                    classify_compat(lf[0].data_type(), rf[0].data_type(), coerce_naive_utc);
                let v_compat =
                    classify_compat(lf[1].data_type(), rf[1].data_type(), coerce_naive_utc);
                let combined = k_compat.combine(v_compat);
                return if combined == SchemaCompat::Exact {
                    SchemaCompat::RepresentationDiff
                } else {
                    combined
                };
            }
            return SchemaCompat::Incompatible;
        }
        _ => {}
    }

    let l_log = LogicalType::from_arrow(l_unwrapped);
    let r_log = LogicalType::from_arrow(r_unwrapped);

    match (&l_log, &r_log) {
        (LogicalType::Null, LogicalType::Null)
        | (LogicalType::Bool, LogicalType::Bool)
        | (LogicalType::String, LogicalType::String)
        | (LogicalType::Binary, LogicalType::Binary)
        | (LogicalType::Date, LogicalType::Date)
        | (LogicalType::Time, LogicalType::Time)
        | (LogicalType::Duration, LogicalType::Duration)
        | (LogicalType::Interval, LogicalType::Interval)
        | (LogicalType::Decimal, LogicalType::Decimal)
        | (LogicalType::Variant, LogicalType::Variant) => SchemaCompat::RepresentationDiff,

        (LogicalType::Null, other) | (other, LogicalType::Null)
            if !matches!(other, LogicalType::Null | LogicalType::Unsupported(_)) =>
        {
            SchemaCompat::Widening
        }

        (
            LogicalType::Float32 | LogicalType::Float64,
            LogicalType::Float32 | LogicalType::Float64,
        ) => match (float_bitwidth(l_unwrapped), float_bitwidth(r_unwrapped)) {
            // Lossless float widening (Float16 -> Float32 -> Float64) promotes identically to f64.
            (Some(lw), Some(rw)) if lw <= rw => SchemaCompat::RepresentationDiff,
            _ => SchemaCompat::LossyNumeric,
        },

        (LogicalType::Int, LogicalType::Int) => {
            if int_bitwidth_and_signed(l_unwrapped) == int_bitwidth_and_signed(r_unwrapped) {
                SchemaCompat::RepresentationDiff
            } else {
                SchemaCompat::Widening
            }
        }

        // Lossy numeric combinations
        (LogicalType::Decimal, LogicalType::Float32 | LogicalType::Float64)
        | (LogicalType::Float32 | LogicalType::Float64, LogicalType::Decimal)
        | (LogicalType::Int, LogicalType::Float32 | LogicalType::Float64)
        | (LogicalType::Float32 | LogicalType::Float64, LogicalType::Int) => {
            SchemaCompat::LossyNumeric
        }

        (LogicalType::Int, LogicalType::Decimal) | (LogicalType::Decimal, LogicalType::Int) => {
            SchemaCompat::LossyNumeric
        }

        (LogicalType::Timestamp(ltz), LogicalType::Timestamp(rtz)) => {
            if ltz == rtz || coerce_naive_utc {
                SchemaCompat::RepresentationDiff
            } else {
                SchemaCompat::TimezoneMismatch
            }
        }

        _ => SchemaCompat::Incompatible,
    }
}

struct MatchedPair {
    canonical_name: String,
    left_idx: usize,
    left_name: String,
    left_type: DataType,
    right_idx: usize,
    right_name: String,
    right_type: DataType,
    compat: SchemaCompat,
}

struct SchemaMatchResult<'a> {
    left_active: Vec<(usize, &'a Field)>,
    matched_left: HashSet<usize>,
    matched_pairs: Vec<MatchedPair>,
    right_only: Vec<(String, usize, String)>,
}

fn match_schema_columns<'a>(
    left: &'a Schema,
    right: &'a Schema,
    opts: &SchemaAlignOptions,
) -> SchemaMatchResult<'a> {
    let ignored: HashSet<&str> = opts.ignore_columns.iter().map(String::as_str).collect();

    let mut left_by_id: HashMap<&str, (usize, &Field)> = HashMap::new();
    let mut left_by_name: HashMap<&str, (usize, &Field)> = HashMap::new();
    let mut left_active: Vec<(usize, &Field)> = Vec::new();

    for (idx, field) in left.fields().iter().enumerate() {
        let name = field.name().as_str();
        if ignored.contains(name) {
            continue;
        }
        left_active.push((idx, field.as_ref()));
        left_by_name.insert(name, (idx, field.as_ref()));
        if let Some(fid) = parquet_field_id(field) {
            left_by_id.insert(fid, (idx, field.as_ref()));
        }
    }

    let mut right_active: Vec<(usize, &Field, &str, &str)> = Vec::new();
    for (r_idx, r_field) in right.fields().iter().enumerate() {
        let raw_name = r_field.name().as_str();
        let mapped_name = opts.renames.get(raw_name).map_or(raw_name, String::as_str);
        if ignored.contains(raw_name) || ignored.contains(mapped_name) {
            continue;
        }
        right_active.push((r_idx, r_field.as_ref(), raw_name, mapped_name));
    }

    let mut matched_left: HashSet<usize> = HashSet::new();
    let mut matched_right: HashSet<usize> = HashSet::new();
    let mut matched_pairs: Vec<MatchedPair> = Vec::new();
    let mut right_only: Vec<(String, usize, String)> = Vec::new();

    // Phase 1: Explicit `--rename` overrides take precedence over `PARQUET:field_id`.
    for &(r_idx, r_field, raw_name, mapped_name) in &right_active {
        if !opts.renames.contains_key(raw_name) {
            continue;
        }
        if let Some(&(l_idx, l_field)) = left_by_name.get(mapped_name)
            && !matched_left.contains(&l_idx)
        {
            matched_left.insert(l_idx);
            matched_right.insert(r_idx);
            let compat = classify_field_compat(l_field, r_field, opts.coerce_naive_utc);
            matched_pairs.push(MatchedPair {
                canonical_name: l_field.name().clone(),
                left_idx: l_idx,
                left_name: l_field.name().clone(),
                left_type: l_field.data_type().clone(),
                right_idx: r_idx,
                right_name: r_field.name().clone(),
                right_type: r_field.data_type().clone(),
                compat,
            });
        }
    }

    // Phase 2: `PARQUET:field_id` matching for remaining unmatched right fields, reserving
    // both `l_idx` and `r_idx` before name fallback so freed-name reuse cannot steal matches.
    for &(r_idx, r_field, raw_name, _mapped_name) in &right_active {
        if matched_right.contains(&r_idx) || opts.renames.contains_key(raw_name) {
            continue;
        }
        if let Some(fid) = parquet_field_id(r_field)
            && let Some(&(l_idx, l_field)) = left_by_id.get(fid)
            && !matched_left.contains(&l_idx)
        {
            matched_left.insert(l_idx);
            matched_right.insert(r_idx);
            let compat = classify_field_compat(l_field, r_field, opts.coerce_naive_utc);
            matched_pairs.push(MatchedPair {
                canonical_name: l_field.name().clone(),
                left_idx: l_idx,
                left_name: l_field.name().clone(),
                left_type: l_field.data_type().clone(),
                right_idx: r_idx,
                right_name: r_field.name().clone(),
                right_type: r_field.data_type().clone(),
                compat,
            });
        }
    }

    // Phase 3: Exact name matching for remaining unmatched right fields.
    for &(r_idx, r_field, _raw_name, mapped_name) in &right_active {
        if matched_right.contains(&r_idx) {
            continue;
        }
        if let Some(&(l_idx, l_field)) = left_by_name.get(mapped_name)
            && !matched_left.contains(&l_idx)
        {
            matched_left.insert(l_idx);
            matched_right.insert(r_idx);
            let compat = classify_field_compat(l_field, r_field, opts.coerce_naive_utc);
            matched_pairs.push(MatchedPair {
                canonical_name: l_field.name().clone(),
                left_idx: l_idx,
                left_name: l_field.name().clone(),
                left_type: l_field.data_type().clone(),
                right_idx: r_idx,
                right_name: r_field.name().clone(),
                right_type: r_field.data_type().clone(),
                compat,
            });
        } else {
            right_only.push((mapped_name.to_owned(), r_idx, r_field.name().clone()));
        }
    }

    // Disambiguate `canonical_name` collisions when a renamed pair's left name is reused by an added column.
    let right_only_names: HashSet<String> = right_only.iter().map(|(c, _, _)| c.clone()).collect();
    let mut used_names: HashSet<String> = right_only_names.clone();
    for pair in &matched_pairs {
        if !(pair.left_name != pair.right_name && right_only_names.contains(&pair.canonical_name)) {
            used_names.insert(pair.canonical_name.clone());
        }
    }
    for pair in &mut matched_pairs {
        if pair.left_name != pair.right_name && right_only_names.contains(&pair.canonical_name) {
            let base = format!("{}->{}", pair.left_name, pair.right_name);
            let mut candidate = base.clone();
            let mut suffix = 2usize;
            while used_names.contains(&candidate) || left_by_name.contains_key(candidate.as_str()) {
                candidate = format!("{base}#{suffix}");
                suffix += 1;
            }
            used_names.insert(candidate.clone());
            pair.canonical_name = candidate;
        }
    }

    SchemaMatchResult {
        left_active,
        matched_left,
        matched_pairs,
        right_only,
    }
}

/// Validate that explicit `--rename` rules do not collide with each other or existing right columns.
pub fn validate_renames(right: &Schema, opts: &SchemaAlignOptions) -> Result<()> {
    if opts.renames.is_empty() {
        return Ok(());
    }
    let ignored: HashSet<&str> = opts.ignore_columns.iter().map(String::as_str).collect();

    let mut dst_sources: HashMap<&str, &str> = HashMap::new();
    for (src, dst) in &opts.renames {
        if ignored.contains(src.as_str()) || ignored.contains(dst.as_str()) {
            continue;
        }
        if let Some(prev_src) = dst_sources.insert(dst.as_str(), src.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "colliding --rename target `{dst}`: both `{prev_src}` and `{src}` map to `{dst}`"
            )));
        }
    }

    let mut seen_effective: HashMap<&str, (&str, bool)> = HashMap::new();
    for field in right.fields() {
        let raw_name = field.name().as_str();
        let mapped_name = opts.renames.get(raw_name).map_or(raw_name, String::as_str);
        if ignored.contains(raw_name) || ignored.contains(mapped_name) {
            continue;
        }
        let is_renamed = opts.renames.contains_key(raw_name);
        if let Some((prev_raw, prev_renamed)) =
            seen_effective.insert(mapped_name, (raw_name, is_renamed))
            && (is_renamed || prev_renamed)
        {
            return Err(LakeDiffError::InvalidContract(format!(
                "colliding --rename target `{mapped_name}`: right columns `{prev_raw}` and `{raw_name}` map to the same canonical name"
            )));
        }
    }

    Ok(())
}

/// Validate that every key column is unique, unignored, and present on both sides in the aligned schema.
pub fn validate_aligned_keys(
    left: &Schema,
    right: &Schema,
    key_columns: &[String],
    opts: &SchemaAlignOptions,
) -> Result<()> {
    if key_columns.is_empty() {
        return Err(LakeDiffError::InvalidContract(
            "key_columns cannot be empty".to_owned(),
        ));
    }

    let ignored: HashSet<&str> = opts.ignore_columns.iter().map(String::as_str).collect();
    let mut key_set: HashSet<&str> = HashSet::with_capacity(key_columns.len());
    for key in key_columns {
        if !key_set.insert(key.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "duplicate key column `{key}`"
            )));
        }
        if ignored.contains(key.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "key column `{key}` cannot be ignored"
            )));
        }
    }

    let matched = match_schema_columns(left, right, opts);
    for key in key_columns {
        let found = matched
            .matched_pairs
            .iter()
            .any(|p| p.left_name == *key || p.canonical_name == *key);
        if !found {
            return Err(LakeDiffError::SchemaIncompatible(format!(
                "key column `{key}` is missing from left or right schema"
            )));
        }
    }
    Ok(())
}

/// Compare two Arrow schemas and produce a deterministic [`SchemaDiff`].
#[must_use]
pub fn diff_schemas(left: &Schema, right: &Schema, opts: &SchemaAlignOptions) -> SchemaDiff {
    let matched = match_schema_columns(left, right, opts);
    let mut added: Vec<String> = matched
        .right_only
        .into_iter()
        .map(|(canon, _, _)| canon)
        .collect();
    let mut shared_columns: Vec<String> = Vec::with_capacity(matched.matched_pairs.len());
    let mut changed: Vec<ColumnTypeChange> = Vec::new();

    for pair in matched.matched_pairs {
        shared_columns.push(pair.canonical_name.clone());
        if pair.compat != SchemaCompat::Exact {
            changed.push(ColumnTypeChange {
                name: pair.canonical_name,
                left_type: format!("{:?}", pair.left_type),
                right_type: format!("{:?}", pair.right_type),
                compat: pair.compat,
            });
        }
    }

    let mut removed: Vec<String> = matched
        .left_active
        .into_iter()
        .filter(|(idx, _)| !matched.matched_left.contains(idx))
        .map(|(_, f)| f.name().clone())
        .collect();

    added.sort();
    removed.sort();
    shared_columns.sort();
    changed.sort_by(|a, b| a.name.cmp(&b.name));

    SchemaDiff {
        added,
        removed,
        changed,
        shared_columns,
    }
}

/// Matched column name mapping between left and right schemas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedColumnNames {
    pub canonical_name: String,
    pub left_name: String,
    pub right_name: String,
}

/// Resolve matched shared column names (`canonical_name`, `left_name`, `right_name`) using the
/// same 3-phase alignment (`--rename`, `PARQUET:field_id`, name) and collision disambiguation as
/// [`diff_schemas`].
#[must_use]
pub fn match_shared_column_names(
    left: &Schema,
    right: &Schema,
    opts: &SchemaAlignOptions,
) -> Vec<SharedColumnNames> {
    let matched = match_schema_columns(left, right, opts);
    let mut shared: Vec<SharedColumnNames> = matched
        .matched_pairs
        .into_iter()
        .map(|p| SharedColumnNames {
            canonical_name: p.canonical_name,
            left_name: p.left_name,
            right_name: p.right_name,
        })
        .collect();
    shared.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));
    shared
}

/// How one side of an aligned column obtains its values during hashing.
#[derive(Debug, Clone, PartialEq)]
pub enum ColumnAlignSource {
    Present {
        field_index: usize,
        field_name: String,
    },
    Default(DefaultScalar),
}

/// Alignment entry for one canonical column across left and right schemas.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignedColumn {
    pub canonical_name: String,
    pub is_key: bool,
    pub left: ColumnAlignSource,
    pub right: ColumnAlignSource,
    pub compat: Option<SchemaCompat>,
}

/// Complete schema alignment plan for Tier 2 PK/value hashing across two snapshots.
#[derive(Debug, Clone, PartialEq)]
pub struct SchemaAlignmentPlan {
    pub diff: SchemaDiff,
    pub key_columns: Vec<AlignedColumn>,
    pub value_columns: Vec<AlignedColumn>,
}

impl SchemaAlignmentPlan {
    /// Resolve key-column hash specifications against a left [`RecordBatch`] schema.
    pub fn left_key_specs<'a>(&'a self, batch_schema: &Schema) -> Result<Vec<ColumnHashSpec<'a>>> {
        resolve_specs(&self.key_columns, batch_schema, true, true)
    }

    /// Resolve key-column hash specifications against a right [`RecordBatch`] schema.
    pub fn right_key_specs<'a>(&'a self, batch_schema: &Schema) -> Result<Vec<ColumnHashSpec<'a>>> {
        resolve_specs(&self.key_columns, batch_schema, false, true)
    }

    /// Resolve value-column hash specifications against a left [`RecordBatch`] schema.
    pub fn left_value_specs<'a>(
        &'a self,
        batch_schema: &Schema,
    ) -> Result<Vec<ColumnHashSpec<'a>>> {
        resolve_specs(&self.value_columns, batch_schema, true, false)
    }

    /// Resolve value-column hash specifications against a right [`RecordBatch`] schema.
    pub fn right_value_specs<'a>(
        &'a self,
        batch_schema: &Schema,
    ) -> Result<Vec<ColumnHashSpec<'a>>> {
        resolve_specs(&self.value_columns, batch_schema, false, false)
    }
}

fn resolve_specs<'a>(
    cols: &'a [AlignedColumn],
    batch_schema: &Schema,
    use_left: bool,
    is_key: bool,
) -> Result<Vec<ColumnHashSpec<'a>>> {
    let mut specs = Vec::with_capacity(cols.len());
    for col in cols {
        let src = if use_left { &col.left } else { &col.right };
        let input = match src {
            ColumnAlignSource::Present { field_name, .. } => {
                match batch_schema.index_of(field_name) {
                    Ok(idx) => ColumnInput::BatchCol(idx),
                    Err(_) if !is_key => ColumnInput::Default(&DefaultScalar::Null),
                    Err(_) => {
                        return Err(LakeDiffError::SchemaIncompatible(format!(
                            "expected column `{field_name}` (canonical `{}`) missing from batch schema",
                            col.canonical_name
                        )));
                    }
                }
            }
            ColumnAlignSource::Default(scalar) => ColumnInput::Default(scalar),
        };
        specs.push(ColumnHashSpec {
            canonical_name: &col.canonical_name,
            input,
        });
    }
    Ok(specs)
}

/// Build a [`SchemaAlignmentPlan`] validating key columns and mapping evolved columns to defaults.
pub fn align_schemas(
    left: &Schema,
    right: &Schema,
    key_columns: &[String],
    opts: &SchemaAlignOptions,
    left_defaults: &BTreeMap<String, DefaultScalar>,
    right_defaults: &BTreeMap<String, DefaultScalar>,
) -> Result<SchemaAlignmentPlan> {
    if key_columns.is_empty() {
        return Err(LakeDiffError::InvalidContract(
            "key_columns cannot be empty".to_owned(),
        ));
    }

    let ignored: HashSet<&str> = opts.ignore_columns.iter().map(String::as_str).collect();
    let mut key_set: HashSet<&str> = HashSet::with_capacity(key_columns.len());
    for key in key_columns {
        if !key_set.insert(key.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "duplicate key column `{key}`"
            )));
        }
        if ignored.contains(key.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "key column `{key}` cannot be ignored"
            )));
        }
    }

    validate_renames(right, opts)?;

    let diff = diff_schemas(left, right, opts);
    if diff.is_breaking(opts.mode) {
        return Err(LakeDiffError::SchemaIncompatible(format!(
            "schemas are incompatible under {:?} mode (added: {:?}, removed: {:?})",
            opts.mode, diff.added, diff.removed
        )));
    }

    let matched = match_schema_columns(left, right, opts);
    let mut remaining_pairs = matched.matched_pairs;

    let mut aligned_keys = Vec::with_capacity(key_columns.len());
    for key in key_columns {
        let Some(pos) = remaining_pairs
            .iter()
            .position(|p| p.canonical_name == *key || p.left_name == *key)
        else {
            return Err(LakeDiffError::SchemaIncompatible(format!(
                "key column `{key}` is missing from left or right schema"
            )));
        };
        let pair = remaining_pairs.remove(pos);
        if !matches!(
            pair.compat,
            SchemaCompat::Exact | SchemaCompat::RepresentationDiff | SchemaCompat::Widening
        ) {
            return Err(LakeDiffError::SchemaIncompatible(format!(
                "key column `{key}` has incompatible type evolution: {:?}",
                pair.compat
            )));
        }
        aligned_keys.push(AlignedColumn {
            canonical_name: pair.canonical_name,
            is_key: true,
            left: ColumnAlignSource::Present {
                field_index: pair.left_idx,
                field_name: pair.left_name,
            },
            right: ColumnAlignSource::Present {
                field_index: pair.right_idx,
                field_name: pair.right_name,
            },
            compat: Some(pair.compat),
        });
    }

    let mut aligned_values: Vec<AlignedColumn> = remaining_pairs
        .into_iter()
        .map(|pair| AlignedColumn {
            canonical_name: pair.canonical_name,
            is_key: false,
            left: ColumnAlignSource::Present {
                field_index: pair.left_idx,
                field_name: pair.left_name,
            },
            right: ColumnAlignSource::Present {
                field_index: pair.right_idx,
                field_name: pair.right_name,
            },
            compat: Some(pair.compat),
        })
        .collect();

    if opts.mode == SchemaMode::Evolve {
        for (canonical_name, r_idx, r_name) in matched.right_only {
            let def = left_defaults
                .get(&r_name)
                .or_else(|| left_defaults.get(&canonical_name))
                .cloned()
                .unwrap_or(DefaultScalar::Null);
            aligned_values.push(AlignedColumn {
                canonical_name,
                is_key: false,
                left: ColumnAlignSource::Default(def),
                right: ColumnAlignSource::Present {
                    field_index: r_idx,
                    field_name: r_name,
                },
                compat: None,
            });
        }

        for (l_idx, l_field) in matched.left_active {
            if matched.matched_left.contains(&l_idx) {
                continue;
            }
            let canonical_name = l_field.name().clone();
            let def = right_defaults
                .get(&canonical_name)
                .cloned()
                .unwrap_or(DefaultScalar::Null);
            aligned_values.push(AlignedColumn {
                canonical_name,
                is_key: false,
                left: ColumnAlignSource::Present {
                    field_index: l_idx,
                    field_name: l_field.name().clone(),
                },
                right: ColumnAlignSource::Default(def),
                compat: None,
            });
        }
    }

    aligned_values.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));

    Ok(SchemaAlignmentPlan {
        diff,
        key_columns: aligned_keys,
        value_columns: aligned_values,
    })
}

/// Build a [`SchemaAlignmentPlan`] for `--keyless` multiset diffs without key-column order sensitivity.
pub fn align_schemas_keyless(
    left: &Schema,
    right: &Schema,
    opts: &SchemaAlignOptions,
    left_defaults: &BTreeMap<String, DefaultScalar>,
    right_defaults: &BTreeMap<String, DefaultScalar>,
) -> Result<SchemaAlignmentPlan> {
    validate_renames(right, opts)?;

    let diff = diff_schemas(left, right, opts);
    if diff.is_breaking(opts.mode) {
        return Err(LakeDiffError::SchemaIncompatible(format!(
            "schemas are incompatible under {:?} mode (added: {:?}, removed: {:?})",
            opts.mode, diff.added, diff.removed
        )));
    }

    let matched = match_schema_columns(left, right, opts);
    let mut key_columns: Vec<AlignedColumn> = matched
        .matched_pairs
        .into_iter()
        .map(|pair| AlignedColumn {
            canonical_name: pair.canonical_name,
            is_key: true,
            left: ColumnAlignSource::Present {
                field_index: pair.left_idx,
                field_name: pair.left_name,
            },
            right: ColumnAlignSource::Present {
                field_index: pair.right_idx,
                field_name: pair.right_name,
            },
            compat: Some(pair.compat),
        })
        .collect();

    if opts.mode == SchemaMode::Evolve {
        for (canonical_name, r_idx, r_name) in matched.right_only {
            let def = left_defaults
                .get(&r_name)
                .or_else(|| left_defaults.get(&canonical_name))
                .cloned()
                .unwrap_or(DefaultScalar::Null);
            key_columns.push(AlignedColumn {
                canonical_name,
                is_key: true,
                left: ColumnAlignSource::Default(def),
                right: ColumnAlignSource::Present {
                    field_index: r_idx,
                    field_name: r_name,
                },
                compat: None,
            });
        }

        for (l_idx, l_field) in matched.left_active {
            if matched.matched_left.contains(&l_idx) {
                continue;
            }
            let canonical_name = l_field.name().clone();
            let def = right_defaults
                .get(&canonical_name)
                .cloned()
                .unwrap_or(DefaultScalar::Null);
            key_columns.push(AlignedColumn {
                canonical_name,
                is_key: true,
                left: ColumnAlignSource::Present {
                    field_index: l_idx,
                    field_name: l_field.name().clone(),
                },
                right: ColumnAlignSource::Default(def),
                compat: None,
            });
        }
    }

    if key_columns.is_empty() {
        return Err(LakeDiffError::SchemaIncompatible(
            "no shared columns available for --keyless diff".to_owned(),
        ));
    }

    key_columns.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));

    Ok(SchemaAlignmentPlan {
        diff,
        key_columns,
        value_columns: Vec::new(),
    })
}

fn feed_str(hasher: &mut Xxh3_128, s: &str) {
    hasher.write(&(s.len() as u64).to_le_bytes());
    hasher.write(s.as_bytes());
}

fn feed_logical_type(hasher: &mut Xxh3_128, lt: &LogicalType) {
    match lt {
        LogicalType::Null => hasher.write(&[1]),
        LogicalType::Bool => hasher.write(&[2]),
        LogicalType::Int => hasher.write(&[3]),
        LogicalType::Float32 => hasher.write(&[4]),
        LogicalType::Float64 => hasher.write(&[5]),
        LogicalType::Decimal => hasher.write(&[6]),
        LogicalType::String => hasher.write(&[7]),
        LogicalType::Binary => hasher.write(&[8]),
        LogicalType::Date => hasher.write(&[9]),
        LogicalType::Timestamp(kind) => {
            hasher.write(&[10]);
            hasher.write(&[match kind {
                TzKind::UtcInstant => 1,
                TzKind::LocalNaive => 2,
            }]);
        }
        LogicalType::List(inner) => {
            hasher.write(&[11]);
            feed_logical_type(hasher, inner);
        }
        LogicalType::Struct(fields) => {
            hasher.write(&[12]);
            let mut sorted: Vec<(&str, &LogicalType)> =
                fields.iter().map(|(n, t)| (n.as_str(), t)).collect();
            sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));
            hasher.write(&(sorted.len() as u64).to_le_bytes());
            for (name, ft) in sorted {
                feed_str(hasher, name);
                feed_logical_type(hasher, ft);
            }
        }
        LogicalType::Map(k, v) => {
            hasher.write(&[13]);
            feed_logical_type(hasher, k);
            feed_logical_type(hasher, v);
        }
        LogicalType::Unsupported(desc) => {
            hasher.write(&[14]);
            feed_str(hasher, desc);
        }
        LogicalType::Time => hasher.write(&[15]),
        LogicalType::Duration => hasher.write(&[16]),
        LogicalType::Interval => hasher.write(&[17]),
        LogicalType::Variant => hasher.write(&[18]),
    }
}

/// Compute a deterministic 128-bit canonical schema fingerprint for `.snap` headers.
///
/// Invariant to physical column order and physical Arrow representations (`Utf8` vs `Utf8View`).
#[must_use]
pub fn schema_fingerprint(
    schema: &Schema,
    ignore_columns: &[String],
    renames: &BTreeMap<String, String>,
) -> u128 {
    let ignored: HashSet<&str> = ignore_columns.iter().map(String::as_str).collect();
    let mut cols: Vec<(&str, LogicalType)> = Vec::new();
    for field in schema.fields() {
        let raw_name = field.name().as_str();
        let canonical = renames.get(raw_name).map_or(raw_name, String::as_str);
        if ignored.contains(raw_name) || ignored.contains(canonical) {
            continue;
        }
        cols.push((canonical, LogicalType::from_arrow(field.data_type())));
    }
    cols.sort_unstable_by(|a, b| a.0.cmp(b.0));

    let mut hasher = Xxh3_128::with_seed(SCHEMA_FINGERPRINT_SEED);
    hasher.write(&(cols.len() as u64).to_le_bytes());
    for (name, lt) in &cols {
        feed_str(&mut hasher, name);
        feed_logical_type(&mut hasher, lt);
    }
    hasher.finish_128()
}

/// Compute a deterministic 128-bit key-set fingerprint for `.snap` headers.
#[must_use]
pub fn key_fingerprint(key_columns: &[String]) -> u128 {
    let mut keys: Vec<&str> = key_columns.iter().map(String::as_str).collect();
    keys.sort_unstable();
    let mut hasher = Xxh3_128::with_seed(KEY_FINGERPRINT_SEED);
    hasher.write(&(keys.len() as u64).to_le_bytes());
    for key in keys {
        feed_str(&mut hasher, key);
    }
    hasher.finish_128()
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;
    use arrow_schema::{IntervalUnit, TimeUnit};

    #[test]
    fn lossy_numeric_flags_decimal_and_narrowing_float_pairs() {
        let left = Schema::new(vec![
            Field::new("dec_to_f64", DataType::Decimal128(18, 2), true),
            Field::new("f32_to_f64", DataType::Float32, true),
            Field::new("f16_to_f32", DataType::Float16, true),
            Field::new("f16_to_f64", DataType::Float16, true),
            Field::new("f64_to_f32", DataType::Float64, true),
            Field::new("f32_to_f16", DataType::Float32, true),
            Field::new("str_view", DataType::Utf8, true),
        ]);
        let right = Schema::new(vec![
            Field::new("dec_to_f64", DataType::Float64, true),
            Field::new("f32_to_f64", DataType::Float64, true),
            Field::new("f16_to_f32", DataType::Float32, true),
            Field::new("f16_to_f64", DataType::Float64, true),
            Field::new("f64_to_f32", DataType::Float32, true),
            Field::new("f32_to_f16", DataType::Float16, true),
            Field::new("str_view", DataType::Utf8View, true),
        ]);

        let diff = diff_schemas(&left, &right, &SchemaAlignOptions::default());
        assert!(diff.has_lossy_or_tz_warnings());
        assert!(!diff.is_breaking(SchemaMode::Evolve));
        assert!(diff.is_breaking(SchemaMode::Strict));

        let by_name: HashMap<&str, SchemaCompat> = diff
            .changed
            .iter()
            .map(|c| (c.name.as_str(), c.compat))
            .collect();
        assert_eq!(by_name["dec_to_f64"], SchemaCompat::LossyNumeric);
        assert_eq!(by_name["f32_to_f64"], SchemaCompat::RepresentationDiff);
        assert_eq!(by_name["f16_to_f32"], SchemaCompat::RepresentationDiff);
        assert_eq!(by_name["f16_to_f64"], SchemaCompat::RepresentationDiff);
        assert_eq!(by_name["f64_to_f32"], SchemaCompat::LossyNumeric);
        assert_eq!(by_name["f32_to_f16"], SchemaCompat::LossyNumeric);
        assert_eq!(by_name["str_view"], SchemaCompat::RepresentationDiff);
    }

    #[test]
    fn timezone_mismatch_and_coercion() {
        let left = Schema::new(vec![Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            true,
        )]);
        let right = Schema::new(vec![Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Millisecond, None),
            true,
        )]);

        let diff = diff_schemas(&left, &right, &SchemaAlignOptions::default());
        assert!(diff.has_lossy_or_tz_warnings());
        assert_eq!(diff.changed[0].compat, SchemaCompat::TimezoneMismatch);

        let coerced = diff_schemas(
            &left,
            &right,
            &SchemaAlignOptions {
                coerce_naive_utc: true,
                ..Default::default()
            },
        );
        assert!(!coerced.has_lossy_or_tz_warnings());
        assert_eq!(coerced.changed[0].compat, SchemaCompat::RepresentationDiff);
    }

    #[test]
    fn matches_by_parquet_field_id_and_renames() {
        let mut l_meta = HashMap::new();
        l_meta.insert(PARQUET_FIELD_ID_KEY.to_owned(), "42".to_owned());
        let mut r_meta = HashMap::new();
        r_meta.insert(PARQUET_FIELD_ID_KEY.to_owned(), "42".to_owned());

        let left = Schema::new(vec![
            Field::new("user_id", DataType::Int64, false).with_metadata(l_meta),
            Field::new("amount", DataType::Int32, true),
        ]);
        let right = Schema::new(vec![
            Field::new("uid_renamed", DataType::Int64, false).with_metadata(r_meta),
            Field::new("amt", DataType::Int64, true),
        ]);

        let mut renames = BTreeMap::new();
        renames.insert("amt".to_owned(), "amount".to_owned());
        let opts = SchemaAlignOptions {
            renames,
            ..Default::default()
        };

        let diff = diff_schemas(&left, &right, &opts);
        assert!(diff.added.is_empty());
        assert!(diff.removed.is_empty());
        assert_eq!(diff.shared_columns, vec!["amount", "user_id"]);
        assert_eq!(diff.changed.len(), 1);
        assert_eq!(diff.changed[0].name, "amount");
        assert_eq!(diff.changed[0].compat, SchemaCompat::Widening);
    }

    #[test]
    fn align_schemas_evolve_intersect_strict_modes() {
        let left = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("removed_col", DataType::Utf8, true),
            Field::new("shared", DataType::Int32, true),
        ]);
        let right = Schema::new(vec![
            Field::new("shared", DataType::Int64, true),
            Field::new("added_col", DataType::Int32, true),
            Field::new("id", DataType::Int64, false),
        ]);

        let mut left_defaults = BTreeMap::new();
        left_defaults.insert("added_col".to_owned(), DefaultScalar::Int(42));
        let right_defaults = BTreeMap::new();

        // Evolve mode injects Default(initial_default | Null)
        let evolve = align_schemas(
            &left,
            &right,
            &["id".to_owned()],
            &SchemaAlignOptions::default(),
            &left_defaults,
            &right_defaults,
        )
        .unwrap();
        assert_eq!(evolve.key_columns.len(), 1);
        assert_eq!(evolve.key_columns[0].canonical_name, "id");
        assert_eq!(evolve.value_columns.len(), 3);
        assert_eq!(evolve.value_columns[0].canonical_name, "added_col");
        assert_eq!(
            evolve.value_columns[0].left,
            ColumnAlignSource::Default(DefaultScalar::Int(42))
        );
        assert_eq!(evolve.value_columns[1].canonical_name, "removed_col");
        assert_eq!(
            evolve.value_columns[1].right,
            ColumnAlignSource::Default(DefaultScalar::Null)
        );
        assert_eq!(evolve.value_columns[2].canonical_name, "shared");
        assert_eq!(evolve.value_columns[2].compat, Some(SchemaCompat::Widening));

        // Left & right specs resolve against their respective batch schemas
        assert_eq!(evolve.left_key_specs(&left).unwrap().len(), 1);
        assert_eq!(evolve.right_key_specs(&right).unwrap().len(), 1);
        assert_eq!(evolve.left_value_specs(&left).unwrap().len(), 3);
        assert_eq!(evolve.right_value_specs(&right).unwrap().len(), 3);

        // Intersect mode drops non-shared columns
        let intersect = align_schemas(
            &left,
            &right,
            &["id".to_owned()],
            &SchemaAlignOptions {
                mode: SchemaMode::Intersect,
                ..Default::default()
            },
            &left_defaults,
            &right_defaults,
        )
        .unwrap();
        assert_eq!(intersect.value_columns.len(), 1);
        assert_eq!(intersect.value_columns[0].canonical_name, "shared");

        // Strict mode fails on added/removed/widening
        let err = align_schemas(
            &left,
            &right,
            &["id".to_owned()],
            &SchemaAlignOptions {
                mode: SchemaMode::Strict,
                ..Default::default()
            },
            &left_defaults,
            &right_defaults,
        )
        .unwrap_err();
        assert!(matches!(err, LakeDiffError::SchemaIncompatible(_)));
    }

    #[test]
    fn align_schemas_key_validation() {
        let left = Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("lossy_k", DataType::Float64, false),
            Field::new("wide_f32_k", DataType::Float32, false),
            Field::new(
                "tz_k",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("only_left", DataType::Int64, false),
        ]);
        let right = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("lossy_k", DataType::Float32, false),
            Field::new("wide_f32_k", DataType::Float64, false),
            Field::new(
                "tz_k",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
        ]);
        let empty = BTreeMap::new();

        // Empty keys -> InvalidContract
        assert!(matches!(
            align_schemas(
                &left,
                &right,
                &[],
                &SchemaAlignOptions::default(),
                &empty,
                &empty
            )
            .unwrap_err(),
            LakeDiffError::InvalidContract(_)
        ));

        // Ignored key -> InvalidContract
        assert!(matches!(
            align_schemas(
                &left,
                &right,
                &["id".to_owned()],
                &SchemaAlignOptions {
                    ignore_columns: vec!["id".to_owned()],
                    ..Default::default()
                },
                &empty,
                &empty,
            )
            .unwrap_err(),
            LakeDiffError::InvalidContract(_)
        ));

        // Missing key -> SchemaIncompatible
        assert!(matches!(
            align_schemas(
                &left,
                &right,
                &["only_left".to_owned()],
                &SchemaAlignOptions::default(),
                &empty,
                &empty,
            )
            .unwrap_err(),
            LakeDiffError::SchemaIncompatible(_)
        ));

        // LossyNumeric key -> SchemaIncompatible
        assert!(matches!(
            align_schemas(
                &left,
                &right,
                &["lossy_k".to_owned()],
                &SchemaAlignOptions::default(),
                &empty,
                &empty,
            )
            .unwrap_err(),
            LakeDiffError::SchemaIncompatible(_)
        ));

        // TimezoneMismatch key -> SchemaIncompatible
        assert!(matches!(
            align_schemas(
                &left,
                &right,
                &["tz_k".to_owned()],
                &SchemaAlignOptions::default(),
                &empty,
                &empty,
            )
            .unwrap_err(),
            LakeDiffError::SchemaIncompatible(_)
        ));

        // Widening int key -> allowed
        let plan = align_schemas(
            &left,
            &right,
            &["id".to_owned()],
            &SchemaAlignOptions::default(),
            &empty,
            &empty,
        )
        .unwrap();
        assert_eq!(plan.key_columns[0].compat, Some(SchemaCompat::Widening));

        // Lossless float widening key (Float32 -> Float64) -> allowed
        let f_plan = align_schemas(
            &left,
            &right,
            &["wide_f32_k".to_owned()],
            &SchemaAlignOptions::default(),
            &empty,
            &empty,
        )
        .unwrap();
        assert_eq!(
            f_plan.key_columns[0].compat,
            Some(SchemaCompat::RepresentationDiff)
        );
    }

    fn field_with_id(name: &str, dt: DataType, fid: &str) -> Field {
        let mut meta = HashMap::new();
        meta.insert(PARQUET_FIELD_ID_KEY.to_owned(), fid.to_owned());
        Field::new(name, dt, true).with_metadata(meta)
    }

    #[test]
    fn two_phase_matching_prevents_freed_name_theft_and_disambiguates_collisions() {
        let left = Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("name", DataType::Utf8, "2"),
        ]);
        // Order A: `old_name(fid=2)` before `name(fid=3)`
        let right_a = Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("old_name", DataType::Utf8, "2"),
            field_with_id("name", DataType::Utf8, "3"),
        ]);
        // Order B: `name(fid=3)` before `old_name(fid=2)` (previously stole `name(fid=2)`!)
        let right_b = Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("name", DataType::Utf8, "3"),
            field_with_id("old_name", DataType::Utf8, "2"),
        ]);

        let mut left_defaults = BTreeMap::new();
        left_defaults.insert("name".to_owned(), DefaultScalar::String("fresh".to_owned()));

        for right in [&right_a, &right_b] {
            let diff = diff_schemas(&left, right, &SchemaAlignOptions::default());
            assert_eq!(diff.added, vec!["name"]);
            assert!(diff.removed.is_empty());
            assert_eq!(diff.shared_columns, vec!["id", "name->old_name"]);

            let plan = align_schemas(
                &left,
                right,
                &["id".to_owned()],
                &SchemaAlignOptions::default(),
                &left_defaults,
                &BTreeMap::new(),
            )
            .unwrap();
            assert_eq!(plan.value_columns.len(), 2);
            assert_eq!(plan.value_columns[0].canonical_name, "name");
            assert_eq!(
                plan.value_columns[0].left,
                ColumnAlignSource::Default(DefaultScalar::String("fresh".to_owned()))
            );
            assert_eq!(
                plan.value_columns[0].right,
                ColumnAlignSource::Present {
                    field_index: if std::ptr::eq(right, &right_a) { 2 } else { 1 },
                    field_name: "name".to_owned(),
                }
            );
            assert_eq!(plan.value_columns[1].canonical_name, "name->old_name");
            assert_eq!(
                plan.value_columns[1].left,
                ColumnAlignSource::Present {
                    field_index: 1,
                    field_name: "name".to_owned(),
                }
            );
            assert_eq!(
                plan.value_columns[1].right,
                ColumnAlignSource::Present {
                    field_index: if std::ptr::eq(right, &right_a) { 1 } else { 2 },
                    field_name: "old_name".to_owned(),
                }
            );
        }
    }

    #[test]
    fn explicit_rename_precedence_over_field_id_and_collision_rejection() {
        let left = Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("a", DataType::Int64, "2"),
            field_with_id("b", DataType::Int64, "3"),
        ]);
        let right = Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("x", DataType::Int64, "2"),
            field_with_id("y", DataType::Int64, "3"),
        ]);

        // C7: Explicit `--rename x=b --rename y=a` overrides `field_id`.
        let mut renames = BTreeMap::new();
        renames.insert("x".to_owned(), "b".to_owned());
        renames.insert("y".to_owned(), "a".to_owned());
        let opts = SchemaAlignOptions {
            renames,
            ..Default::default()
        };
        let plan = align_schemas(
            &left,
            &right,
            &["id".to_owned()],
            &opts,
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap();
        let by_canon: HashMap<&str, (&str, &str)> = plan
            .value_columns
            .iter()
            .map(|c| {
                let l = match &c.left {
                    ColumnAlignSource::Present { field_name, .. } => field_name.as_str(),
                    ColumnAlignSource::Default(_) => "",
                };
                let r = match &c.right {
                    ColumnAlignSource::Present { field_name, .. } => field_name.as_str(),
                    ColumnAlignSource::Default(_) => "",
                };
                (c.canonical_name.as_str(), (l, r))
            })
            .collect();
        assert_eq!(by_canon["a"], ("a", "y"));
        assert_eq!(by_canon["b"], ("b", "x"));

        // C5: Colliding `--rename b=a` when right already has `a` is rejected.
        let right_col = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ]);
        let mut collide = BTreeMap::new();
        collide.insert("b".to_owned(), "a".to_owned());
        let err = align_schemas(
            &left,
            &right_col,
            &["id".to_owned()],
            &SchemaAlignOptions {
                renames: collide,
                ..Default::default()
            },
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap_err();
        assert!(matches!(err, LakeDiffError::InvalidContract(_)));

        // Valid swap `--rename a=b --rename b=a` is allowed.
        let mut swap = BTreeMap::new();
        swap.insert("a".to_owned(), "b".to_owned());
        swap.insert("b".to_owned(), "a".to_owned());
        assert!(
            validate_renames(
                &right_col,
                &SchemaAlignOptions {
                    renames: swap,
                    ..Default::default()
                }
            )
            .is_ok()
        );
    }

    #[test]
    fn schema_and_key_fingerprint_determinism() {
        let s1 = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("ignored_col", DataType::Float64, true),
        ]);
        let s2 = Schema::new(vec![
            Field::new("name", DataType::Utf8View, true),
            Field::new("id", DataType::Int64, false),
        ]);
        let ignore = vec!["ignored_col".to_owned()];
        let renames = BTreeMap::new();

        assert_eq!(
            schema_fingerprint(&s1, &ignore, &renames),
            schema_fingerprint(&s2, &[], &renames)
        );
        assert_ne!(
            schema_fingerprint(&s1, &[], &renames),
            schema_fingerprint(&s2, &[], &renames)
        );

        assert_eq!(
            key_fingerprint(&["b".to_owned(), "a".to_owned()]),
            key_fingerprint(&["a".to_owned(), "b".to_owned()])
        );
        assert_ne!(
            key_fingerprint(&["a".to_owned()]),
            key_fingerprint(&["a".to_owned(), "b".to_owned()])
        );
    }

    #[test]
    fn match_shared_column_names_preserves_field_id_and_disambiguation() {
        let left = Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("name", DataType::Utf8, "2"),
        ]);
        let right = Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("name", DataType::Utf8, "3"),
            field_with_id("old_name", DataType::Utf8, "2"),
        ]);
        let shared = match_shared_column_names(&left, &right, &SchemaAlignOptions::default());
        assert_eq!(
            shared,
            vec![
                SharedColumnNames {
                    canonical_name: "id".to_owned(),
                    left_name: "id".to_owned(),
                    right_name: "id".to_owned(),
                },
                SharedColumnNames {
                    canonical_name: "name->old_name".to_owned(),
                    left_name: "name".to_owned(),
                    right_name: "old_name".to_owned(),
                },
            ]
        );
    }

    #[test]
    fn int_decimal_is_lossy_and_null_promotes_to_widening() {
        assert_eq!(
            classify_compat(&DataType::Int64, &DataType::Decimal128(18, 2), false),
            SchemaCompat::LossyNumeric
        );
        assert_eq!(
            classify_compat(&DataType::Decimal128(18, 2), &DataType::Int32, false),
            SchemaCompat::LossyNumeric
        );
        assert_eq!(
            classify_compat(&DataType::Null, &DataType::Int64, false),
            SchemaCompat::Widening
        );
        assert_eq!(
            classify_compat(&DataType::Utf8, &DataType::Null, false),
            SchemaCompat::Widening
        );
        assert_eq!(
            classify_compat(&DataType::Null, &DataType::Null, false),
            SchemaCompat::Exact
        );
    }

    #[test]
    fn time_duration_interval_compat_and_fingerprint() {
        assert_eq!(
            classify_compat(
                &DataType::Time32(TimeUnit::Second),
                &DataType::Time32(TimeUnit::Second),
                false
            ),
            SchemaCompat::Exact
        );
        assert_eq!(
            classify_compat(
                &DataType::Time32(TimeUnit::Second),
                &DataType::Time64(TimeUnit::Nanosecond),
                false
            ),
            SchemaCompat::RepresentationDiff
        );
        assert_eq!(
            classify_compat(
                &DataType::Duration(TimeUnit::Second),
                &DataType::Duration(TimeUnit::Millisecond),
                false
            ),
            SchemaCompat::RepresentationDiff
        );
        assert_eq!(
            classify_compat(
                &DataType::Interval(IntervalUnit::DayTime),
                &DataType::Interval(IntervalUnit::MonthDayNano),
                false
            ),
            SchemaCompat::RepresentationDiff
        );
        assert_eq!(
            classify_compat(
                &DataType::Time32(TimeUnit::Second),
                &DataType::Duration(TimeUnit::Second),
                false
            ),
            SchemaCompat::Incompatible
        );

        let s_time = Schema::new(vec![Field::new(
            "x",
            DataType::Time32(TimeUnit::Second),
            true,
        )]);
        let s_dur = Schema::new(vec![Field::new(
            "x",
            DataType::Duration(TimeUnit::Second),
            true,
        )]);
        let s_int = Schema::new(vec![Field::new(
            "x",
            DataType::Interval(IntervalUnit::YearMonth),
            true,
        )]);
        let fp_time = schema_fingerprint(&s_time, &[], &BTreeMap::new());
        let fp_dur = schema_fingerprint(&s_dur, &[], &BTreeMap::new());
        let fp_int = schema_fingerprint(&s_int, &[], &BTreeMap::new());
        assert_ne!(fp_time, fp_dur);
        assert_ne!(fp_dur, fp_int);
        assert_ne!(fp_time, fp_int);
    }

    #[test]
    fn tolerant_resolve_specs_defaults_missing_value_cols_but_errors_on_missing_key() {
        let left = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, true),
        ]);
        let right = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, true),
        ]);
        let plan = align_schemas(
            &left,
            &right,
            &["id".to_owned()],
            &SchemaAlignOptions::default(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap();

        let part_missing_val = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
        let val_specs = plan.left_value_specs(&part_missing_val).unwrap();
        assert_eq!(val_specs.len(), 1);
        assert_eq!(
            val_specs[0].input,
            ColumnInput::Default(&DefaultScalar::Null)
        );
        assert!(plan.left_key_specs(&part_missing_val).is_ok());

        let part_missing_key = Schema::new(vec![Field::new("val", DataType::Utf8, true)]);
        assert!(matches!(
            plan.left_key_specs(&part_missing_key),
            Err(LakeDiffError::SchemaIncompatible(_))
        ));
    }

    #[test]
    fn variant_shredded_and_unshredded_compat_and_non_variant_incompatible() {
        let mut var_meta = HashMap::new();
        var_meta.insert(
            "ARROW:extension:name".to_owned(),
            "arrow.parquet.variant".to_owned(),
        );
        let unshredded = Field::new(
            "v",
            DataType::Struct(
                vec![
                    Field::new("metadata", DataType::Binary, false),
                    Field::new("value", DataType::Binary, true),
                ]
                .into(),
            ),
            true,
        )
        .with_metadata(var_meta.clone());
        let shredded = Field::new(
            "v",
            DataType::Struct(
                vec![
                    Field::new("metadata", DataType::Binary, false),
                    Field::new("value", DataType::Binary, true),
                    Field::new("typed_value", DataType::Utf8, true),
                ]
                .into(),
            ),
            true,
        )
        .with_metadata(var_meta);
        let plain_struct = Field::new(
            "v",
            DataType::Struct(
                vec![
                    Field::new("metadata", DataType::Binary, false),
                    Field::new("value", DataType::Binary, true),
                ]
                .into(),
            ),
            true,
        );

        assert_eq!(
            classify_field_compat(&unshredded, &shredded, false),
            SchemaCompat::RepresentationDiff
        );
        assert_eq!(
            classify_field_compat(&unshredded, &unshredded, false),
            SchemaCompat::Exact
        );
        assert_eq!(
            classify_field_compat(&unshredded, &plain_struct, false),
            SchemaCompat::Incompatible
        );
    }
}
