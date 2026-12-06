use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use arrow_schema::{DataType, Schema};
use lakediff_core::schema::{
    SchemaAlignOptions, SchemaCompat, SchemaDiff, SchemaMode, diff_schemas,
    match_shared_column_names, validate_renames,
};
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_source::{
    ColumnStatsMeta, DuckLakeDataFileDiffMeta, DuckLakeDiffMetadata, LakeSource, StatsStatus,
    TableSnapshotMeta,
};

use crate::report::{
    ColumnStatsDiff, ExitOutcome, Finding, InspectColumnSummary, InspectReport, MetaDiffReport,
    MetadataDiffEntry, Severity,
};

/// Options controlling Tier 0 metadata diffing.
#[derive(Debug, Clone, Default)]
pub struct MetaDiffOptions {
    pub schema_mode: SchemaMode,
    pub ignore_columns: Vec<String>,
    pub select_columns: Vec<String>,
    /// Maps `right_column_name -> left_column_name`.
    pub renames: BTreeMap<String, String>,
    pub coerce_naive_utc: bool,
}

/// Resolve effective ignore-column list when `select_columns` is provided.
///
/// Rejects any overlap between `select_columns` and `ignore_columns`, rejects any
/// `key_columns` entry missing from `select_columns` when `select_columns` is non-empty,
/// and verifies that every entry in `select_columns` exists in `all_columns`.
pub fn resolve_effective_ignore_columns(
    all_columns: &[String],
    select_columns: &[String],
    ignore_columns: &[String],
    key_columns: &[String],
    renames: &BTreeMap<String, String>,
) -> Result<Vec<String>> {
    if select_columns.is_empty() {
        return Ok(ignore_columns.to_vec());
    }

    let select_set: HashSet<&str> = select_columns.iter().map(String::as_str).collect();
    let ignore_set: HashSet<&str> = ignore_columns.iter().map(String::as_str).collect();
    let all_set: HashSet<&str> = all_columns.iter().map(String::as_str).collect();
    let key_set: HashSet<&str> = key_columns.iter().map(String::as_str).collect();

    for col in select_columns {
        if ignore_set.contains(col.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "column `{col}` cannot appear in both select_columns and ignore_columns"
            )));
        }
    }

    for key in key_columns {
        if !select_set.contains(key.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "key column `{key}` must be included in select_columns"
            )));
        }
    }

    for col in select_columns {
        if !all_set.contains(col.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "selected column `{col}` not found in schema"
            )));
        }
    }

    Ok(all_columns
        .iter()
        .filter(|col| {
            let mapped = renames.get(col.as_str()).map(String::as_str);
            let selected_via_rename =
                mapped.is_some_and(|c| select_set.contains(c) || key_set.contains(c));
            !select_set.contains(col.as_str())
                && !key_set.contains(col.as_str())
                && !selected_via_rename
        })
        .cloned()
        .collect())
}

#[must_use]
pub(crate) fn diff_kv_metadata(
    left: &BTreeMap<String, Vec<String>>,
    right: &BTreeMap<String, Vec<String>>,
) -> Vec<MetadataDiffEntry> {
    let mut keys: BTreeSet<&str> = BTreeSet::new();
    for k in left.keys() {
        keys.insert(k.as_str());
    }
    for k in right.keys() {
        keys.insert(k.as_str());
    }

    let mut entries = Vec::new();
    for key in keys {
        if key == "ARROW:schema" {
            continue;
        }
        let left_values = left.get(key).cloned().unwrap_or_default();
        let right_values = right.get(key).cloned().unwrap_or_default();
        if left_values != right_values {
            entries.push(MetadataDiffEntry {
                key: key.to_owned(),
                left_values,
                right_values,
            });
        }
    }
    entries
}

#[must_use]
pub(crate) fn check_page_rss_hazard(
    meta: &TableSnapshotMeta,
    scan_limit: usize,
    side_label: Option<&str>,
) -> Option<Finding> {
    if meta.max_estimated_page_bytes <= scan_limit as u64 {
        return None;
    }
    let side_prefix = side_label.map_or_else(String::new, |s| format!("{s}: "));
    let col_desc = meta
        .max_estimated_page_column
        .as_deref()
        .map_or_else(String::new, |c| format!(" on column `{c}`"));
    Some(Finding {
        rule_id: "page_rss_hazard".to_owned(),
        severity: Severity::Warning,
        column: meta.max_estimated_page_column.clone(),
        message: format!(
            "{side_prefix}estimated page size{col_desc} ({} bytes) exceeds scan memory limit ({scan_limit} bytes); streaming decode may cause high RSS",
            meta.max_estimated_page_bytes
        ),
        location: None,
    })
}

#[derive(Debug, Clone)]
struct ColumnAgg {
    name: String,
    arrow_type: String,
    rg_count: usize,
    last_rg_idx: Option<usize>,
    seen_rgs: usize,
    null_count: Option<u64>,
    all_nulls_known: bool,
    distinct_count: Option<u64>,
    nan_count: Option<u64>,
    all_nans_known: bool,
    min_display: Option<String>,
    max_display: Option<String>,
    min_f64: Option<f64>,
    max_f64: Option<f64>,
    min_is_exact: bool,
    max_is_exact: bool,
    status: StatsStatus,
    has_bloom_filter: bool,
    has_column_index: bool,
    has_offset_index: bool,
    is_sorted_asc: bool,
}

impl ColumnAgg {
    fn new(name: String, arrow_type: String) -> Self {
        Self {
            name,
            arrow_type,
            rg_count: 0,
            last_rg_idx: None,
            seen_rgs: 0,
            null_count: Some(0),
            all_nulls_known: true,
            distinct_count: None,
            nan_count: Some(0),
            all_nans_known: true,
            min_display: None,
            max_display: None,
            min_f64: None,
            max_f64: None,
            min_is_exact: true,
            max_is_exact: true,
            status: StatsStatus::Exact,
            has_bloom_filter: true,
            has_column_index: true,
            has_offset_index: true,
            is_sorted_asc: true,
        }
    }

    fn update(&mut self, rg_col: &ColumnStatsMeta, rg_idx: usize) {
        self.rg_count += 1;
        if self.last_rg_idx != Some(rg_idx) {
            self.last_rg_idx = Some(rg_idx);
            self.seen_rgs += 1;
        }
        if self.arrow_type.is_empty() {
            self.arrow_type.clone_from(&rg_col.arrow_type);
        }

        match (self.all_nulls_known, rg_col.null_count) {
            (true, Some(n)) => {
                self.null_count = self.null_count.map(|acc| acc.saturating_add(n));
            }
            _ => {
                self.all_nulls_known = false;
                self.null_count = None;
            }
        }

        match (self.all_nans_known, rg_col.nan_count) {
            (true, Some(n)) => {
                self.nan_count = self.nan_count.map(|acc| acc.saturating_add(n));
            }
            _ => {
                self.all_nans_known = false;
                self.nan_count = None;
            }
        }

        // Distinct counts are only exact across a single row group.
        if self.rg_count == 1 {
            self.distinct_count = rg_col.distinct_count;
        } else {
            self.distinct_count = None;
        }

        self.status = combine_stats_status(self.status, rg_col.status);
        self.min_is_exact = self.min_is_exact && rg_col.min_is_exact;
        self.max_is_exact = self.max_is_exact && rg_col.max_is_exact;

        self.has_bloom_filter = self.has_bloom_filter && rg_col.has_bloom_filter;
        self.has_column_index = self.has_column_index && rg_col.has_column_index;
        self.has_offset_index = self.has_offset_index && rg_col.has_offset_index;
        self.is_sorted_asc = self.is_sorted_asc && rg_col.is_sorted_asc;

        update_min_bound(
            &mut self.min_f64,
            &mut self.min_display,
            rg_col.min_f64,
            rg_col.min_display.as_deref(),
        );
        update_max_bound(
            &mut self.max_f64,
            &mut self.max_display,
            rg_col.max_f64,
            rg_col.max_display.as_deref(),
        );
    }

    fn downgrade_to_unknown(&mut self) {
        self.status = StatsStatus::Unknown;
        self.min_is_exact = false;
        self.max_is_exact = false;
        self.all_nulls_known = false;
        self.null_count = None;
        self.distinct_count = None;
        self.all_nans_known = false;
        self.nan_count = None;
        self.min_display = None;
        self.max_display = None;
        self.min_f64 = None;
        self.max_f64 = None;
        self.has_bloom_filter = false;
        self.has_column_index = false;
        self.has_offset_index = false;
        self.is_sorted_asc = false;
    }

    fn into_summary(self) -> InspectColumnSummary {
        let has_rgs = self.rg_count > 0;
        let status = if has_rgs {
            self.status
        } else {
            StatsStatus::Unknown
        };
        let is_nan_contaminated = status == StatsStatus::NanContaminated;

        InspectColumnSummary {
            name: self.name,
            arrow_type: self.arrow_type,
            null_count: if has_rgs { self.null_count } else { None },
            distinct_count: if has_rgs { self.distinct_count } else { None },
            nan_count: if has_rgs { self.nan_count } else { None },
            min_display: self.min_display,
            max_display: self.max_display,
            min_is_exact: has_rgs && !is_nan_contaminated && self.min_is_exact,
            max_is_exact: has_rgs && !is_nan_contaminated && self.max_is_exact,
            stats_status: status,
            has_bloom_filter: has_rgs && self.has_bloom_filter,
            has_column_index: has_rgs && self.has_column_index,
            has_offset_index: has_rgs && self.has_offset_index,
            is_sorted_asc: has_rgs && self.is_sorted_asc,
        }
    }
}

fn combine_stats_status(a: StatsStatus, b: StatsStatus) -> StatsStatus {
    const fn rank(s: StatsStatus) -> u8 {
        match s {
            StatsStatus::Exact => 0,
            StatsStatus::Truncated => 1,
            StatsStatus::Unknown => 2,
            StatsStatus::NanContaminated => 3,
        }
    }
    if rank(a) >= rank(b) { a } else { b }
}

fn update_min_bound(
    acc_f64: &mut Option<f64>,
    acc_disp: &mut Option<String>,
    val_f64: Option<f64>,
    val_disp: Option<&str>,
) {
    let Some(disp) = val_disp else {
        return;
    };
    match (*acc_f64, val_f64) {
        (None, Some(v)) if !v.is_nan() && acc_disp.is_none() => {
            *acc_f64 = Some(v);
            *acc_disp = Some(disp.to_owned());
        }
        (Some(cur), Some(v)) if !v.is_nan() => {
            if v < cur {
                *acc_f64 = Some(v);
                *acc_disp = Some(disp.to_owned());
            }
        }
        (None, None) => match acc_disp {
            None => *acc_disp = Some(disp.to_owned()),
            Some(cur) if disp < cur.as_str() => *acc_disp = Some(disp.to_owned()),
            _ => {}
        },
        _ => {}
    }
}

fn update_max_bound(
    acc_f64: &mut Option<f64>,
    acc_disp: &mut Option<String>,
    val_f64: Option<f64>,
    val_disp: Option<&str>,
) {
    let Some(disp) = val_disp else {
        return;
    };
    match (*acc_f64, val_f64) {
        (None, Some(v)) if !v.is_nan() && acc_disp.is_none() => {
            *acc_f64 = Some(v);
            *acc_disp = Some(disp.to_owned());
        }
        (Some(cur), Some(v)) if !v.is_nan() => {
            if v > cur {
                *acc_f64 = Some(v);
                *acc_disp = Some(disp.to_owned());
            }
        }
        (None, None) => match acc_disp {
            None => *acc_disp = Some(disp.to_owned()),
            Some(cur) if disp > cur.as_str() => *acc_disp = Some(disp.to_owned()),
            _ => {}
        },
        _ => {}
    }
}

fn total_snapshot_bytes(meta: &TableSnapshotMeta) -> u64 {
    meta.files
        .iter()
        .map(|f| {
            f.file_size_bytes
                .unwrap_or_else(|| f.row_groups.iter().map(|rg| rg.compressed_size).sum())
        })
        .sum()
}

type NumericBoundsMap = HashMap<String, (Option<f64>, Option<f64>)>;

fn aggregate_columns(meta: &TableSnapshotMeta) -> (Vec<InspectColumnSummary>, NumericBoundsMap) {
    let mut order: Vec<String> = Vec::with_capacity(meta.schema_fields.len());
    let mut map: HashMap<String, ColumnAgg> = HashMap::new();
    let mut f64_bounds: NumericBoundsMap = HashMap::new();

    for (name, arrow_type) in &meta.schema_fields {
        if !map.contains_key(name) {
            order.push(name.clone());
            map.insert(
                name.clone(),
                ColumnAgg::new(name.clone(), arrow_type.clone()),
            );
        }
    }

    let has_unindexed_rows = meta.files.iter().any(|f| {
        f.num_rows > 0
            && (f.row_groups.is_empty()
                || f.row_groups.iter().map(|rg| rg.num_rows).sum::<u64>() != f.num_rows)
    });
    let mut total_non_empty_rgs: usize = 0;

    for file in &meta.files {
        for rg in &file.row_groups {
            if rg.num_rows == 0 {
                continue;
            }
            let cur_rg_idx = total_non_empty_rgs;
            total_non_empty_rgs += 1;
            for col in &rg.columns {
                let agg = map.entry(col.name.clone()).or_insert_with(|| {
                    order.push(col.name.clone());
                    ColumnAgg::new(col.name.clone(), col.arrow_type.clone())
                });
                agg.update(col, cur_rg_idx);
            }
        }
    }

    let mut summaries = Vec::with_capacity(order.len());
    for name in order {
        if let Some(mut agg) = map.remove(&name) {
            if has_unindexed_rows || agg.seen_rgs < total_non_empty_rgs {
                agg.downgrade_to_unknown();
            }
            f64_bounds.insert(name, (agg.min_f64, agg.max_f64));
            summaries.push(agg.into_summary());
        }
    }
    (summaries, f64_bounds)
}

/// Tier 0 metadata inspection across all files and row groups in `source` using the default budget.
pub async fn inspect(source: &dyn LakeSource) -> Result<InspectReport> {
    let budget = MemoryBudget::default();
    let meta = source.snapshot_meta().await?;
    let total_bytes = total_snapshot_bytes(&meta);
    let total_row_groups = meta.files.iter().map(|f| f.num_row_groups).sum();
    let (columns, _) = aggregate_columns(&meta);

    let mut findings = Vec::new();
    if let Some(hazard) = check_page_rss_hazard(&meta, budget.scan_limit(), None) {
        findings.push(hazard);
    }
    for col in &columns {
        match col.stats_status {
            StatsStatus::NanContaminated => {
                findings.push(Finding {
                    rule_id: "meta.nan_contaminated_stats".to_owned(),
                    severity: Severity::Warning,
                    column: Some(col.name.clone()),
                    message: format!(
                        "column `{}` has NaN-contaminated or unverified float statistics; min/max bounds cannot be trusted for pruning",
                        col.name
                    ),
                    location: None,
                });
            }
            StatsStatus::Unknown => {
                findings.push(Finding {
                    rule_id: "meta.unknown_stats".to_owned(),
                    severity: Severity::Info,
                    column: Some(col.name.clone()),
                    message: format!(
                        "column `{}` has missing or unknown Parquet statistics",
                        col.name
                    ),
                    location: None,
                });
            }
            StatsStatus::Exact | StatsStatus::Truncated => {}
        }
    }

    Ok(InspectReport {
        uri: meta.uri,
        total_files: meta.total_files,
        total_rows: meta.total_rows,
        total_bytes,
        total_row_groups,
        max_estimated_page_bytes: meta.max_estimated_page_bytes,
        max_estimated_page_column: meta.max_estimated_page_column,
        file_kv_metadata: meta.file_kv_metadata,
        columns,
        findings,
        outcome: ExitOutcome::Clean,
    })
}

pub(crate) fn union_schema_column_names(left: &Schema, right: &Schema) -> Vec<String> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut names = Vec::with_capacity(left.fields().len() + right.fields().len());
    for f in left.fields().iter().chain(right.fields().iter()) {
        if seen.insert(f.name().as_str()) {
            names.push(f.name().clone());
        }
    }
    names
}

pub(crate) fn is_auto_vector_list_type(dt: &DataType) -> bool {
    match dt {
        DataType::FixedSizeList(inner, _) | DataType::List(inner) | DataType::LargeList(inner) => {
            matches!(
                inner.data_type(),
                DataType::Float16 | DataType::Float32 | DataType::Float64
            )
        }
        _ => false,
    }
}

/// Tier 0 metadata-only comparison between `left` and `right` using the default memory budget.
pub async fn meta_diff(
    left: &dyn LakeSource,
    right: &dyn LakeSource,
    opts: &MetaDiffOptions,
) -> Result<MetaDiffReport> {
    let budget = MemoryBudget::default();
    let (left_res, right_res) = tokio::join!(left.snapshot_meta(), right.snapshot_meta());
    let left_meta = left_res?;
    let right_meta = right_res?;

    let left_schema = left_meta
        .arrow_schema
        .as_deref()
        .cloned()
        .unwrap_or_else(Schema::empty);
    let right_schema = right_meta
        .arrow_schema
        .as_deref()
        .cloned()
        .unwrap_or_else(Schema::empty);

    let effective_ignore = if opts.select_columns.is_empty() {
        opts.ignore_columns.clone()
    } else {
        let all_columns = union_schema_column_names(&left_schema, &right_schema);
        resolve_effective_ignore_columns(
            &all_columns,
            &opts.select_columns,
            &opts.ignore_columns,
            &[],
            &opts.renames,
        )?
    };

    let align_opts = SchemaAlignOptions {
        mode: opts.schema_mode,
        ignore_columns: effective_ignore,
        renames: opts.renames.clone(),
        coerce_naive_utc: opts.coerce_naive_utc,
    };
    validate_renames(&right_schema, &align_opts)?;
    let schema_diff = diff_schemas(&left_schema, &right_schema, &align_opts);
    let shared_names = match_shared_column_names(&left_schema, &right_schema, &align_opts);
    let metadata_diff = diff_kv_metadata(&left_meta.file_kv_metadata, &right_meta.file_kv_metadata);

    let (left_cols, left_f64) = aggregate_columns(&left_meta);
    let (right_cols, right_f64) = aggregate_columns(&right_meta);

    let left_by_name: HashMap<&str, &InspectColumnSummary> =
        left_cols.iter().map(|c| (c.name.as_str(), c)).collect();
    let right_by_name: HashMap<&str, &InspectColumnSummary> =
        right_cols.iter().map(|c| (c.name.as_str(), c)).collect();

    let mut column_stats = Vec::with_capacity(shared_names.len());
    for shared in &shared_names {
        let l_col = left_by_name.get(shared.left_name.as_str()).copied();
        let r_col = right_by_name.get(shared.right_name.as_str()).copied();

        let (left_status, left_min, left_max, left_null_count) = match l_col {
            Some(c) => (
                c.stats_status,
                c.min_display.clone(),
                c.max_display.clone(),
                c.null_count,
            ),
            None => (StatsStatus::Unknown, None, None, None),
        };
        let (right_status, right_min, right_max, right_null_count) = match r_col {
            Some(c) => (
                c.stats_status,
                c.min_display.clone(),
                c.max_display.clone(),
                c.null_count,
            ),
            None => (StatsStatus::Unknown, None, None, None),
        };

        let bounds_disjoint = check_bounds_disjoint(
            l_col,
            r_col,
            left_f64.get(shared.left_name.as_str()).copied(),
            right_f64.get(shared.right_name.as_str()).copied(),
        );

        column_stats.push(ColumnStatsDiff {
            name: shared.canonical_name.clone(),
            left_status,
            right_status,
            left_min,
            left_max,
            right_min,
            right_max,
            left_null_count,
            right_null_count,
            bounds_disjoint,
        });
    }

    let mut findings = Vec::new();
    if let Some(hazard) = check_page_rss_hazard(&left_meta, budget.scan_limit(), Some("left")) {
        findings.push(hazard);
    }
    if let Some(hazard) = check_page_rss_hazard(&right_meta, budget.scan_limit(), Some("right")) {
        findings.push(hazard);
    }
    let schema_breaking = schema_diff.is_breaking(opts.schema_mode);

    if schema_breaking {
        findings.push(Finding {
            rule_id: "meta.schema_breaking".to_owned(),
            severity: Severity::Error,
            column: None,
            message: format!(
                "schema differences are breaking under {:?} mode (added: {}, removed: {}, changed: {})",
                opts.schema_mode,
                schema_diff.added.len(),
                schema_diff.removed.len(),
                schema_diff.changed.len()
            ),
            location: None,
        });
    }

    for change in &schema_diff.changed {
        match change.compat {
            SchemaCompat::LossyNumeric => {
                findings.push(Finding {
                    rule_id: "meta.lossy_numeric".to_owned(),
                    severity: if opts.schema_mode == SchemaMode::Strict {
                        Severity::Error
                    } else {
                        Severity::Warning
                    },
                    column: Some(change.name.clone()),
                    message: format!(
                        "lossy numeric type change on `{}`: {} -> {}",
                        change.name, change.left_type, change.right_type
                    ),
                    location: None,
                });
            }
            SchemaCompat::TimezoneMismatch => {
                findings.push(Finding {
                    rule_id: "meta.timezone_mismatch".to_owned(),
                    severity: if opts.schema_mode == SchemaMode::Strict {
                        Severity::Error
                    } else {
                        Severity::Warning
                    },
                    column: Some(change.name.clone()),
                    message: format!(
                        "timestamp timezone mismatch on `{}`: {} -> {}",
                        change.name, change.left_type, change.right_type
                    ),
                    location: None,
                });
            }
            SchemaCompat::Incompatible => {
                findings.push(Finding {
                    rule_id: "meta.schema_incompatible".to_owned(),
                    severity: Severity::Error,
                    column: Some(change.name.clone()),
                    message: format!(
                        "incompatible type change on `{}`: {} -> {}",
                        change.name, change.left_type, change.right_type
                    ),
                    location: None,
                });
            }
            SchemaCompat::Exact | SchemaCompat::RepresentationDiff | SchemaCompat::Widening => {}
        }
    }

    let row_mismatch = left_meta.total_rows != right_meta.total_rows;
    if row_mismatch {
        findings.push(Finding {
            rule_id: "meta.row_count_mismatch".to_owned(),
            severity: Severity::Warning,
            column: None,
            message: format!(
                "row count mismatch: left={} vs right={}",
                left_meta.total_rows, right_meta.total_rows
            ),
            location: None,
        });
    }

    let mut any_disjoint = false;
    for cs in &column_stats {
        if cs.bounds_disjoint == Some(true) {
            any_disjoint = true;
            findings.push(Finding {
                rule_id: "meta.bounds_disjoint".to_owned(),
                severity: Severity::Warning,
                column: Some(cs.name.clone()),
                message: format!(
                    "exact min/max bounds for `{}` are disjoint between left and right",
                    cs.name
                ),
                location: None,
            });
        }
        if cs.left_status == StatsStatus::NanContaminated
            || cs.right_status == StatsStatus::NanContaminated
        {
            findings.push(Finding {
                rule_id: "meta.nan_contaminated_stats".to_owned(),
                severity: Severity::Warning,
                column: Some(cs.name.clone()),
                message: format!(
                    "column `{}` has NaN-contaminated stats (left={:?}, right={:?})",
                    cs.name, cs.left_status, cs.right_status
                ),
                location: None,
            });
        } else if cs.left_status == StatsStatus::Unknown || cs.right_status == StatsStatus::Unknown
        {
            findings.push(Finding {
                rule_id: "meta.unknown_stats".to_owned(),
                severity: Severity::Info,
                column: Some(cs.name.clone()),
                message: format!(
                    "column `{}` has unknown stats (left={:?}, right={:?})",
                    cs.name, cs.left_status, cs.right_status
                ),
                location: None,
            });
        }
    }

    if let (Some(l_dl), Some(r_dl)) = (
        left.ducklake_diff_metadata(),
        right.ducklake_diff_metadata(),
    ) {
        let compat_by_canon: HashMap<&str, SchemaCompat> = schema_diff
            .changed
            .iter()
            .map(|c| (c.name.as_str(), c.compat))
            .collect();
        let prune_pairs: Vec<(&str, &str, Option<SchemaCompat>)> = shared_names
            .iter()
            .map(|m| {
                (
                    m.left_name.as_str(),
                    m.right_name.as_str(),
                    Some(
                        compat_by_canon
                            .get(m.canonical_name.as_str())
                            .copied()
                            .unwrap_or(SchemaCompat::Exact),
                    ),
                )
            })
            .collect();
        let prune_plan = compute_ducklake_prune_plan(
            l_dl,
            r_dl,
            &left_meta,
            opts.schema_mode,
            &schema_diff,
            Some(&prune_pairs),
        );
        if prune_plan.pruned_files > 0 {
            findings.push(Finding {
                rule_id: "meta.ducklake_o1_pruned".to_owned(),
                severity: Severity::Info,
                column: None,
                message: format!(
                    "Tier 0 O(1) pruning identified {} identical untouched DuckLake data file(s) ({} row(s))",
                    prune_plan.pruned_files, prune_plan.pruned_rows
                ),
                location: None,
            });
        }
    }

    let strict_warning =
        opts.schema_mode == SchemaMode::Strict && schema_diff.has_lossy_or_tz_warnings();
    let outcome = if schema_breaking || row_mismatch || any_disjoint || strict_warning {
        ExitOutcome::Finding
    } else {
        ExitOutcome::Clean
    };

    Ok(MetaDiffReport {
        left_uri: left_meta.uri.clone(),
        right_uri: right_meta.uri.clone(),
        schema_mode: opts.schema_mode,
        left_files: left_meta.total_files,
        right_files: right_meta.total_files,
        left_rows: left_meta.total_rows,
        right_rows: right_meta.total_rows,
        left_bytes: total_snapshot_bytes(&left_meta),
        right_bytes: total_snapshot_bytes(&right_meta),
        schema_diff,
        metadata_diff,
        column_stats,
        findings,
        outcome,
    })
}

fn check_bounds_disjoint(
    left: Option<&InspectColumnSummary>,
    right: Option<&InspectColumnSummary>,
    left_f64: Option<(Option<f64>, Option<f64>)>,
    right_f64: Option<(Option<f64>, Option<f64>)>,
) -> Option<bool> {
    let (l, r) = (left?, right?);
    if l.stats_status != StatsStatus::Exact
        || r.stats_status != StatsStatus::Exact
        || !l.min_is_exact
        || !l.max_is_exact
        || !r.min_is_exact
        || !r.max_is_exact
    {
        return None;
    }

    let comparable_f64 = l.arrow_type == r.arrow_type
        || (is_plain_numeric_arrow_type(&l.arrow_type)
            && is_plain_numeric_arrow_type(&r.arrow_type));

    if comparable_f64
        && let (Some((Some(l_min), Some(l_max))), Some((Some(r_min), Some(r_max)))) =
            (left_f64, right_f64)
        && l_min.is_finite()
        && l_max.is_finite()
        && r_min.is_finite()
        && r_max.is_finite()
    {
        return Some(l_max < r_min || r_max < l_min);
    }

    if l.arrow_type == "Utf8"
        && r.arrow_type == "Utf8"
        && let (Some(l_min), Some(l_max), Some(r_min), Some(r_max)) = (
            l.min_display.as_deref(),
            l.max_display.as_deref(),
            r.min_display.as_deref(),
            r.max_display.as_deref(),
        )
    {
        return Some(l_max < r_min || r_max < l_min);
    }

    None
}

fn is_plain_numeric_arrow_type(arrow_type: &str) -> bool {
    matches!(
        arrow_type,
        "Int8"
            | "Int16"
            | "Int32"
            | "Int64"
            | "UInt8"
            | "UInt16"
            | "UInt32"
            | "UInt64"
            | "Float16"
            | "Float32"
            | "Float64"
    )
}

#[derive(Debug, Default)]
pub(crate) struct DuckLakePrunePlan {
    pub(crate) left_skip: HashSet<u32>,
    pub(crate) right_skip: HashSet<u32>,
    pub(crate) pruned_files: usize,
    pub(crate) pruned_rows: u64,
}

pub(crate) fn compute_ducklake_prune_plan(
    left_dl: &DuckLakeDiffMetadata,
    right_dl: &DuckLakeDiffMetadata,
    left_snap_meta: &TableSnapshotMeta,
    schema_mode: SchemaMode,
    schema_diff: &SchemaDiff,
    aligned_col_pairs: Option<&[(&str, &str, Option<SchemaCompat>)]>,
) -> DuckLakePrunePlan {
    if left_dl.table_id != right_dl.table_id {
        return DuckLakePrunePlan::default();
    }
    if schema_mode == SchemaMode::Evolve && !schema_diff.removed.is_empty() {
        return DuckLakePrunePlan::default();
    }

    if let Some(pairs) = aligned_col_pairs {
        for &(l_name, r_name, compat) in pairs {
            if matches!(
                compat,
                Some(
                    SchemaCompat::LossyNumeric
                        | SchemaCompat::TimezoneMismatch
                        | SchemaCompat::Incompatible
                )
            ) {
                return DuckLakePrunePlan::default();
            }
            if left_dl.column_ids.get(l_name) != right_dl.column_ids.get(r_name) {
                return DuckLakePrunePlan::default();
            }
            if left_dl.initial_defaults.get(l_name) != right_dl.initial_defaults.get(r_name) {
                return DuckLakePrunePlan::default();
            }
        }
    } else {
        if schema_diff.changed.iter().any(|c| {
            matches!(
                c.compat,
                SchemaCompat::LossyNumeric
                    | SchemaCompat::TimezoneMismatch
                    | SchemaCompat::Incompatible
            )
        }) {
            return DuckLakePrunePlan::default();
        }
        for col in &schema_diff.shared_columns {
            if left_dl.column_ids.get(col) != right_dl.column_ids.get(col) {
                return DuckLakePrunePlan::default();
            }
            if left_dl.initial_defaults.get(col) != right_dl.initial_defaults.get(col) {
                return DuckLakePrunePlan::default();
            }
        }
    }

    if schema_mode == SchemaMode::Evolve {
        for added_col in &schema_diff.added {
            if left_dl.initial_defaults.contains_key(added_col) {
                return DuckLakePrunePlan::default();
            }
        }
    }

    let min_snap = left_dl.snapshot_id.min(right_dl.snapshot_id);
    let right_by_id: HashMap<i64, &DuckLakeDataFileDiffMeta> = right_dl
        .files
        .iter()
        .map(|rf| (rf.data_file_id, rf))
        .collect();

    let mut plan = DuckLakePrunePlan::default();
    for lf in &left_dl.files {
        let Some(&rf) = right_by_id.get(&lf.data_file_id) else {
            continue;
        };
        let mapping_safe =
            lf.mapping_id.is_none() || left_dl.schema_version == right_dl.schema_version;
        let partial_safe =
            lf.partial_max == rf.partial_max && lf.partial_max.is_none_or(|pm| pm <= min_snap);

        if lf.delete_fingerprint == rf.delete_fingerprint
            && partial_safe
            && lf.mapping_id == rf.mapping_id
            && mapping_safe
            && lf.file_path == rf.file_path
            && lf.row_id_start == rf.row_id_start
        {
            plan.left_skip.insert(lf.file_idx);
            plan.right_skip.insert(rf.file_idx);
            plan.pruned_files += 1;
            let active_rows = left_snap_meta
                .files
                .get(lf.file_idx as usize)
                .map_or(lf.record_count, |f| f.num_rows);
            plan.pruned_rows = plan.pruned_rows.saturating_add(active_rows);
        }
    }

    plan
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::fs::File;
    use std::path::Path;
    use std::sync::Arc;

    use arrow_array::{Float64Array, Int32Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use lakediff_core::schema::SchemaCompat;
    use lakediff_source::open_source;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    use super::*;

    fn write_parquet(path: &Path, batch: &RecordBatch, page_stats: bool) {
        let file = File::create(path).unwrap();
        let stats = if page_stats {
            EnabledStatistics::Page
        } else {
            EnabledStatistics::Chunk
        };
        let props = WriterProperties::builder()
            .set_statistics_enabled(stats)
            .build();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    #[tokio::test]
    async fn inspect_aggregates_and_flags_nan_contaminated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float64Array::from(vec![1.0, f64::NAN, 5.0])),
            ],
        )
        .unwrap();
        write_parquet(&path, &batch, true);

        let src = open_source(path.to_str().unwrap()).await.unwrap();
        let report = inspect(src.as_ref()).await.unwrap();
        assert_eq!(report.outcome, ExitOutcome::Clean);
        assert_eq!(report.total_files, 1);
        assert_eq!(report.total_rows, 3);
        assert_eq!(report.columns[0].stats_status, StatsStatus::Exact);
        assert_eq!(report.columns[1].stats_status, StatsStatus::NanContaminated);
        assert!(
            report
                .findings
                .iter()
                .any(|f| f.rule_id == "meta.nan_contaminated_stats"
                    && f.column.as_deref() == Some("score"))
        );
    }

    #[tokio::test]
    async fn meta_diff_schema_evolution_lossy_and_disjoint_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("left.parquet");
        let right_path = dir.path().join("right.parquet");

        let left_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("val", DataType::Int64, false),
        ]));
        let left_batch = RecordBatch::try_new(
            left_schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![10, 20, 30])),
            ],
        )
        .unwrap();
        write_parquet(&left_path, &left_batch, false);

        let right_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("val", DataType::Float64, false),
            Field::new("extra", DataType::Utf8, true),
        ]));
        let right_batch = RecordBatch::try_new(
            right_schema,
            vec![
                Arc::new(Int32Array::from(vec![10, 20, 30])),
                Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0])),
                Arc::new(StringArray::from(vec![Some("a"), Some("b"), None])),
            ],
        )
        .unwrap();
        write_parquet(&right_path, &right_batch, false);

        let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

        let report_evolve = meta_diff(
            left_src.as_ref(),
            right_src.as_ref(),
            &MetaDiffOptions {
                schema_mode: SchemaMode::Evolve,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(report_evolve.schema_diff.added, vec!["extra"]);
        assert_eq!(
            report_evolve.schema_diff.changed[0].compat,
            SchemaCompat::LossyNumeric
        );
        assert_eq!(report_evolve.outcome, ExitOutcome::Finding); // id bounds [1,3] vs [10,30] disjoint!
        assert!(
            report_evolve
                .findings
                .iter()
                .any(|f| f.rule_id == "meta.lossy_numeric" && f.severity == Severity::Warning)
        );
        assert!(
            report_evolve
                .findings
                .iter()
                .any(|f| f.rule_id == "meta.bounds_disjoint")
        );

        let report_strict = meta_diff(
            left_src.as_ref(),
            right_src.as_ref(),
            &MetaDiffOptions {
                schema_mode: SchemaMode::Strict,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report_strict.outcome, ExitOutcome::Finding);
        assert!(
            report_strict
                .findings
                .iter()
                .any(|f| f.rule_id == "meta.schema_breaking")
        );
    }

    #[test]
    fn ducklake_prune_plan_disables_pruning_when_initial_defaults_differ() {
        use lakediff_core::hasher::DefaultScalar;
        use lakediff_source::{
            DuckLakeDataFileDiffMeta, DuckLakeDiffMetadata, FileMeta, TableSnapshotMeta,
        };

        let mut col_ids = BTreeMap::new();
        col_ids.insert("id".to_owned(), 1);
        col_ids.insert("tag".to_owned(), 2);

        let mut left_defaults = BTreeMap::new();
        left_defaults.insert("tag".to_owned(), DefaultScalar::String("v1".to_owned()));

        let mut right_defaults = BTreeMap::new();
        right_defaults.insert("tag".to_owned(), DefaultScalar::String("v2".to_owned()));

        let file_meta = DuckLakeDataFileDiffMeta {
            data_file_id: 1,
            file_idx: 0,
            file_path: "part-0.parquet".to_owned(),
            delete_fingerprint: 0,
            partial_max: None,
            record_count: 20,
            row_id_start: Some(0),
            mapping_id: None,
            has_deletes: false,
        };

        let left_dl = DuckLakeDiffMetadata {
            catalog_version: "1.1".to_owned(),
            snapshot_id: 2,
            schema_version: 2,
            next_file_id: 2,
            table_id: 1,
            schema_name: "main".to_owned(),
            table_name: "items".to_owned(),
            is_latest_snapshot: true,
            supports_row_id_key: true,
            files: vec![file_meta.clone()],
            inlined_tables: vec![],
            file_column_stats: vec![],
            initial_defaults: left_defaults,
            column_ids: col_ids.clone(),
        };
        let mut right_dl = left_dl.clone();
        right_dl.initial_defaults = right_defaults;
        right_dl.files = vec![file_meta];
        right_dl.column_ids = col_ids;

        let snap_meta = TableSnapshotMeta {
            uri: "ducklake:sqlite:left.sqlite".to_owned(),
            schema_fields: vec![
                ("id".to_owned(), "Int64".to_owned()),
                ("tag".to_owned(), "Utf8".to_owned()),
            ],
            arrow_schema: None,
            total_rows: 20,
            total_files: 1,
            files: vec![FileMeta {
                path: "part-0.parquet".to_owned(),
                num_rows: 20,
                num_row_groups: 1,
                file_size_bytes: Some(1024),
                row_groups: vec![],
                max_estimated_page_bytes: 0,
                max_estimated_page_column: None,
            }],
            max_rg_uncompressed_bytes: 0,
            est_row_bytes: 0,
            ..Default::default()
        };
        let diff = SchemaDiff {
            added: vec![],
            removed: vec![],
            changed: vec![],
            shared_columns: vec!["id".to_owned(), "tag".to_owned()],
        };
        let pairs = [("id", "id", None), ("tag", "tag", None)];
        let plan = compute_ducklake_prune_plan(
            &left_dl,
            &right_dl,
            &snap_meta,
            SchemaMode::Evolve,
            &diff,
            Some(&pairs),
        );
        assert_eq!(plan.pruned_files, 0);
        assert!(plan.left_skip.is_empty());
        assert!(plan.right_skip.is_empty());
    }

    fn field_with_id(name: &str, dt: DataType, fid: &str) -> Field {
        let mut meta = HashMap::new();
        meta.insert("PARQUET:field_id".to_owned(), fid.to_owned());
        Field::new(name, dt, true).with_metadata(meta)
    }

    #[tokio::test]
    async fn meta_diff_resolves_parquet_field_id_renames_and_disjoint_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("m_l.parquet");
        let right_path = dir.path().join("m_r.parquet");

        let left_schema = Arc::new(Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("v", DataType::Int64, "2"),
        ]));
        let left_batch = RecordBatch::try_new(
            left_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![1, 2])),
            ],
        )
        .unwrap();
        write_parquet(&left_path, &left_batch, false);

        let right_schema = Arc::new(Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("v_renamed", DataType::Int64, "2"),
        ]));
        let right_batch = RecordBatch::try_new(
            right_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![100, 200])),
            ],
        )
        .unwrap();
        write_parquet(&right_path, &right_batch, false);

        let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

        let report = meta_diff(
            left_src.as_ref(),
            right_src.as_ref(),
            &MetaDiffOptions {
                schema_mode: SchemaMode::Strict,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(report.schema_diff.shared_columns, vec!["id", "v"]);
        let v_stats = report
            .column_stats
            .iter()
            .find(|c| c.name == "v")
            .expect("v stats present");
        assert_eq!(v_stats.left_status, StatsStatus::Exact);
        assert_eq!(v_stats.right_status, StatsStatus::Exact);
        assert_eq!(v_stats.left_min.as_deref(), Some("1"));
        assert_eq!(v_stats.left_max.as_deref(), Some("2"));
        assert_eq!(v_stats.right_min.as_deref(), Some("100"));
        assert_eq!(v_stats.right_max.as_deref(), Some("200"));
        assert_eq!(v_stats.bounds_disjoint, Some(true));
        assert!(
            report
                .findings
                .iter()
                .any(|f| f.rule_id == "meta.bounds_disjoint" && f.column.as_deref() == Some("v"))
        );
        assert!(
            !report
                .findings
                .iter()
                .any(|f| f.rule_id == "meta.unknown_stats"),
            "unexpected unknown_stats finding: {:?}",
            report.findings
        );
        assert_eq!(report.outcome, ExitOutcome::Finding);
    }

    #[tokio::test]
    async fn meta_diff_resolves_rename_plus_add_disambiguated_stats() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("reuse_l.parquet");
        let right_path = dir.path().join("reuse_r.parquet");

        let left_schema = Arc::new(Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("name", DataType::Utf8, "2"),
        ]));
        let left_batch = RecordBatch::try_new(
            left_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["alice", "bob"])),
            ],
        )
        .unwrap();
        write_parquet(&left_path, &left_batch, false);

        let right_schema = Arc::new(Schema::new(vec![
            field_with_id("id", DataType::Int64, "1"),
            field_with_id("name", DataType::Utf8, "3"),
            field_with_id("old_name", DataType::Utf8, "2"),
        ]));
        let right_batch = RecordBatch::try_new(
            right_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["fresh", "fresh"])),
                Arc::new(StringArray::from(vec!["carol", "dave"])),
            ],
        )
        .unwrap();
        write_parquet(&right_path, &right_batch, false);

        let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

        let report = meta_diff(
            left_src.as_ref(),
            right_src.as_ref(),
            &MetaDiffOptions::default(),
        )
        .await
        .unwrap();

        assert_eq!(report.schema_diff.added, vec!["name"]);
        assert_eq!(
            report.schema_diff.shared_columns,
            vec!["id", "name->old_name"]
        );
        let renamed_stats = report
            .column_stats
            .iter()
            .find(|c| c.name == "name->old_name")
            .expect("name->old_name stats present");
        assert_eq!(renamed_stats.left_status, StatsStatus::Exact);
        assert_eq!(renamed_stats.right_status, StatsStatus::Exact);
        assert_eq!(renamed_stats.left_min.as_deref(), Some("alice"));
        assert_eq!(renamed_stats.left_max.as_deref(), Some("bob"));
        assert_eq!(renamed_stats.right_min.as_deref(), Some("carol"));
        assert_eq!(renamed_stats.right_max.as_deref(), Some("dave"));
        assert_eq!(renamed_stats.bounds_disjoint, Some(true));
        assert!(
            !report
                .findings
                .iter()
                .any(|f| f.rule_id == "meta.unknown_stats")
        );
    }

    #[tokio::test]
    async fn meta_diff_rejects_colliding_renames() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("col_l.parquet");
        let right_path = dir.path().join("col_r.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(Int64Array::from(vec![30, 40])),
            ],
        )
        .unwrap();
        write_parquet(&left_path, &batch, false);
        write_parquet(&right_path, &batch, false);

        let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

        let mut renames = BTreeMap::new();
        renames.insert("b".to_owned(), "a".to_owned());

        let err = meta_diff(
            left_src.as_ref(),
            right_src.as_ref(),
            &MetaDiffOptions {
                renames,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(
            err,
            lakediff_core::LakeDiffError::InvalidContract(_)
        ));
    }

    #[test]
    fn aggregate_columns_downgrades_unindexed_and_partial_rg_coverage_to_unknown() {
        use lakediff_source::{ColumnStatsMeta, FileMeta, RowGroupMeta};

        let exact_col = |name: &str, val: &str, fval: Option<f64>| ColumnStatsMeta {
            name: name.to_owned(),
            arrow_type: if fval.is_some() {
                "Int64".to_owned()
            } else {
                "Utf8".to_owned()
            },
            null_count: Some(0),
            distinct_count: None,
            nan_count: None,
            min_display: Some(val.to_owned()),
            max_display: Some(val.to_owned()),
            min_f64: fval,
            max_f64: fval,
            min_is_exact: true,
            max_is_exact: true,
            status: StatsStatus::Exact,
            has_bloom_filter: false,
            has_column_index: false,
            has_offset_index: false,
            is_sorted_asc: false,
            compressed_bytes: 0,
        };

        // Case 1: Active unindexed file (inlined://...) downgrades all columns.
        let mixed_meta = TableSnapshotMeta {
            uri: "ducklake:sqlite:mixed.sqlite".to_owned(),
            schema_fields: vec![
                ("id".to_owned(), "Int64".to_owned()),
                ("v".to_owned(), "Int64".to_owned()),
            ],
            arrow_schema: None,
            total_rows: 2,
            total_files: 2,
            files: vec![
                FileMeta {
                    path: "part-0.parquet".to_owned(),
                    num_rows: 1,
                    num_row_groups: 1,
                    file_size_bytes: Some(128),
                    row_groups: vec![RowGroupMeta {
                        index: 0,
                        num_rows: 1,
                        total_byte_size: 128,
                        compressed_size: 128,
                        columns: vec![
                            exact_col("id", "1", Some(1.0)),
                            exact_col("v", "10", Some(10.0)),
                        ],
                    }],
                    max_estimated_page_bytes: 0,
                    max_estimated_page_column: None,
                },
                FileMeta {
                    path: "inlined://ducklake_inlined_data_1_1".to_owned(),
                    num_rows: 1,
                    num_row_groups: 1,
                    file_size_bytes: None,
                    row_groups: Vec::new(),
                    max_estimated_page_bytes: 0,
                    max_estimated_page_column: None,
                },
            ],
            max_rg_uncompressed_bytes: 0,
            est_row_bytes: 0,
            ..Default::default()
        };
        let (mixed_cols, mixed_bounds) = aggregate_columns(&mixed_meta);
        for col in &mixed_cols {
            assert_eq!(col.stats_status, StatsStatus::Unknown);
            assert!(!col.min_is_exact);
            assert!(!col.max_is_exact);
            assert_eq!(col.null_count, None);
            assert_eq!(col.min_display, None);
            assert_eq!(col.max_display, None);
            assert_eq!(mixed_bounds.get(&col.name).copied(), Some((None, None)));
        }

        // Case 2: Post-ADD COLUMN file (tag present only in File 2) downgrades tag, keeps id Exact.
        let add_col_meta = TableSnapshotMeta {
            uri: "ducklake:sqlite:add_col.sqlite".to_owned(),
            schema_fields: vec![
                ("id".to_owned(), "Int64".to_owned()),
                ("tag".to_owned(), "Utf8".to_owned()),
            ],
            arrow_schema: None,
            total_rows: 2,
            total_files: 2,
            files: vec![
                FileMeta {
                    path: "part-0.parquet".to_owned(),
                    num_rows: 1,
                    num_row_groups: 1,
                    file_size_bytes: Some(128),
                    row_groups: vec![RowGroupMeta {
                        index: 0,
                        num_rows: 1,
                        total_byte_size: 128,
                        compressed_size: 128,
                        columns: vec![exact_col("id", "1", Some(1.0))],
                    }],
                    max_estimated_page_bytes: 0,
                    max_estimated_page_column: None,
                },
                FileMeta {
                    path: "part-1.parquet".to_owned(),
                    num_rows: 1,
                    num_row_groups: 1,
                    file_size_bytes: Some(128),
                    row_groups: vec![RowGroupMeta {
                        index: 0,
                        num_rows: 1,
                        total_byte_size: 128,
                        compressed_size: 128,
                        columns: vec![
                            exact_col("id", "2", Some(2.0)),
                            exact_col("tag", "v2", None),
                        ],
                    }],
                    max_estimated_page_bytes: 0,
                    max_estimated_page_column: None,
                },
            ],
            max_rg_uncompressed_bytes: 0,
            est_row_bytes: 0,
            ..Default::default()
        };
        let (add_cols, _) = aggregate_columns(&add_col_meta);
        let id_col = add_cols.iter().find(|c| c.name == "id").unwrap();
        assert_eq!(id_col.stats_status, StatsStatus::Exact);
        assert!(id_col.min_is_exact && id_col.max_is_exact);

        let tag_col = add_cols.iter().find(|c| c.name == "tag").unwrap();
        assert_eq!(tag_col.stats_status, StatsStatus::Unknown);
        assert!(!tag_col.min_is_exact);
        assert!(!tag_col.max_is_exact);
        assert_eq!(tag_col.null_count, None);
        assert_eq!(tag_col.min_display, None);
        assert_eq!(tag_col.max_display, None);
    }

    #[test]
    fn check_bounds_disjoint_rejects_mismatched_scaled_or_temporal_types() {
        let mk = |arrow_type: &str| InspectColumnSummary {
            name: "c".to_owned(),
            arrow_type: arrow_type.to_owned(),
            null_count: Some(0),
            distinct_count: None,
            nan_count: Some(0),
            min_display: Some("1".to_owned()),
            max_display: Some("2".to_owned()),
            min_is_exact: true,
            max_is_exact: true,
            stats_status: StatsStatus::Exact,
            has_bloom_filter: false,
            has_column_index: false,
            has_offset_index: false,
            is_sorted_asc: false,
        };

        let ts_sec = mk("Timestamp(Second, None)");
        let ts_us = mk("Timestamp(Microsecond, None)");
        assert_eq!(
            check_bounds_disjoint(
                Some(&ts_sec),
                Some(&ts_us),
                Some((Some(1.0), Some(2.0))),
                Some((Some(10.0), Some(20.0))),
            ),
            None
        );

        let d32 = mk("Date32");
        let d64 = mk("Date64");
        assert_eq!(
            check_bounds_disjoint(
                Some(&d32),
                Some(&d64),
                Some((Some(1.0), Some(2.0))),
                Some((Some(10.0), Some(20.0))),
            ),
            None
        );

        let dec2 = mk("Decimal128(10, 2)");
        let dec4 = mk("Decimal128(10, 4)");
        assert_eq!(
            check_bounds_disjoint(
                Some(&dec2),
                Some(&dec4),
                Some((Some(1.0), Some(2.0))),
                Some((Some(10.0), Some(20.0))),
            ),
            None
        );

        let i32_col = mk("Int32");
        let i64_col = mk("Int64");
        assert_eq!(
            check_bounds_disjoint(
                Some(&i32_col),
                Some(&i64_col),
                Some((Some(1.0), Some(2.0))),
                Some((Some(10.0), Some(20.0))),
            ),
            Some(true)
        );
    }

    #[test]
    fn resolve_effective_ignore_columns_validates_and_filters() {
        let all = vec![
            "id".to_owned(),
            "a".to_owned(),
            "b".to_owned(),
            "c".to_owned(),
        ];
        let keys = vec!["id".to_owned()];

        let empty_renames = BTreeMap::new();
        let ign =
            resolve_effective_ignore_columns(&all, &[], &["c".to_owned()], &keys, &empty_renames)
                .unwrap();
        assert_eq!(ign, vec!["c"]);

        let sel = vec!["id".to_owned(), "a".to_owned()];
        let eff = resolve_effective_ignore_columns(&all, &sel, &[], &keys, &empty_renames).unwrap();
        assert_eq!(eff, vec!["b", "c"]);

        let overlap =
            resolve_effective_ignore_columns(&all, &sel, &["a".to_owned()], &keys, &empty_renames);
        assert!(matches!(overlap, Err(LakeDiffError::InvalidContract(_))));

        let missing_key =
            resolve_effective_ignore_columns(&all, &["a".to_owned()], &[], &keys, &empty_renames);
        assert!(matches!(
            missing_key,
            Err(LakeDiffError::InvalidContract(_))
        ));

        let unknown_sel = resolve_effective_ignore_columns(
            &all,
            &["id".to_owned(), "nope".to_owned()],
            &[],
            &keys,
            &empty_renames,
        );
        assert!(matches!(
            unknown_sel,
            Err(LakeDiffError::InvalidContract(_))
        ));

        let mut renames = BTreeMap::new();
        renames.insert("b".to_owned(), "a".to_owned());
        let with_rename =
            resolve_effective_ignore_columns(&all, &sel, &[], &keys, &renames).unwrap();
        assert_eq!(with_rename, vec!["c"]);
    }

    #[test]
    fn diff_kv_metadata_and_page_rss_hazard() {
        let mut left = BTreeMap::new();
        left.insert("same".to_owned(), vec!["1".to_owned()]);
        left.insert("changed".to_owned(), vec!["a".to_owned()]);
        left.insert("removed".to_owned(), vec!["x".to_owned()]);
        left.insert("ARROW:schema".to_owned(), vec!["base64-left".to_owned()]);

        let mut right = BTreeMap::new();
        right.insert("same".to_owned(), vec!["1".to_owned()]);
        right.insert("changed".to_owned(), vec!["b".to_owned()]);
        right.insert("added".to_owned(), vec!["y".to_owned()]);

        let diff = diff_kv_metadata(&left, &right);
        assert_eq!(diff.len(), 3);
        assert_eq!(diff[0].key, "added");
        assert_eq!(diff[0].left_values, Vec::<String>::new());
        assert_eq!(diff[0].right_values, vec!["y"]);
        assert_eq!(diff[1].key, "changed");
        assert_eq!(diff[1].left_values, vec!["a"]);
        assert_eq!(diff[1].right_values, vec!["b"]);
        assert_eq!(diff[2].key, "removed");
        assert_eq!(diff[2].left_values, vec!["x"]);
        assert_eq!(diff[2].right_values, Vec::<String>::new());

        let meta_ok = TableSnapshotMeta {
            max_estimated_page_bytes: 1024,
            max_estimated_page_column: Some("blob".to_owned()),
            ..Default::default()
        };
        assert!(check_page_rss_hazard(&meta_ok, 1024, None).is_none());

        let meta_big = TableSnapshotMeta {
            max_estimated_page_bytes: 2048,
            max_estimated_page_column: Some("blob".to_owned()),
            ..Default::default()
        };
        let finding = check_page_rss_hazard(&meta_big, 1024, Some("left")).unwrap();
        assert_eq!(finding.rule_id, "page_rss_hazard");
        assert_eq!(finding.severity, Severity::Warning);
        assert_eq!(finding.column.as_deref(), Some("blob"));
        assert!(finding.message.contains("left:"));
    }

    #[tokio::test]
    async fn meta_diff_select_columns_scopes_schema_and_stats() {
        let dir = tempfile::tempdir().unwrap();
        let left_path = dir.path().join("left.parquet");
        let right_path = dir.path().join("right.parquet");

        let left_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("keep", DataType::Int64, false),
            Field::new("drop_me", DataType::Utf8, false),
        ]));
        let right_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("keep", DataType::Int64, false),
            Field::new("drop_me", DataType::Int64, false),
        ]));

        let left_batch = RecordBatch::try_new(
            left_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(StringArray::from(vec!["x", "y"])),
            ],
        )
        .unwrap();
        let right_batch = RecordBatch::try_new(
            right_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(Int64Array::from(vec![100, 200])),
            ],
        )
        .unwrap();

        write_parquet(&left_path, &left_batch, false);
        write_parquet(&right_path, &right_batch, false);

        let left_src = open_source(left_path.to_str().unwrap()).await.unwrap();
        let right_src = open_source(right_path.to_str().unwrap()).await.unwrap();

        let report = meta_diff(
            left_src.as_ref(),
            right_src.as_ref(),
            &MetaDiffOptions {
                schema_mode: SchemaMode::Strict,
                select_columns: vec!["id".to_owned(), "keep".to_owned()],
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(report.outcome, ExitOutcome::Clean);
        assert!(report.schema_diff.changed.is_empty());
        assert_eq!(report.column_stats.len(), 2);
    }
}
