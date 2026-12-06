use std::collections::BTreeMap;

use lakediff_core::drift::{DriftStatus, NumericDriftMetrics};
use lakediff_core::schema::{SchemaDiff, SchemaMode};
use lakediff_core::vector_drift::{StitchingStatus, Sw2Report};
use lakediff_core::{LakeDiffError, Result};
use lakediff_source::StatsStatus;
use lakediff_source::traits::PageSkipSummary;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExitOutcome {
    Clean,
    Finding,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Finding {
    pub rule_id: String,
    pub severity: Severity,
    pub column: Option<String>,
    pub message: String,
    pub location: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectColumnSummary {
    pub name: String,
    pub arrow_type: String,
    pub null_count: Option<u64>,
    pub distinct_count: Option<u64>,
    pub nan_count: Option<u64>,
    pub min_display: Option<String>,
    pub max_display: Option<String>,
    pub min_is_exact: bool,
    pub max_is_exact: bool,
    pub stats_status: StatsStatus,
    pub has_bloom_filter: bool,
    pub has_column_index: bool,
    pub has_offset_index: bool,
    pub is_sorted_asc: bool,
}

/// Key/value metadata difference entry between left and right snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetadataDiffEntry {
    pub key: String,
    pub left_values: Vec<String>,
    pub right_values: Vec<String>,
}

/// One `(from_val -> to_val)` transition entry for a modified column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionPair {
    pub from_val: String,
    pub to_val: String,
    pub count: u64,
    pub pct_of_modified: f64,
}

/// Per-column transition matrix summary across modified rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnTransitionSummary {
    pub column: String,
    pub total_modified: u64,
    pub pairs: Vec<TransitionPair>,
    #[serde(default)]
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectReport {
    pub uri: String,
    pub total_files: usize,
    pub total_rows: u64,
    pub total_bytes: u64,
    pub total_row_groups: usize,
    #[serde(default)]
    pub max_estimated_page_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_estimated_page_column: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub file_kv_metadata: BTreeMap<String, Vec<String>>,
    pub columns: Vec<InspectColumnSummary>,
    pub findings: Vec<Finding>,
    pub outcome: ExitOutcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnStatsDiff {
    pub name: String,
    pub left_status: StatsStatus,
    pub right_status: StatsStatus,
    pub left_min: Option<String>,
    pub left_max: Option<String>,
    pub right_min: Option<String>,
    pub right_max: Option<String>,
    pub left_null_count: Option<u64>,
    pub right_null_count: Option<u64>,
    pub bounds_disjoint: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaDiffReport {
    pub left_uri: String,
    pub right_uri: String,
    pub schema_mode: SchemaMode,
    pub left_files: usize,
    pub right_files: usize,
    pub left_rows: u64,
    pub right_rows: u64,
    pub left_bytes: u64,
    pub right_bytes: u64,
    pub schema_diff: SchemaDiff,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metadata_diff: Vec<MetadataDiffEntry>,
    pub column_stats: Vec<ColumnStatsDiff>,
    pub findings: Vec<Finding>,
    pub outcome: ExitOutcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleResult {
    pub rule_id: String,
    pub column: Option<String>,
    pub passed: bool,
    pub failed_count: u64,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnDriftReport {
    pub column: String,
    pub status: DriftStatus,
    pub numeric: Option<NumericDriftMetrics>,
    pub baseline_ndv: Option<f64>,
    pub current_ndv: Option<f64>,
    pub ndv_change_pct: Option<f64>,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckReport {
    pub uri: String,
    pub baseline_uri: Option<String>,
    pub contract_path: Option<String>,
    pub total_rows: u64,
    pub total_files: usize,
    pub unique_spill_triggered: bool,
    #[serde(default)]
    pub canonicalized_float_count: u64,
    #[serde(default)]
    pub memory_limit_resolved_bytes: usize,
    #[serde(default)]
    pub memory_limit_source: String,
    pub rules: Vec<RuleResult>,
    pub drift: BTreeMap<String, ColumnDriftReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vector_drift: Vec<VectorDriftReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stitching_drift: Vec<StitchingDriftReport>,
    pub findings: Vec<Finding>,
    pub outcome: ExitOutcome,
}

/// Per-column vector distribution drift report (`sw2_64_rademacher`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorDriftReport {
    pub column: String,
    pub status: DriftStatus,
    pub dim: Option<usize>,
    pub baseline_count: u64,
    pub current_count: u64,
    pub baseline_null_count: u64,
    pub current_null_count: u64,
    pub baseline_zero_count: u64,
    pub current_zero_count: u64,
    pub baseline_nan_count: u64,
    pub current_nan_count: u64,
    pub dim_mismatch_rows: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sw2: Option<Sw2Report>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Cross-modal vector-tabular stitching drift report (`arXiv:2609.22149`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchingDriftReport {
    pub vector_column: String,
    pub tabular_column: String,
    pub status: StitchingStatus,
    pub cjsd_bits: f64,
    pub mi_corr_left: f64,
    pub mi_corr_right: f64,
    pub n_left: u64,
    pub n_right: u64,
    pub active_cells: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Per-column vector diff summary for Tier 2 primary-key diffs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorDiffSummary {
    pub column: String,
    pub matched_pairs: u64,
    pub within_tolerance_pairs: u64,
    pub drifted_pairs: u64,
    pub zero_vector_pairs: u64,
    pub nan_vector_pairs: u64,
    pub dim_mismatch_rows: u64,
    pub mean_cosine_distance: f64,
    pub max_cosine_distance: f64,
    pub max_norm_rel_delta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sw2: Option<Sw2Report>,
}

/// Duplicate primary key handling policy during Tier 2 diff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnDupPolicy {
    #[default]
    Error,
    Warn,
    Match,
}

/// Mode used for Tier 2 per-column modification attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttributionMode {
    Exact,
    Sampled,
}

/// Diff tolerance threshold gating `ExitOutcome::Clean` vs `ExitOutcome::Finding`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
pub enum MaxDiffThreshold {
    Count(u64),
    Percent(f64),
}

impl MaxDiffThreshold {
    /// Parse `--max-diff <N|P%>` syntax, rejecting negative, non-finite, or out-of-range values.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(LakeDiffError::InvalidContract(
                "max-diff threshold cannot be empty".to_owned(),
            ));
        }
        if let Some(pct_str) = trimmed.strip_suffix('%') {
            let pct_str = pct_str.trim();
            if pct_str.is_empty() || pct_str.starts_with('-') || pct_str.starts_with('+') {
                return Err(LakeDiffError::InvalidContract(format!(
                    "invalid max-diff percentage `{raw}`"
                )));
            }
            let pct = pct_str.parse::<f64>().map_err(|err| {
                LakeDiffError::InvalidContract(format!(
                    "invalid max-diff percentage `{raw}`: {err}"
                ))
            })?;
            if !pct.is_finite() || !(0.0..=100.0).contains(&pct) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "max-diff percentage `{raw}` must be finite and within 0%..=100%"
                )));
            }
            let normalized = if pct == 0.0 { 0.0 } else { pct };
            Ok(Self::Percent(normalized))
        } else {
            let count = trimmed.parse::<u64>().map_err(|err| {
                LakeDiffError::InvalidContract(format!("invalid max-diff count `{raw}`: {err}"))
            })?;
            Ok(Self::Count(count))
        }
    }

    /// Return `true` if `total_diffs` strictly exceeds this threshold relative to `total_rows`.
    #[must_use]
    pub fn exceeds(self, total_diffs: u64, total_rows: u64) -> bool {
        match self {
            Self::Count(limit) => total_diffs > limit,
            Self::Percent(pct) => {
                if total_rows == 0 {
                    total_diffs > 0
                } else {
                    let observed_pct = (total_diffs as f64 / total_rows as f64) * 100.0;
                    observed_pct > pct
                }
            }
        }
    }
}

/// Classification of one hydrated sample row in a [`DiffReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleKind {
    Added,
    Removed,
    Modified,
}

/// Bounded Phase-2 sample row attached to a [`DiffReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffSample {
    pub kind: SampleKind,
    pub key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pk_hash: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub changed_columns: BTreeMap<String, (String, String)>,
}

/// Per-column attribution detail with match rate, null transitions, and numeric delta stats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnAttributionDetail {
    pub column: String,
    pub modified_count: u64,
    pub denominator: u64,
    pub match_pct: f64,
    pub null_to_val: u64,
    pub val_to_null: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_delta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_abs_delta: Option<f64>,
}

/// Concentrated data slice identified via Adtributor JS-surprise scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentAttribution {
    pub kind: SampleKind,
    pub column: String,
    pub value: String,
    pub segment_count: u64,
    pub support_pct: f64,
    pub baseline_pct: f64,
    pub lift: f64,
    pub js_surprise: f64,
}

/// Complete Tier 2 primary-key diff report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffReport {
    pub left_uri: String,
    pub right_uri: String,
    pub against_snap: Option<String>,
    pub key_columns: Vec<String>,
    pub schema_mode: SchemaMode,
    pub left_files: usize,
    pub right_files: usize,
    pub left_rows: u64,
    pub right_rows: u64,
    pub added: u64,
    pub removed: u64,
    pub modified: u64,
    #[serde(default)]
    pub within_tolerance_rows: u64,
    #[serde(default)]
    pub exported_diff_path: Option<String>,
    #[serde(default)]
    pub exported_diff_rows: u64,
    pub pruned_files: usize,
    #[serde(default)]
    pub pruned_row_groups: usize,
    pub pruned_rows: u64,
    #[serde(default)]
    pub scan_path: String,
    #[serde(default)]
    pub memory_limit_resolved_bytes: usize,
    #[serde(default)]
    pub memory_limit_source: String,
    pub spill_triggered: bool,
    pub l2_spill_triggered: bool,
    pub duplicate_pk_count: u64,
    #[serde(default)]
    pub left_duplicate_pk_count: u64,
    #[serde(default)]
    pub right_duplicate_pk_count: u64,
    pub canonicalized_float_count: u64,
    pub baseline_hash_only: bool,
    pub schema_diff: SchemaDiff,
    pub attribution_mode: AttributionMode,
    pub column_attribution: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub column_attribution_details: Vec<ColumnAttributionDetail>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segment_attribution: Vec<SegmentAttribution>,
    pub samples: Vec<DiffSample>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metadata_diff: Vec<MetadataDiffEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pruning_disabled_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expect_results: Vec<RuleResult>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shapley_attributions: Vec<lakediff_core::shapley::DimensionAttributionReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transition_matrix: Vec<ColumnTransitionSummary>,
    #[serde(default)]
    pub keyless: bool,
    #[serde(default)]
    pub iblt_fast_path: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_skip: Option<PageSkipSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vector_diff: Vec<VectorDiffSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triage_pack_path: Option<String>,
    #[serde(default)]
    pub triage_pack_rows: u64,
    pub findings: Vec<Finding>,
    pub outcome: ExitOutcome,
}

/// Report produced by writing a `24 B/row` `LKDFSNAP` `.snap` baseline file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotReport {
    pub output_path: String,
    pub source_uri: String,
    pub key_columns: Vec<String>,
    pub row_count: u64,
    pub file_count: usize,
    pub schema_fingerprint: String,
    pub key_fingerprint: String,
    pub canonicalized_float_count: u64,
    #[serde(default)]
    pub memory_limit_resolved_bytes: usize,
    #[serde(default)]
    pub memory_limit_source: String,
    pub findings: Vec<Finding>,
    pub outcome: ExitOutcome,
}

/// Per-table execution status inside a [`SuiteReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuiteTableStatus {
    Clean,
    Finding,
    MissingLeft,
    MissingRight,
    Error,
}

/// Per-table result entry inside a [`SuiteReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteTableReport {
    pub name: String,
    pub left_uri: String,
    pub right_uri: String,
    pub status: SuiteTableStatus,
    pub outcome: ExitOutcome,
    pub added: u64,
    pub removed: u64,
    pub modified: u64,
    #[serde(default)]
    pub within_tolerance_rows: u64,
    #[serde(default)]
    pub pruned_files: usize,
    #[serde(default)]
    pub pruned_row_groups: usize,
    #[serde(default)]
    pub contract_passed: Option<bool>,
    #[serde(default)]
    pub top_changed_columns: Vec<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub diff_report: Option<Box<DiffReport>>,
    #[serde(default)]
    pub check_report: Option<Box<CheckReport>>,
}

/// Aggregated multi-table suite report across a `lakediff suite` run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteReport {
    pub left_root: String,
    pub right_root: String,
    pub config_path: String,
    pub tables_total: usize,
    pub tables_clean: usize,
    pub tables_with_findings: usize,
    pub tables_errored: usize,
    pub total_added: u64,
    pub total_removed: u64,
    pub total_modified: u64,
    #[serde(default)]
    pub total_within_tolerance: u64,
    pub tables: Vec<SuiteTableReport>,
    pub findings: Vec<Finding>,
    pub outcome: ExitOutcome,
    #[serde(default)]
    pub memory_limit_resolved_bytes: usize,
    #[serde(default)]
    pub memory_limit_source: String,
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;

    #[test]
    fn max_diff_threshold_parse_and_exceeds() {
        assert_eq!(
            MaxDiffThreshold::parse("0").unwrap(),
            MaxDiffThreshold::Count(0)
        );
        assert_eq!(
            MaxDiffThreshold::parse(" 42 ").unwrap(),
            MaxDiffThreshold::Count(42)
        );
        assert_eq!(
            MaxDiffThreshold::parse("0.5%").unwrap(),
            MaxDiffThreshold::Percent(0.5)
        );
        assert_eq!(
            MaxDiffThreshold::parse("100%").unwrap(),
            MaxDiffThreshold::Percent(100.0)
        );

        for bad in [
            "", "-1", "1.5", "%", "-0.1%", "100.01%", "NaN%", "inf%", "-inf%", "+5%", "abc",
        ] {
            assert!(
                matches!(
                    MaxDiffThreshold::parse(bad),
                    Err(LakeDiffError::InvalidContract(_))
                ),
                "expected InvalidContract for `{bad}`"
            );
        }

        let half_pct = MaxDiffThreshold::Percent(0.5);
        assert!(!half_pct.exceeds(5, 1000));
        assert!(half_pct.exceeds(6, 1000));
        assert!(!MaxDiffThreshold::Percent(0.0).exceeds(0, 0));
        assert!(MaxDiffThreshold::Percent(100.0).exceeds(1, 0));
        assert!(!MaxDiffThreshold::Percent(100.0).exceeds(20, 20));
        assert!(MaxDiffThreshold::Count(0).exceeds(1, 20));
        assert!(!MaxDiffThreshold::Count(0).exceeds(0, 20));
    }
}
