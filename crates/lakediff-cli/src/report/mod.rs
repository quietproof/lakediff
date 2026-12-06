pub(crate) mod agent_brief;
pub(crate) mod json;
pub(crate) mod markdown;
pub(crate) mod sarif;
pub(crate) mod term;

use lakediff_core::Result;
use lakediff_core::drift::DriftStatus;
use lakediff_core::schema::{SchemaCompat, SchemaMode};
use lakediff_core::shapley::{ShapleyMetric, SliceAttributionResult};
use lakediff_engine::report::{
    AttributionMode, CheckReport, DiffReport, DuplicateKeySample, ExitOutcome, Finding, HashReport,
    InspectReport, MetaDiffReport, MetadataDiffEntry, RuleResult, SampleKind, SnapshotReport,
    SuiteReport, TransitionPair, VectorDiffSummary, VectorDriftReport,
};
use lakediff_engine::{InitReport, InitTableSuggestion};
use lakediff_source::StatsStatus;

use crate::cli::OutputFormat;

/// Unified report payload produced by any `lakediff` subcommand.
#[derive(Debug, Clone)]
pub(crate) enum ReportPayload {
    Inspect(InspectReport),
    MetaDiff(MetaDiffReport),
    Diff(Box<DiffReport>),
    Check(CheckReport),
    Snapshot(SnapshotReport),
    Suite(Box<SuiteReport>),
    Init(Box<InitReport>),
    Hash(Box<HashReport>),
}

impl ReportPayload {
    pub(crate) fn outcome(&self) -> ExitOutcome {
        match self {
            Self::Inspect(r) => r.outcome,
            Self::MetaDiff(r) => r.outcome,
            Self::Diff(r) => r.outcome,
            Self::Check(r) => r.outcome,
            Self::Snapshot(r) => r.outcome,
            Self::Suite(r) => r.outcome,
            Self::Init(r) => r.outcome,
            Self::Hash(r) => r.outcome,
        }
    }

    pub(crate) fn findings(&self) -> &[Finding] {
        match self {
            Self::Inspect(r) => &r.findings,
            Self::MetaDiff(r) => &r.findings,
            Self::Diff(r) => &r.findings,
            Self::Check(r) => &r.findings,
            Self::Snapshot(r) => &r.findings,
            Self::Suite(r) => &r.findings,
            Self::Init(r) => &r.findings,
            Self::Hash(r) => &r.findings,
        }
    }

    pub(crate) fn default_uri(&self) -> &str {
        match self {
            Self::Inspect(r) => &r.uri,
            Self::MetaDiff(r) => &r.right_uri,
            Self::Diff(r) => &r.right_uri,
            Self::Check(r) => &r.uri,
            Self::Snapshot(r) => &r.source_uri,
            Self::Suite(r) => &r.right_root,
            Self::Init(r) => &r.target_uri,
            Self::Hash(r) => &r.uri,
        }
    }
}

/// Sanitize untrusted strings for terminal and Markdown display by stripping ANSI
/// escape sequences (CSI/OSC) and escaping control characters.
pub(crate) fn sanitize_display(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();

    while let Some(c) = chars.next() {
        match c {
            '\x1b' => match chars.peek().copied() {
                // CSI sequence: ESC [ <params> <intermediates> <final>
                Some('[') => {
                    chars.next();
                    while let Some(&next) = chars.peek() {
                        chars.next();
                        if ('@'..='~').contains(&next) {
                            break;
                        }
                        if !(' '..='?').contains(&next) {
                            break;
                        }
                    }
                }
                // OSC sequence: ESC ] ... (BEL | ST)
                Some(']') => {
                    chars.next();
                    while let Some(next) = chars.next() {
                        if next == '\x07' || next == '\u{009C}' {
                            break;
                        }
                        if next == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                // Bare ESC
                _ => out.push_str("\\x1b"),
            },
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if c.is_control() => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{{{:04X}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Render a [`ReportPayload`] into the requested [`OutputFormat`].
pub(crate) fn render(payload: &ReportPayload, format: OutputFormat) -> Result<String> {
    match format {
        OutputFormat::Term => Ok(term::render(payload)),
        OutputFormat::Json => json::render(payload),
        OutputFormat::Markdown => Ok(markdown::render(payload)),
        OutputFormat::Sarif => sarif::render(payload),
        OutputFormat::AgentBrief => agent_brief::render(payload),
    }
}

/// Compact `{"k": v, ...} x count` rendering of duplicate key samples (values are exact JSON).
pub(super) fn duplicate_sample_lines(samples: &[DuplicateKeySample]) -> Vec<String> {
    samples
        .iter()
        .map(|s| {
            let key = if s.key.0.is_empty() {
                s.pk_hash.clone().unwrap_or_else(|| "?".to_owned())
            } else {
                serde_json::to_string(&s.key).unwrap_or_default()
            };
            format!("{} x{}", sanitize_display(&key), s.count)
        })
        .collect()
}

pub(super) fn fmt_yes_no(v: bool) -> &'static str {
    if v { "yes" } else { "no" }
}

pub(super) fn fmt_stats_status(status: StatsStatus) -> &'static str {
    match status {
        StatsStatus::Exact => "Exact",
        StatsStatus::Truncated => "Truncated",
        StatsStatus::NanContaminated => "NaN-Contaminated",
        StatsStatus::Unknown => "Unknown",
    }
}

pub(super) fn fmt_schema_mode(mode: SchemaMode) -> &'static str {
    match mode {
        SchemaMode::Evolve => "evolve",
        SchemaMode::Intersect => "intersect",
        SchemaMode::Strict => "strict",
    }
}

pub(super) fn fmt_compat(compat: SchemaCompat) -> &'static str {
    match compat {
        SchemaCompat::Exact => "Exact",
        SchemaCompat::RepresentationDiff => "RepresentationDiff",
        SchemaCompat::Widening => "Widening",
        SchemaCompat::LossyNumeric => "LossyNumeric",
        SchemaCompat::TimezoneMismatch => "TimezoneMismatch",
        SchemaCompat::Incompatible => "Incompatible",
    }
}

pub(super) fn fmt_attribution_mode(mode: AttributionMode) -> &'static str {
    match mode {
        AttributionMode::Exact => "exact",
        AttributionMode::Sampled => "sampled",
    }
}

pub(super) fn fmt_sample_kind(kind: SampleKind) -> &'static str {
    match kind {
        SampleKind::Added => "added",
        SampleKind::Removed => "removed",
        SampleKind::Modified => "modified",
    }
}

pub(super) fn fmt_opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "-".to_owned(), |n| n.to_string())
}

pub(super) fn format_memory_bytes(bytes: usize) -> String {
    const GIB: usize = 1024 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;
    const KIB: usize = 1024;

    if bytes.is_multiple_of(GIB) {
        format!("{} GiB ({bytes} bytes)", bytes / GIB)
    } else if bytes.is_multiple_of(MIB) {
        format!("{} MiB ({bytes} bytes)", bytes / MIB)
    } else if bytes.is_multiple_of(KIB) {
        format!("{} KiB ({bytes} bytes)", bytes / KIB)
    } else {
        format!("{bytes} bytes")
    }
}

pub(super) fn fmt_opt_f64(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_owned(), |n| format!("{n:.4}"))
}

pub(super) fn fmt_shapley_metric(metric: ShapleyMetric) -> &'static str {
    match metric {
        ShapleyMetric::Count => "count",
        ShapleyMetric::Sum => "sum",
        ShapleyMetric::Avg => "avg",
        ShapleyMetric::PopVariance => "pop_variance",
    }
}

pub(super) fn vector_drift_rows(
    entries: &[VectorDriftReport],
    fmt_status: fn(DriftStatus) -> &'static str,
) -> Vec<Vec<String>> {
    entries
        .iter()
        .map(|v| {
            let (metric, estimate, bounds) = match &v.sw2 {
                Some(sw2) => (
                    sw2.metric_name.clone(),
                    format!("{:.6}", sw2.estimate),
                    format!("[{:.6}, {:.6}]", sw2.lower_bound, sw2.upper_bound),
                ),
                None => ("-".to_owned(), "-".to_owned(), "-".to_owned()),
            };
            vec![
                v.column.clone(),
                fmt_status(v.status).to_owned(),
                v.dim.map_or_else(|| "-".to_owned(), |d| d.to_string()),
                metric,
                estimate,
                bounds,
                v.reason.as_deref().unwrap_or("-").to_owned(),
            ]
        })
        .collect()
}

pub(super) fn vector_diff_rows(entries: &[VectorDiffSummary]) -> Vec<Vec<String>> {
    entries
        .iter()
        .map(|v| {
            let sw2_str = match &v.sw2 {
                Some(sw2) => format!(
                    "{}: {:.6} [{:.6}, {:.6}]",
                    sw2.metric_name, sw2.estimate, sw2.lower_bound, sw2.upper_bound
                ),
                None => "-".to_owned(),
            };
            vec![
                v.column.clone(),
                v.matched_pairs.to_string(),
                v.within_tolerance_pairs.to_string(),
                v.drifted_pairs.to_string(),
                format!("{:.6}", v.mean_cosine_distance),
                format!("{:.6}", v.max_cosine_distance),
                format!("{:.6}", v.max_norm_rel_delta),
                sw2_str,
            ]
        })
        .collect()
}

pub(super) fn init_table_rows(tables: &[InitTableSuggestion]) -> Vec<Vec<String>> {
    tables
        .iter()
        .map(|t| {
            vec![
                t.name.clone(),
                t.path.clone(),
                t.row_count.to_string(),
                fmt_yes_no(t.keyless).to_owned(),
                if t.key_columns.is_empty() {
                    "-".to_owned()
                } else {
                    t.key_columns.join(", ")
                },
                if t.vector_columns.is_empty() {
                    "-".to_owned()
                } else {
                    t.vector_columns.join(", ")
                },
                if t.suspected_binary_vector_columns.is_empty() {
                    "-".to_owned()
                } else {
                    t.suspected_binary_vector_columns.join(", ")
                },
                t.contract_path.as_deref().unwrap_or("-").to_owned(),
            ]
        })
        .collect()
}

pub(super) fn metadata_diff_rows(entries: &[MetadataDiffEntry]) -> Vec<Vec<String>> {
    entries
        .iter()
        .map(|e| {
            vec![
                e.key.clone(),
                if e.left_values.is_empty() {
                    "-".to_owned()
                } else {
                    e.left_values.join(", ")
                },
                if e.right_values.is_empty() {
                    "-".to_owned()
                } else {
                    e.right_values.join(", ")
                },
            ]
        })
        .collect()
}

pub(super) fn expect_result_rows(results: &[RuleResult]) -> Vec<Vec<String>> {
    results
        .iter()
        .map(|r| {
            vec![
                r.rule_id.clone(),
                r.column.as_deref().unwrap_or("-").to_owned(),
                if r.passed { "PASS" } else { "FAIL" }.to_owned(),
                r.failed_count.to_string(),
                r.message.clone(),
            ]
        })
        .collect()
}

pub(super) fn shapley_slice_rows(slices: &[SliceAttributionResult]) -> Vec<Vec<String>> {
    slices
        .iter()
        .map(|s| {
            vec![
                s.slice_key.clone(),
                format!("{:.4}", s.contribution),
                s.left_count.to_string(),
                s.right_count.to_string(),
                fmt_opt_f64(s.rate_effect),
                fmt_opt_f64(s.mix_effect),
            ]
        })
        .collect()
}

pub(super) fn transition_pair_rows(pairs: &[TransitionPair]) -> Vec<Vec<String>> {
    pairs
        .iter()
        .map(|p| {
            vec![
                p.from_val.clone(),
                p.to_val.clone(),
                p.count.to_string(),
                format!("{:.2}%", p.pct_of_modified),
            ]
        })
        .collect()
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use lakediff_engine::report::{ExitOutcome, Finding, Severity, SuiteReport};

    use super::{ReportPayload, sanitize_display};

    #[test]
    fn sanitize_display_strips_ansi_and_escapes_controls() {
        assert_eq!(sanitize_display("\x1b[31mred\x1b[0m"), "red");
        assert_eq!(
            sanitize_display("\x1b]8;;https://evil.test\x07link\x1b]8;;\x07"),
            "link"
        );
        assert_eq!(sanitize_display("\x1b]0;title\x1b\\body"), "body");
        assert_eq!(sanitize_display("bare\x1besc"), "bare\\x1besc");
        assert_eq!(sanitize_display("a\nb\rc\td\0e"), "a\\nb\\rc\\td\\0e");
        assert_eq!(
            sanitize_display("c0\x01c1\u{0085}"),
            "c0\\u{0001}c1\\u{0085}"
        );
        assert_eq!(sanitize_display("café 🚀"), "café 🚀");
    }

    #[test]
    fn report_payload_suite_accessors_match_report() {
        let suite = SuiteReport {
            tables_skipped: 0,
            as_of: None,
            failures: Vec::new(),
            left_root: "s3://bucket/v1".to_owned(),
            right_root: "s3://bucket/v2".to_owned(),
            config_path: "suite.toml".to_owned(),
            tables_total: 1,
            tables_clean: 0,
            tables_with_findings: 1,
            tables_errored: 0,
            total_added: 2,
            total_removed: 0,
            total_modified: 1,
            total_within_tolerance: 3,
            tables: vec![],
            findings: vec![Finding {
                rule_id: "diff.row_changes".to_owned(),
                severity: Severity::Warning,
                column: None,
                message: "changes found".to_owned(),
                location: Some("s3://bucket/v2/orders".to_owned()),
            }],
            outcome: ExitOutcome::Finding,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
        };
        let payload = ReportPayload::Suite(Box::new(suite));
        assert_eq!(payload.outcome(), ExitOutcome::Finding);
        assert_eq!(payload.findings().len(), 1);
        assert_eq!(payload.default_uri(), "s3://bucket/v2");
    }
}

#[cfg(test)]
pub(crate) mod fixtures {
    use std::collections::BTreeMap;

    use lakediff_core::schema::{SchemaDiff, SchemaMode};
    use lakediff_engine::report::{
        AttributionMode, CheckReport, DiffReport, ExitOutcome, SuiteTableReport, SuiteTableStatus,
    };

    pub(crate) fn base_diff_report() -> DiffReport {
        DiffReport {
            left_uri: "left.parquet".to_owned(),
            right_uri: "right.parquet".to_owned(),
            against_snap: None,
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 100,
            right_rows: 100,
            added: 0,
            removed: 0,
            modified: 0,
            within_tolerance_rows: 0,
            exported_diff_path: None,
            exported_diff_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 0,
            pruned_rows: 0,
            scan_path: "path_a".to_owned(),
            memory_limit_resolved_bytes: 256 * 1024 * 1024,
            memory_limit_source: "default".to_owned(),
            spill_triggered: false,
            l2_spill_triggered: false,
            duplicate_pk_count: 0,
            left_duplicate_pk_count: 0,
            right_duplicate_pk_count: 0,
            left_duplicate_pk_samples: Vec::new(),
            right_duplicate_pk_samples: Vec::new(),
            left_duplicate_stats: None,
            right_duplicate_stats: None,
            canonicalized_float_count: 0,
            baseline_hash_only: false,
            schema_diff: SchemaDiff::default(),
            attribution_mode: AttributionMode::Exact,
            column_attribution: BTreeMap::new(),
            column_attribution_details: Vec::new(),
            segment_attribution: Vec::new(),
            samples: Vec::new(),
            metadata_diff: Vec::new(),
            pruning_disabled_reason: None,
            expect_results: Vec::new(),
            shapley_attributions: Vec::new(),
            transition_matrix: Vec::new(),
            keyless: false,
            iblt_fast_path: false,
            page_skip: None,
            vector_diff: Vec::new(),
            triage_pack_path: None,
            triage_pack_rows: 0,
            dirty_keys_path: None,
            dirty_key_count: None,
            findings: Vec::new(),
            outcome: ExitOutcome::Clean,
        }
    }

    pub(crate) fn base_suite_table() -> SuiteTableReport {
        SuiteTableReport {
            name: "users".to_owned(),
            left_uri: "v1/users".to_owned(),
            right_uri: "v2/users".to_owned(),
            status: SuiteTableStatus::Clean,
            outcome: ExitOutcome::Clean,
            added: 0,
            removed: 0,
            modified: 0,
            within_tolerance_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 0,
            contract_passed: Some(true),
            top_changed_columns: vec![],
            error: None,
            diff_report: None,
            check_report: None,
            dirty_keys_path: None,
            dirty_key_count: None,
        }
    }

    pub(crate) fn base_check_report() -> CheckReport {
        CheckReport {
            uri: "data.parquet".to_owned(),
            baseline_uri: None,
            contract_path: None,
            total_files: 1,
            total_rows: 10,
            unique_spill_triggered: false,
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            rules: vec![],
            drift: BTreeMap::new(),
            vector_drift: Vec::new(),
            stitching_drift: Vec::new(),
            findings: vec![],
            outcome: ExitOutcome::Finding,
        }
    }
}
