use std::cmp::Reverse;

use lakediff_core::drift::DriftStatus;
use lakediff_core::schema::{ColumnTypeChange, SchemaCompat};
use lakediff_core::vector_drift::StitchingStatus;
use lakediff_core::{LakeDiffError, Result};
use lakediff_engine::report::{
    CheckReport, DiffReport, ExitOutcome, Finding, InspectReport, MetaDiffReport, RuleResult,
    Severity, SuiteReport, SuiteTableStatus,
};
use lakediff_source::StatsStatus;
use serde::Serialize;

use super::{ReportPayload, sanitize_display};

const MAX_BRIEF_BYTES: usize = 4096;
const MAX_COLUMN_CAUSES: usize = 5;
const MAX_SHAPLEY_CAUSES: usize = 5;
const MAX_TRANSITION_PAIRS_PER_COL: usize = 3;
const MAX_TRANSITION_VAL_CHARS: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Verdict {
    Pass = 0,
    Warn = 1,
    Unknown = 2,
    Fail = 3,
}

impl Verdict {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Warn => "warn",
            Self::Unknown => "unknown",
            Self::Fail => "fail",
        }
    }

    fn elevate(&mut self, candidate: Self) {
        if candidate > *self {
            *self = candidate;
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum BriefCause {
    Column {
        column: String,
        modified: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        match_pct: Option<f64>,
    },
    Shapley {
        dimension: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        metric_col: Option<String>,
        slice: String,
        contribution: f64,
    },
    Transition {
        column: String,
        from: String,
        to: String,
        count: u64,
    },
    Drift {
        column: String,
        status: String,
    },
    SuiteTable {
        table: String,
        status: String,
        changed: u64,
    },
    VectorDiff {
        column: String,
        drifted: u64,
        max_cos: f64,
        max_norm_delta: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        sw2: Option<f64>,
    },
    VectorDrift {
        column: String,
        status: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        sw2: Option<f64>,
    },
    StitchingDrift {
        vector_column: String,
        tabular_column: String,
        status: String,
        cjsd_bits: f64,
    },
}

#[derive(Debug, Clone, Serialize)]
struct BriefExpectFailure {
    rule_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    column: Option<String>,
    failed_count: u64,
    message: String,
}

#[derive(Debug, Clone, Serialize)]
struct AgentBrief {
    verdict: &'static str,
    command: &'static str,
    summary: String,
    untrusted_fields: Vec<&'static str>,
    top_causes: Vec<BriefCause>,
    expect_failures: Vec<BriefExpectFailure>,
    hazards: Vec<String>,
    next_commands: Vec<String>,
    truncated: bool,
}

pub(crate) fn render(payload: &ReportPayload) -> Result<String> {
    let mut brief = build_brief(payload);
    enforce_byte_cap(&mut brief)
}

fn build_brief(payload: &ReportPayload) -> AgentBrief {
    let mut verdict = Verdict::Pass;
    apply_outcome_and_findings(&mut verdict, payload.outcome(), payload.findings());

    let mut top_causes = Vec::new();
    let mut expect_failures = Vec::new();
    let mut hazards = Vec::new();
    let mut next_commands = Vec::new();

    let (command, summary) = match payload {
        ReportPayload::Inspect(r) => {
            collect_inspect(r, &mut verdict, &mut hazards, &mut next_commands);
            (
                "inspect",
                format!(
                    "inspect {}: {} files, {} rows, {} cols",
                    sanitize_display(&r.uri),
                    r.total_files,
                    r.total_rows,
                    r.columns.len()
                ),
            )
        }
        ReportPayload::MetaDiff(r) => {
            collect_meta_diff(r, &mut verdict, &mut hazards, &mut next_commands);
            (
                "meta_diff",
                format!(
                    "meta_diff {} vs {}: rows {}->{}, +{} -{} ~{} cols",
                    sanitize_display(&r.left_uri),
                    sanitize_display(&r.right_uri),
                    r.left_rows,
                    r.right_rows,
                    r.schema_diff.added.len(),
                    r.schema_diff.removed.len(),
                    r.schema_diff.changed.len(),
                ),
            )
        }
        ReportPayload::Diff(r) => {
            collect_diff(
                r,
                &mut verdict,
                &mut top_causes,
                &mut expect_failures,
                &mut hazards,
                &mut next_commands,
            );
            (
                "diff",
                format!(
                    "diff {} vs {}: +{} -{} ~{} (within_tol={})",
                    sanitize_display(&r.left_uri),
                    sanitize_display(&r.right_uri),
                    r.added,
                    r.removed,
                    r.modified,
                    r.within_tolerance_rows,
                ),
            )
        }
        ReportPayload::Check(r) => {
            collect_check(
                r,
                &mut verdict,
                &mut top_causes,
                &mut expect_failures,
                &mut hazards,
                &mut next_commands,
            );
            let failed_rules = r.rules.iter().filter(|rule| !rule.passed).count();
            (
                "check",
                format!(
                    "check {}: {} rows, {}/{} rules failed",
                    sanitize_display(&r.uri),
                    r.total_rows,
                    failed_rules,
                    r.rules.len(),
                ),
            )
        }
        ReportPayload::Snapshot(r) => (
            "snapshot",
            format!(
                "snapshot {} -> {}: {} rows, {} files",
                sanitize_display(&r.source_uri),
                sanitize_display(&r.output_path),
                r.row_count,
                r.file_count,
            ),
        ),
        ReportPayload::Suite(r) => {
            collect_suite(
                r,
                &mut verdict,
                &mut top_causes,
                &mut hazards,
                &mut next_commands,
            );
            (
                "suite",
                format!(
                    "suite {} vs {}: {}/{} clean, {} findings, {} errors",
                    sanitize_display(&r.left_root),
                    sanitize_display(&r.right_root),
                    r.tables_clean,
                    r.tables_total,
                    r.tables_with_findings,
                    r.tables_errored,
                ),
            )
        }
        ReportPayload::Hash(r) => (
            "hash",
            format!(
                "hash {}: {} rows, {} files, digest_blake3={}",
                sanitize_display(&r.uri),
                r.row_count,
                r.files_hashed,
                sanitize_display(&r.digest_blake3),
            ),
        ),
        ReportPayload::Init(r) => {
            collect_hazards_from_findings(&r.findings, &mut hazards);
            for tbl in &r.tables {
                if !tbl.suspected_binary_vector_columns.is_empty() {
                    hazards.push(format!(
                        "suspected_binary_vector_columns on {}: {}",
                        sanitize_display(&tbl.name),
                        tbl.suspected_binary_vector_columns
                            .iter()
                            .map(|c| sanitize_display(c))
                            .collect::<Vec<_>>()
                            .join(",")
                    ));
                }
            }
            (
                "init",
                format!(
                    "init {}: {} tables discovered, {} contracts written",
                    sanitize_display(&r.target_uri),
                    r.tables.len(),
                    r.contracts_written.len(),
                ),
            )
        }
    };

    dedup_preserve_order(&mut hazards);
    dedup_preserve_order(&mut next_commands);

    AgentBrief {
        verdict: verdict.as_str(),
        command,
        summary,
        untrusted_fields: vec!["top_causes", "hazards", "expect_failures", "transitions"],
        top_causes,
        expect_failures,
        hazards,
        next_commands,
        truncated: false,
    }
}

fn apply_outcome_and_findings(verdict: &mut Verdict, outcome: ExitOutcome, findings: &[Finding]) {
    match outcome {
        ExitOutcome::Clean => {}
        ExitOutcome::Finding | ExitOutcome::Error => verdict.elevate(Verdict::Fail),
    }
    for finding in findings {
        if finding.rule_id == "odcs_unsupported" {
            verdict.elevate(Verdict::Unknown);
        }
        match finding.severity {
            Severity::Error => verdict.elevate(Verdict::Fail),
            Severity::Warning => verdict.elevate(Verdict::Warn),
            Severity::Info => {}
        }
    }
}

fn collect_hazards_from_findings(findings: &[Finding], hazards: &mut Vec<String>) {
    for finding in findings {
        if finding.rule_id == "page_rss_hazard" || finding.rule_id == "odcs_unsupported" {
            hazards.push(format!(
                "{}: {}",
                finding.rule_id,
                truncate_sanitized(&finding.message, 120)
            ));
        }
    }
}

fn collect_inspect(
    r: &InspectReport,
    verdict: &mut Verdict,
    hazards: &mut Vec<String>,
    next_commands: &mut Vec<String>,
) {
    collect_hazards_from_findings(&r.findings, hazards);
    for col in &r.columns {
        if col.stats_status == StatsStatus::Unknown {
            verdict.elevate(Verdict::Unknown);
            hazards.push(format!(
                "StatsStatus::Unknown on column {}",
                sanitize_display(&col.name)
            ));
        }
    }
    if r.max_estimated_page_bytes > 0 && r.findings.iter().any(|f| f.rule_id == "page_rss_hazard") {
        let col = r
            .max_estimated_page_column
            .as_deref()
            .map(sanitize_display)
            .unwrap_or_else(|| "<unknown>".to_owned());
        hazards.push(format!(
            "page_rss_hazard: max_estimated_page_bytes={} on {col}",
            r.max_estimated_page_bytes
        ));
    }
    let quoted_uri = shell_quote(&r.uri);
    next_commands.push(format!("lakediff check {quoted_uri}"));
    if let Some(col) = r.columns.first().filter(|c| is_safe_col_ident(&c.name)) {
        let sql = format!(
            "SELECT count(*) FROM read_parquet({}) WHERE \"{}\" IS NULL",
            sql_string_quote(&r.uri),
            col.name
        );
        next_commands.push(format!("duckdb -c {}", shell_quote(&sql)));
    }
}

fn collect_meta_diff(
    r: &MetaDiffReport,
    verdict: &mut Verdict,
    hazards: &mut Vec<String>,
    next_commands: &mut Vec<String>,
) {
    collect_hazards_from_findings(&r.findings, hazards);
    collect_lossy_numeric_hazards(&r.schema_diff.changed, verdict, hazards);
    for col in &r.column_stats {
        if col.left_status == StatsStatus::Unknown || col.right_status == StatsStatus::Unknown {
            verdict.elevate(Verdict::Unknown);
            hazards.push(format!(
                "StatsStatus::Unknown on column {}",
                sanitize_display(&col.name)
            ));
        }
    }
    next_commands.push(format!(
        "lakediff diff {} {}",
        shell_quote(&r.left_uri),
        shell_quote(&r.right_uri)
    ));
}

fn collect_lossy_numeric_hazards(
    changed: &[ColumnTypeChange],
    verdict: &mut Verdict,
    hazards: &mut Vec<String>,
) {
    for change in changed {
        if change.compat == SchemaCompat::LossyNumeric {
            verdict.elevate(Verdict::Unknown);
            hazards.push(format!(
                "LossyNumeric on column {} ({} -> {})",
                sanitize_display(&change.name),
                sanitize_display(&change.left_type),
                sanitize_display(&change.right_type),
            ));
        }
    }
}

fn collect_diff(
    r: &DiffReport,
    verdict: &mut Verdict,
    top_causes: &mut Vec<BriefCause>,
    expect_failures: &mut Vec<BriefExpectFailure>,
    hazards: &mut Vec<String>,
    next_commands: &mut Vec<String>,
) {
    collect_hazards_from_findings(&r.findings, hazards);
    collect_lossy_numeric_hazards(&r.schema_diff.changed, verdict, hazards);

    if let Some(reason) = &r.pruning_disabled_reason {
        verdict.elevate(Verdict::Warn);
        hazards.push(format!(
            "pruning_disabled: {}",
            truncate_sanitized(reason, 120)
        ));
    }

    if r.spill_triggered {
        hazards.push("spill_triggered: external merge spill occurred".to_owned());
    }
    if r.duplicate_pk_count > 0 {
        verdict.elevate(Verdict::Warn);
        hazards.push(format!("duplicate_pk_count={}", r.duplicate_pk_count));
    }
    if r.iblt_fast_path {
        hazards.push("iblt_fast_path: keyless multiset IBLT fast path used".to_owned());
    }
    if let Some(ps) = &r.page_skip {
        if let Some(reason) = &ps.fallback_reason {
            verdict.elevate(Verdict::Warn);
            hazards.push(format!(
                "page_skip: spans={}, rows={}, fallback={}",
                ps.spans_skipped,
                ps.rows_skipped,
                truncate_sanitized(reason, 80)
            ));
        } else {
            hazards.push(format!(
                "page_skip: spans={}, rows={}",
                ps.spans_skipped, ps.rows_skipped
            ));
        }
    }

    collect_failed_rules(&r.expect_results, verdict, expect_failures);

    if !r.column_attribution_details.is_empty() {
        let mut details = r.column_attribution_details.clone();
        details.sort_by(|a, b| {
            b.modified_count
                .cmp(&a.modified_count)
                .then_with(|| a.column.cmp(&b.column))
        });
        for item in details.into_iter().take(MAX_COLUMN_CAUSES) {
            top_causes.push(BriefCause::Column {
                column: sanitize_display(&item.column),
                modified: item.modified_count,
                match_pct: Some(round2(item.match_pct)),
            });
        }
    } else {
        let mut cols: Vec<(&String, &u64)> = r.column_attribution.iter().collect();
        cols.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        for (col, &cnt) in cols.into_iter().take(MAX_COLUMN_CAUSES) {
            top_causes.push(BriefCause::Column {
                column: sanitize_display(col),
                modified: cnt,
                match_pct: None,
            });
        }
    }

    let mut shapley_slices: Vec<(&str, Option<&str>, &str, f64)> = Vec::new();
    for dim in &r.shapley_attributions {
        if dim.status_unknown {
            verdict.elevate(Verdict::Unknown);
            hazards.push(format!(
                "shapley_unknown on dimension {}",
                sanitize_display(&dim.dimension)
            ));
        }
        for slice in &dim.slices {
            shapley_slices.push((
                &dim.dimension,
                dim.metric_col.as_deref(),
                &slice.slice_key,
                slice.contribution,
            ));
        }
    }
    shapley_slices.sort_by(|a, b| {
        b.3.abs()
            .total_cmp(&a.3.abs())
            .then_with(|| a.0.cmp(b.0))
            .then_with(|| a.2.cmp(b.2))
    });
    for (dim, metric_col, slice_key, contrib) in shapley_slices.into_iter().take(MAX_SHAPLEY_CAUSES)
    {
        top_causes.push(BriefCause::Shapley {
            dimension: sanitize_display(dim),
            metric_col: metric_col.map(sanitize_display),
            slice: truncate_sanitized(slice_key, MAX_TRANSITION_VAL_CHARS),
            contribution: round2(contrib),
        });
    }

    for col_trans in &r.transition_matrix {
        let col_name = sanitize_display(&col_trans.column);
        for pair in col_trans.pairs.iter().take(MAX_TRANSITION_PAIRS_PER_COL) {
            top_causes.push(BriefCause::Transition {
                column: col_name.clone(),
                from: truncate_sanitized(&pair.from_val, MAX_TRANSITION_VAL_CHARS),
                to: truncate_sanitized(&pair.to_val, MAX_TRANSITION_VAL_CHARS),
                count: pair.count,
            });
        }
    }

    if !r.vector_diff.is_empty() {
        let mut vecs = r.vector_diff.clone();
        vecs.sort_by(|a, b| {
            b.drifted_pairs
                .cmp(&a.drifted_pairs)
                .then_with(|| b.max_cosine_distance.total_cmp(&a.max_cosine_distance))
                .then_with(|| a.column.cmp(&b.column))
        });
        for vd in &vecs {
            if vd.drifted_pairs > 0 {
                verdict.elevate(Verdict::Fail);
            }
            if vd.nan_vector_pairs > 0 || vd.dim_mismatch_rows > 0 {
                verdict.elevate(Verdict::Warn);
                hazards.push(format!(
                    "vector_hazard on {}: nan_pairs={}, dim_mismatch={}",
                    sanitize_display(&vd.column),
                    vd.nan_vector_pairs,
                    vd.dim_mismatch_rows
                ));
            }
        }
        for vd in vecs.into_iter().take(MAX_COLUMN_CAUSES) {
            top_causes.push(BriefCause::VectorDiff {
                column: sanitize_display(&vd.column),
                drifted: vd.drifted_pairs,
                max_cos: round2(vd.max_cosine_distance),
                max_norm_delta: round2(vd.max_norm_rel_delta),
                sw2: vd.sw2.as_ref().map(|s| round2(s.estimate)),
            });
        }
    }

    let safe_keys: Vec<&str> = r
        .key_columns
        .iter()
        .map(String::as_str)
        .filter(|k| is_safe_col_ident(k))
        .collect();
    if safe_keys.len() == r.key_columns.len() && !safe_keys.is_empty() {
        next_commands.push(format!(
            "lakediff diff {} {} --key {} --sample 20",
            shell_quote(&r.left_uri),
            shell_quote(&r.right_uri),
            safe_keys.join(",")
        ));
    }
    if let Some(top_col) = r
        .column_attribution
        .iter()
        .max_by_key(|(_, cnt)| *cnt)
        .map(|(col, _)| col.as_str())
        .filter(|col| is_safe_col_ident(col))
    {
        let sql = format!(
            "SELECT \"{}\", count(*) FROM read_parquet({}) GROUP BY 1 LIMIT 10",
            top_col,
            sql_string_quote(&r.right_uri)
        );
        next_commands.push(format!("duckdb -c {}", shell_quote(&sql)));
    }
}

fn collect_check(
    r: &CheckReport,
    verdict: &mut Verdict,
    top_causes: &mut Vec<BriefCause>,
    expect_failures: &mut Vec<BriefExpectFailure>,
    hazards: &mut Vec<String>,
    next_commands: &mut Vec<String>,
) {
    collect_hazards_from_findings(&r.findings, hazards);
    collect_failed_rules(&r.rules, verdict, expect_failures);

    let mut drift_entries: Vec<(&String, &lakediff_engine::report::ColumnDriftReport)> =
        r.drift.iter().collect();
    drift_entries.sort_by_key(|(col, item)| (Reverse(drift_rank(item.status)), *col));
    for (col, item) in drift_entries.into_iter().take(MAX_COLUMN_CAUSES) {
        match item.status {
            DriftStatus::Drifted => verdict.elevate(Verdict::Fail),
            DriftStatus::Unknown => verdict.elevate(Verdict::Unknown),
            DriftStatus::Ok => {}
        }
        top_causes.push(BriefCause::Drift {
            column: sanitize_display(col),
            status: format!("{:?}", item.status),
        });
    }

    let mut vec_drift: Vec<&lakediff_engine::report::VectorDriftReport> =
        r.vector_drift.iter().collect();
    vec_drift.sort_by_key(|v| (Reverse(drift_rank(v.status)), &v.column));
    for v in &vec_drift {
        match v.status {
            DriftStatus::Drifted => verdict.elevate(Verdict::Fail),
            DriftStatus::Unknown => {
                verdict.elevate(Verdict::Unknown);
                hazards.push(format!(
                    "vector_drift_unknown on {}: {}",
                    sanitize_display(&v.column),
                    truncate_sanitized(v.reason.as_deref().unwrap_or("unknown"), 80)
                ));
            }
            DriftStatus::Ok => {}
        }
    }
    for v in vec_drift.into_iter().take(MAX_COLUMN_CAUSES) {
        top_causes.push(BriefCause::VectorDrift {
            column: sanitize_display(&v.column),
            status: format!("{:?}", v.status),
            sw2: v.sw2.as_ref().map(|s| round2(s.estimate)),
        });
    }

    let mut stitch_drift: Vec<&lakediff_engine::report::StitchingDriftReport> =
        r.stitching_drift.iter().collect();
    stitch_drift.sort_by(|a, b| {
        b.cjsd_bits
            .total_cmp(&a.cjsd_bits)
            .then_with(|| a.vector_column.cmp(&b.vector_column))
            .then_with(|| a.tabular_column.cmp(&b.tabular_column))
    });
    for s in &stitch_drift {
        if s.status == StitchingStatus::Unknown {
            verdict.elevate(Verdict::Unknown);
            hazards.push(format!(
                "stitching_unknown on {}+{}: {}",
                sanitize_display(&s.vector_column),
                sanitize_display(&s.tabular_column),
                truncate_sanitized(s.reason.as_deref().unwrap_or("unknown"), 80)
            ));
        }
    }
    for s in stitch_drift.into_iter().take(MAX_COLUMN_CAUSES) {
        top_causes.push(BriefCause::StitchingDrift {
            vector_column: sanitize_display(&s.vector_column),
            tabular_column: sanitize_display(&s.tabular_column),
            status: format!("{:?}", s.status),
            cjsd_bits: round2(s.cjsd_bits),
        });
    }

    if let Some(failed) = r.rules.iter().find(|rule| !rule.passed)
        && let Some(col) = failed.column.as_deref().filter(|c| is_safe_col_ident(c))
    {
        let sql = format!(
            "SELECT \"{}\", count(*) FROM read_parquet({}) GROUP BY 1 LIMIT 10",
            col,
            sql_string_quote(&r.uri)
        );
        next_commands.push(format!("duckdb -c {}", shell_quote(&sql)));
    }
    next_commands.push(format!("lakediff inspect {}", shell_quote(&r.uri)));
}

fn collect_suite(
    r: &SuiteReport,
    verdict: &mut Verdict,
    top_causes: &mut Vec<BriefCause>,
    hazards: &mut Vec<String>,
    next_commands: &mut Vec<String>,
) {
    collect_hazards_from_findings(&r.findings, hazards);
    if r.tables_errored > 0 || r.tables_with_findings > 0 {
        verdict.elevate(Verdict::Fail);
    }
    let mut tables = r.tables.clone();
    tables.sort_by_key(|t| {
        let changed = t.added + t.removed + t.modified;
        (Reverse(changed), t.name.clone())
    });
    for table in tables.into_iter().take(MAX_COLUMN_CAUSES) {
        if table.status == SuiteTableStatus::Error {
            hazards.push(format!(
                "suite table {} error: {}",
                sanitize_display(&table.name),
                truncate_sanitized(table.error.as_deref().unwrap_or("unknown"), 80)
            ));
        }
        if table.status != SuiteTableStatus::Clean {
            top_causes.push(BriefCause::SuiteTable {
                table: sanitize_display(&table.name),
                status: format!("{:?}", table.status),
                changed: table.added + table.removed + table.modified,
            });
        }
    }
    next_commands.push(format!(
        "lakediff suite {} {} --config {}",
        shell_quote(&r.left_root),
        shell_quote(&r.right_root),
        shell_quote(&r.config_path),
    ));
}

fn collect_failed_rules(
    rules: &[RuleResult],
    verdict: &mut Verdict,
    expect_failures: &mut Vec<BriefExpectFailure>,
) {
    for rule in rules {
        if !rule.passed {
            verdict.elevate(Verdict::Fail);
            expect_failures.push(BriefExpectFailure {
                rule_id: sanitize_display(&rule.rule_id),
                column: rule.column.as_deref().map(sanitize_display),
                failed_count: rule.failed_count,
                message: truncate_sanitized(&rule.message, 120),
            });
        }
    }
}

const fn drift_rank(status: DriftStatus) -> u8 {
    match status {
        DriftStatus::Drifted => 2,
        DriftStatus::Unknown => 1,
        DriftStatus::Ok => 0,
    }
}

fn enforce_byte_cap(brief: &mut AgentBrief) -> Result<String> {
    let mut json = serialize_brief(brief)?;
    while json.len() > MAX_BRIEF_BYTES {
        brief.truncated = true;
        if brief.next_commands.pop().is_some()
            || brief.top_causes.pop().is_some()
            || brief.hazards.pop().is_some()
            || brief.expect_failures.pop().is_some()
        {
            json = serialize_brief(brief)?;
            continue;
        }
        if brief.summary.is_empty() {
            break;
        }
        let target_chars = brief.summary.chars().count() / 2;
        brief.summary = brief.summary.chars().take(target_chars).collect();
        json = serialize_brief(brief)?;
    }
    Ok(json)
}

fn serialize_brief(brief: &AgentBrief) -> Result<String> {
    serde_json::to_string(brief)
        .map_err(|err| LakeDiffError::External(format!("failed to serialize agent-brief: {err}")))
}

fn is_safe_col_ident(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn shell_quote(s: &str) -> String {
    let clean = sanitize_display(s);
    let escaped = clean.replace('\'', "'\\''");
    format!("'{escaped}'")
}

fn sql_string_quote(s: &str) -> String {
    let clean = sanitize_display(s);
    let escaped = clean.replace('\'', "''");
    format!("'{escaped}'")
}

fn truncate_sanitized(s: &str, max_chars: usize) -> String {
    let clean = sanitize_display(s);
    let count = clean.chars().count();
    if count <= max_chars {
        return clean;
    }
    if max_chars <= 3 {
        return clean.chars().take(max_chars).collect();
    }
    let mut out: String = clean.chars().take(max_chars - 3).collect();
    out.push_str("...");
    out
}

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

fn dedup_preserve_order(items: &mut Vec<String>) {
    let mut seen = std::collections::HashSet::new();
    items.retain(|item| seen.insert(item.clone()));
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::collections::BTreeMap;

    use lakediff_core::schema::{ColumnTypeChange, SchemaDiff, SchemaMode};
    use lakediff_core::shapley::{
        DimensionAttributionReport, ShapleyMetric, SliceAttributionResult,
    };
    use lakediff_engine::report::{
        AttributionMode, ColumnTransitionSummary, InspectColumnSummary, TransitionPair,
    };

    use super::*;

    fn base_diff_report() -> DiffReport {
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

    #[test]
    fn verdict_precedence_fail_over_unknown_over_warn_over_pass() {
        let mut r = base_diff_report();
        let v: serde_json::Value =
            serde_json::from_str(&render(&ReportPayload::Diff(Box::new(r.clone()))).unwrap())
                .unwrap();
        assert_eq!(v["verdict"], "pass");

        r.pruning_disabled_reason = Some("missing stats".to_owned());
        let v: serde_json::Value =
            serde_json::from_str(&render(&ReportPayload::Diff(Box::new(r.clone()))).unwrap())
                .unwrap();
        assert_eq!(v["verdict"], "warn");

        r.schema_diff.changed.push(ColumnTypeChange {
            name: "amt".to_owned(),
            left_type: "Decimal(18,2)".to_owned(),
            right_type: "Float64".to_owned(),
            compat: SchemaCompat::LossyNumeric,
        });
        let v: serde_json::Value =
            serde_json::from_str(&render(&ReportPayload::Diff(Box::new(r.clone()))).unwrap())
                .unwrap();
        assert_eq!(v["verdict"], "unknown");

        r.outcome = ExitOutcome::Finding;
        let v: serde_json::Value =
            serde_json::from_str(&render(&ReportPayload::Diff(Box::new(r))).unwrap()).unwrap();
        assert_eq!(v["verdict"], "fail");
    }

    #[test]
    fn hard_4096_byte_cap_with_100_transitions_and_long_names() {
        let mut r = base_diff_report();
        r.outcome = ExitOutcome::Finding;
        r.modified = 500;
        for i in 0..100 {
            let long_col = format!("very_long_column_name_{i:03}_{}", "x".repeat(80));
            r.column_attribution.insert(long_col.clone(), 100 - i);
            r.transition_matrix.push(ColumnTransitionSummary {
                column: long_col,
                total_modified: 100,
                pairs: (0..10)
                    .map(|j| TransitionPair {
                        from_val: format!("from_{j}_{}", "a".repeat(80)),
                        to_val: format!("to_{j}_{}", "b".repeat(80)),
                        count: 10,
                        pct_of_modified: 10.0,
                    })
                    .collect(),
                truncated: false,
            });
        }
        for i in 0..10 {
            r.shapley_attributions.push(DimensionAttributionReport {
                dimension: format!("dim_{i}_{}", "d".repeat(50)),
                metric_col: Some("amount".to_owned()),
                metric: ShapleyMetric::Sum,
                delta_total: 42.0,
                residual: 0.0,
                simpson_flag: false,
                overflowed: false,
                status_unknown: false,
                slices: vec![SliceAttributionResult {
                    slice_key: format!("slice_{i}_{}", "s".repeat(50)),
                    contribution: 42.0,
                    rate_effect: None,
                    mix_effect: None,
                    left_count: 5,
                    right_count: 5,
                    left_mean: None,
                    right_mean: None,
                }],
            });
        }

        let rendered = render(&ReportPayload::Diff(Box::new(r))).unwrap();
        assert!(
            rendered.len() <= MAX_BRIEF_BYTES,
            "agent-brief exceeded 4096 bytes: {}",
            rendered.len()
        );
        let v: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(v["truncated"], true);
        assert_eq!(
            v["untrusted_fields"],
            serde_json::json!(["top_causes", "hazards", "expect_failures", "transitions"])
        );
    }

    #[test]
    fn next_commands_omits_unsafe_column_names() {
        let mut r = base_diff_report();
        r.key_columns = vec!["bad col; rm -rf /".to_owned()];
        r.column_attribution.insert("evil$(whoami)".to_owned(), 10);
        r.column_attribution.insert("safe_col.1-a".to_owned(), 5);

        let rendered = render(&ReportPayload::Diff(Box::new(r))).unwrap();
        let v: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        let cmds = v["next_commands"].as_array().unwrap();
        for cmd in cmds {
            let s = cmd.as_str().unwrap();
            assert!(!s.contains("bad col"), "unsafe key leaked: {s}");
            assert!(!s.contains("whoami"), "unsafe col leaked: {s}");
        }
    }

    #[test]
    fn inspect_unknown_stats_sets_unknown_verdict_and_hazard() {
        let report = InspectReport {
            uri: "data.parquet".to_owned(),
            total_files: 1,
            total_rows: 10,
            total_bytes: 1024,
            total_row_groups: 1,
            max_estimated_page_bytes: 0,
            max_estimated_page_column: None,
            file_kv_metadata: BTreeMap::new(),
            columns: vec![InspectColumnSummary {
                name: "col_a".to_owned(),
                arrow_type: "Utf8".to_owned(),
                null_count: Some(0),
                distinct_count: None,
                nan_count: None,
                min_display: None,
                max_display: None,
                min_is_exact: false,
                max_is_exact: false,
                stats_status: StatsStatus::Unknown,
                has_bloom_filter: false,
                has_column_index: false,
                has_offset_index: false,
                is_sorted_asc: false,
            }],
            findings: Vec::new(),
            outcome: ExitOutcome::Clean,
        };
        let rendered = render(&ReportPayload::Inspect(report)).unwrap();
        let v: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(v["verdict"], "unknown");
        assert!(
            v["hazards"]
                .as_array()
                .unwrap()
                .iter()
                .any(|h| h.as_str().unwrap().contains("StatsStatus::Unknown"))
        );
    }

    #[test]
    fn agent_brief_includes_v05_summaries_and_preserves_cap_and_precedence() {
        let mut r = base_diff_report();
        r.keyless = true;
        r.iblt_fast_path = true;
        r.page_skip = Some(lakediff_source::traits::PageSkipSummary {
            spans_skipped: 4,
            rows_skipped: 200,
            fallback_reason: Some("dense_hits".to_owned()),
        });
        r.vector_diff
            .push(lakediff_engine::report::VectorDiffSummary {
                column: "emb".to_owned(),
                matched_pairs: 100,
                within_tolerance_pairs: 95,
                drifted_pairs: 5,
                zero_vector_pairs: 0,
                nan_vector_pairs: 1,
                dim_mismatch_rows: 0,
                mean_cosine_distance: 0.03,
                max_cosine_distance: 0.42,
                max_norm_rel_delta: 0.15,
                sw2: Some(lakediff_core::vector_drift::Sw2Report {
                    metric_name: "sw2_64_rademacher".to_owned(),
                    directions: 64,
                    cells_per_direction: 128,
                    estimate: 0.08,
                    lower_bound: 0.04,
                    upper_bound: 0.12,
                }),
            });
        let rendered = render(&ReportPayload::Diff(Box::new(r))).unwrap();
        assert!(rendered.len() <= MAX_BRIEF_BYTES);
        let v: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(v["verdict"], "fail");
        let hazards = v["hazards"].as_array().unwrap();
        assert!(
            hazards
                .iter()
                .any(|h| h.as_str().unwrap().contains("iblt_fast_path"))
        );
        assert!(
            hazards
                .iter()
                .any(|h| h.as_str().unwrap().contains("page_skip"))
        );
        assert!(
            hazards
                .iter()
                .any(|h| h.as_str().unwrap().contains("vector_hazard"))
        );
        let causes = v["top_causes"].as_array().unwrap();
        assert!(causes.iter().any(|c| c["kind"] == "vector_diff"));

        let check = CheckReport {
            uri: "r.parquet".to_owned(),
            baseline_uri: Some("l.parquet".to_owned()),
            contract_path: None,
            total_rows: 100,
            total_files: 1,
            unique_spill_triggered: false,
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            rules: vec![],
            drift: BTreeMap::new(),
            vector_drift: vec![lakediff_engine::report::VectorDriftReport {
                column: "emb".to_owned(),
                status: DriftStatus::Unknown,
                dim: None,
                baseline_count: 0,
                current_count: 0,
                baseline_null_count: 0,
                current_null_count: 0,
                baseline_zero_count: 0,
                current_zero_count: 0,
                baseline_nan_count: 0,
                current_nan_count: 0,
                dim_mismatch_rows: 0,
                sw2: None,
                reason: Some("too_few_samples".to_owned()),
            }],
            stitching_drift: vec![lakediff_engine::report::StitchingDriftReport {
                vector_column: "emb".to_owned(),
                tabular_column: "cat".to_owned(),
                status: StitchingStatus::Ok,
                cjsd_bits: 0.25,
                mi_corr_left: 0.4,
                mi_corr_right: 0.2,
                n_left: 100,
                n_right: 100,
                active_cells: 8,
                reason: None,
            }],
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let check_rendered = render(&ReportPayload::Check(check)).unwrap();
        assert!(check_rendered.len() <= MAX_BRIEF_BYTES);
        let cv: serde_json::Value = serde_json::from_str(&check_rendered).unwrap();
        assert_eq!(cv["verdict"], "unknown");
        assert!(
            cv["top_causes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["kind"] == "vector_drift")
        );
        assert!(
            cv["top_causes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["kind"] == "stitching_drift")
        );
    }

    #[test]
    fn next_commands_single_quotes_duckdb_sql_against_shell_expansion() {
        let mut r = base_diff_report();
        r.right_uri = "/tmp/tbl_$(id).parquet".to_owned();
        r.column_attribution.insert("val".to_owned(), 3);
        let rendered = render(&ReportPayload::Diff(Box::new(r))).unwrap();
        let v: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        let cmds = v["next_commands"].as_array().unwrap();
        let duckdb_cmd = cmds
            .iter()
            .filter_map(|c| c.as_str())
            .find(|c| c.starts_with("duckdb -c "))
            .expect("duckdb command");
        assert!(
            duckdb_cmd.starts_with("duckdb -c '"),
            "expected single-quoted -c arg, got: {duckdb_cmd}"
        );
    }
}
