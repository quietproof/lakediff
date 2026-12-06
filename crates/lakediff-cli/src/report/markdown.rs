use std::fmt::Write as _;

use lakediff_core::drift::DriftStatus;
use lakediff_core::schema::{SchemaCompat, SchemaMode};
use lakediff_core::vector_drift::StitchingStatus;
use lakediff_engine::InitReport;
use lakediff_engine::report::{
    AttributionMode, CheckReport, ColumnTransitionSummary, DiffReport, ExitOutcome, Finding,
    HashReport, InspectReport, MetaDiffReport, MetadataDiffEntry, RuleResult, SampleKind, Severity,
    SnapshotReport, SuiteReport, SuiteTableStatus,
};
use lakediff_source::StatsStatus;

use super::{
    ReportPayload, expect_result_rows, fmt_opt_f64, fmt_shapley_metric, fmt_yes_no,
    init_table_rows, metadata_diff_rows, sanitize_display, shapley_slice_rows,
    transition_pair_rows, vector_diff_rows, vector_drift_rows,
};

pub(crate) fn render(payload: &ReportPayload) -> String {
    match payload {
        ReportPayload::Inspect(r) => render_inspect(r),
        ReportPayload::MetaDiff(r) => render_meta_diff(r),
        ReportPayload::Diff(r) => render_diff(r),
        ReportPayload::Check(r) => render_check(r),
        ReportPayload::Snapshot(r) => render_snapshot(r),
        ReportPayload::Suite(r) => render_suite(r),
        ReportPayload::Init(r) => render_init(r),
        ReportPayload::Hash(r) => render_hash(r),
    }
}

fn escape_md(s: &str) -> String {
    sanitize_display(
        &s.replace('|', "\\|")
            .replace("\r\n", " ")
            .replace(['\r', '\n'], " "),
    )
}

fn escape_inline_code(s: &str) -> String {
    sanitize_display(s).replace('`', "\\`")
}

fn format_md_table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut out = String::new();
    out.push('|');
    for h in headers {
        let _ = write!(out, " {} |", escape_md(h));
    }
    out.push('\n');

    out.push('|');
    for _ in headers {
        out.push_str(" --- |");
    }
    out.push('\n');

    for row in rows {
        out.push('|');
        for cell in row {
            let _ = write!(out, " {} |", escape_md(cell));
        }
        out.push('\n');
    }
    out
}

fn fmt_outcome(outcome: ExitOutcome) -> &'static str {
    match outcome {
        ExitOutcome::Clean => "Clean",
        ExitOutcome::Finding => "Finding",
        ExitOutcome::Error => "Error",
    }
}

fn fmt_severity(severity: Severity) -> &'static str {
    match severity {
        Severity::Info => "Info",
        Severity::Warning => "Warning",
        Severity::Error => "Error",
    }
}

fn fmt_stats_status(status: StatsStatus) -> &'static str {
    match status {
        StatsStatus::Exact => "Exact",
        StatsStatus::Truncated => "Truncated",
        StatsStatus::NanContaminated => "NaN-Contaminated",
        StatsStatus::Unknown => "Unknown",
    }
}

fn fmt_drift_status(status: DriftStatus) -> &'static str {
    match status {
        DriftStatus::Ok => "OK",
        DriftStatus::Drifted => "Drifted",
        DriftStatus::Unknown => "Unknown",
    }
}

fn fmt_stitching_status(status: StitchingStatus) -> &'static str {
    match status {
        StitchingStatus::Ok => "OK",
        StitchingStatus::Unknown => "Unknown",
    }
}

fn fmt_schema_mode(mode: SchemaMode) -> &'static str {
    match mode {
        SchemaMode::Evolve => "evolve",
        SchemaMode::Intersect => "intersect",
        SchemaMode::Strict => "strict",
    }
}

fn fmt_compat(compat: SchemaCompat) -> &'static str {
    match compat {
        SchemaCompat::Exact => "Exact",
        SchemaCompat::RepresentationDiff => "RepresentationDiff",
        SchemaCompat::Widening => "Widening",
        SchemaCompat::LossyNumeric => "LossyNumeric",
        SchemaCompat::TimezoneMismatch => "TimezoneMismatch",
        SchemaCompat::Incompatible => "Incompatible",
    }
}

fn fmt_attribution_mode(mode: AttributionMode) -> &'static str {
    match mode {
        AttributionMode::Exact => "exact",
        AttributionMode::Sampled => "sampled",
    }
}

fn fmt_sample_kind(kind: SampleKind) -> &'static str {
    match kind {
        SampleKind::Added => "added",
        SampleKind::Removed => "removed",
        SampleKind::Modified => "modified",
    }
}

fn fmt_suite_table_status(status: SuiteTableStatus) -> &'static str {
    match status {
        SuiteTableStatus::Clean => "Clean",
        SuiteTableStatus::Finding => "Finding",
        SuiteTableStatus::MissingLeft => "Missing Left",
        SuiteTableStatus::MissingRight => "Missing Right",
        SuiteTableStatus::Error => "Error",
        SuiteTableStatus::SkippedIdentical => "Skipped (identical inputs)",
    }
}

fn fmt_opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "-".to_owned(), |n| n.to_string())
}

fn format_memory_bytes(bytes: usize) -> String {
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

fn format_memory_limit(bytes: usize, source: &str) -> Option<String> {
    if bytes == 0 && source.is_empty() {
        return None;
    }
    match (bytes > 0, !source.is_empty()) {
        (true, true) => Some(format!("{} (source: {source})", format_memory_bytes(bytes))),
        (true, false) => Some(format_memory_bytes(bytes)),
        (false, true) => Some(format!("source: {source}")),
        (false, false) => None,
    }
}

fn append_findings(out: &mut String, findings: &[Finding]) {
    if findings.is_empty() {
        return;
    }
    out.push_str("\n### Findings\n\n");
    let rows: Vec<Vec<String>> = findings
        .iter()
        .map(|f| {
            vec![
                fmt_severity(f.severity).to_owned(),
                f.rule_id.clone(),
                f.column.as_deref().unwrap_or("-").to_owned(),
                f.message.clone(),
            ]
        })
        .collect();
    out.push_str(&format_md_table(
        &["Severity", "Rule", "Column", "Message"],
        &rows,
    ));
}

fn render_inspect(r: &InspectReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "## LakeDiff Inspect: `{}`\n",
        escape_inline_code(&r.uri)
    );
    let _ = writeln!(
        out,
        "- **Files:** {}\n- **Rows:** {}\n- **Bytes:** {}\n- **Row Groups:** {}\n- **Outcome:** {}\n",
        r.total_files,
        r.total_rows,
        r.total_bytes,
        r.total_row_groups,
        fmt_outcome(r.outcome)
    );
    if r.max_estimated_page_bytes > 0 {
        let col = r.max_estimated_page_column.as_deref().unwrap_or("-");
        let _ = writeln!(
            out,
            "- **Max Estimated Page:** {} (`{}`)\n",
            format_memory_bytes(r.max_estimated_page_bytes as usize),
            escape_inline_code(col),
        );
    }

    if !r.columns.is_empty() {
        out.push_str("### Columns\n\n");
        let rows: Vec<Vec<String>> = r
            .columns
            .iter()
            .map(|c| {
                vec![
                    c.name.clone(),
                    c.arrow_type.clone(),
                    fmt_opt_u64(c.null_count),
                    fmt_opt_u64(c.distinct_count),
                    fmt_opt_u64(c.nan_count),
                    c.min_display.as_deref().unwrap_or("-").to_owned(),
                    c.max_display.as_deref().unwrap_or("-").to_owned(),
                    fmt_stats_status(c.stats_status).to_owned(),
                ]
            })
            .collect();
        out.push_str(&format_md_table(
            &[
                "Column", "Type", "Nulls", "NDV", "NaNs", "Min", "Max", "Stats",
            ],
            &rows,
        ));
    }

    append_findings(&mut out, &r.findings);
    out
}

fn render_meta_diff(r: &MetaDiffReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "## LakeDiff MetaDiff: `{}` -> `{}`\n",
        escape_inline_code(&r.left_uri),
        escape_inline_code(&r.right_uri)
    );
    let _ = writeln!(
        out,
        "- **Schema Mode:** {}\n- **Left:** {} files, {} rows, {} bytes\n- **Right:** {} files, {} rows, {} bytes\n- **Outcome:** {}\n",
        fmt_schema_mode(r.schema_mode),
        r.left_files,
        r.left_rows,
        r.left_bytes,
        r.right_files,
        r.right_rows,
        r.right_bytes,
        fmt_outcome(r.outcome)
    );

    if !r.schema_diff.added.is_empty() {
        let _ = writeln!(
            out,
            "- **Added:** {}",
            escape_md(&r.schema_diff.added.join(", "))
        );
    }
    if !r.schema_diff.removed.is_empty() {
        let _ = writeln!(
            out,
            "- **Removed:** {}",
            escape_md(&r.schema_diff.removed.join(", "))
        );
    }

    if !r.schema_diff.changed.is_empty() {
        out.push_str("\n### Schema Changes\n\n");
        let rows: Vec<Vec<String>> = r
            .schema_diff
            .changed
            .iter()
            .map(|c| {
                vec![
                    c.name.clone(),
                    c.left_type.clone(),
                    c.right_type.clone(),
                    fmt_compat(c.compat).to_owned(),
                ]
            })
            .collect();
        out.push_str(&format_md_table(
            &["Column", "Left Type", "Right Type", "Compatibility"],
            &rows,
        ));
    }

    if !r.column_stats.is_empty() {
        out.push_str("\n### Column Stats\n\n");
        let rows: Vec<Vec<String>> = r
            .column_stats
            .iter()
            .map(|c| {
                let left_bounds = format!(
                    "{}..{}",
                    c.left_min.as_deref().unwrap_or("-"),
                    c.left_max.as_deref().unwrap_or("-")
                );
                let right_bounds = format!(
                    "{}..{}",
                    c.right_min.as_deref().unwrap_or("-"),
                    c.right_max.as_deref().unwrap_or("-")
                );
                let nulls = format!(
                    "{}/{}",
                    fmt_opt_u64(c.left_null_count),
                    fmt_opt_u64(c.right_null_count)
                );
                let disjoint = match c.bounds_disjoint {
                    Some(true) => "yes",
                    Some(false) => "no",
                    None => "-",
                };
                vec![
                    c.name.clone(),
                    fmt_stats_status(c.left_status).to_owned(),
                    fmt_stats_status(c.right_status).to_owned(),
                    left_bounds,
                    right_bounds,
                    nulls,
                    disjoint.to_owned(),
                ]
            })
            .collect();
        out.push_str(&format_md_table(
            &[
                "Column",
                "Left Stats",
                "Right Stats",
                "Left Range",
                "Right Range",
                "Nulls (L/R)",
                "Disjoint",
            ],
            &rows,
        ));
    }

    append_metadata_diff(&mut out, &r.metadata_diff);
    append_findings(&mut out, &r.findings);
    out
}

fn render_check(r: &CheckReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "## LakeDiff Check: `{}`\n", escape_inline_code(&r.uri));
    if let Some(b) = &r.baseline_uri {
        let _ = writeln!(out, "- **Baseline:** `{}`", escape_inline_code(b));
    }
    if let Some(c) = &r.contract_path {
        let _ = writeln!(out, "- **Contract:** `{}`", escape_inline_code(c));
    }
    let _ = write!(
        out,
        "- **Files:** {}\n- **Rows:** {}\n- **Unique Spill:** {}\n- **Canonicalized Floats:** {}\n",
        r.total_files,
        r.total_rows,
        if r.unique_spill_triggered {
            "yes"
        } else {
            "no"
        },
        r.canonicalized_float_count,
    );
    if let Some(mem_limit) =
        format_memory_limit(r.memory_limit_resolved_bytes, &r.memory_limit_source)
    {
        let _ = writeln!(out, "- **Memory Limit:** {}", escape_md(&mem_limit));
    }
    let _ = writeln!(out, "- **Outcome:** {}\n", fmt_outcome(r.outcome));

    if !r.rules.is_empty() {
        out.push_str("### Contract Rules\n\n");
        let rows: Vec<Vec<String>> = r
            .rules
            .iter()
            .map(|rule| {
                vec![
                    rule.rule_id.clone(),
                    rule.column.as_deref().unwrap_or("-").to_owned(),
                    if rule.passed { "PASS" } else { "FAIL" }.to_owned(),
                    rule.failed_count.to_string(),
                    rule.message.clone(),
                ]
            })
            .collect();
        out.push_str(&format_md_table(
            &["Rule", "Column", "Status", "Failed", "Message"],
            &rows,
        ));
    }

    if !r.drift.is_empty() {
        out.push_str("\n### Distribution Drift\n\n");
        let rows: Vec<Vec<String>> = r
            .drift
            .values()
            .map(|d| {
                let (psi, ks, w1) = match &d.numeric {
                    Some(n) => (
                        fmt_opt_f64(n.psi),
                        fmt_opt_f64(n.ks_stat),
                        fmt_opt_f64(n.w1_over_sigma),
                    ),
                    None => ("-".to_owned(), "-".to_owned(), "-".to_owned()),
                };
                let ndv_pct = d
                    .ndv_change_pct
                    .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}%"));
                let reason = d
                    .reason
                    .as_deref()
                    .or_else(|| d.numeric.as_ref().and_then(|n| n.reason.as_deref()))
                    .unwrap_or("-")
                    .to_owned();
                vec![
                    d.column.clone(),
                    fmt_drift_status(d.status).to_owned(),
                    psi,
                    ks,
                    w1,
                    ndv_pct,
                    reason,
                ]
            })
            .collect();
        out.push_str(&format_md_table(
            &[
                "Column",
                "Status",
                "PSI",
                "KS",
                "W1/sigma",
                "NDV Change",
                "Reason",
            ],
            &rows,
        ));
    }

    if !r.vector_drift.is_empty() {
        out.push_str("\n### Vector Drift\n\n");
        let rows = vector_drift_rows(&r.vector_drift, fmt_drift_status);
        out.push_str(&format_md_table(
            &[
                "Column", "Status", "Dim", "Metric", "Estimate", "Bounds", "Reason",
            ],
            &rows,
        ));
    }

    if !r.stitching_drift.is_empty() {
        out.push_str("\n### Stitching Drift\n\n");
        let rows: Vec<Vec<String>> = r
            .stitching_drift
            .iter()
            .map(|s| {
                vec![
                    s.vector_column.clone(),
                    s.tabular_column.clone(),
                    fmt_stitching_status(s.status).to_owned(),
                    format!("{:.6}", s.cjsd_bits),
                    format!("{:.4} / {:.4}", s.mi_corr_left, s.mi_corr_right),
                    s.reason.as_deref().unwrap_or("-").to_owned(),
                ]
            })
            .collect();
        out.push_str(&format_md_table(
            &[
                "Vector Col",
                "Tabular Col",
                "Status",
                "cJSD (bits)",
                "MI_corr (L/R)",
                "Reason",
            ],
            &rows,
        ));
    }

    append_findings(&mut out, &r.findings);
    out
}

fn render_diff(r: &DiffReport) -> String {
    let mut out = String::new();
    if let Some(snap) = &r.against_snap {
        let _ = writeln!(
            out,
            "## LakeDiff Diff: `{}` (against `{}`) -> `{}`\n",
            escape_inline_code(&r.left_uri),
            escape_inline_code(snap),
            escape_inline_code(&r.right_uri)
        );
    } else {
        let _ = writeln!(
            out,
            "## LakeDiff Diff: `{}` -> `{}`\n",
            escape_inline_code(&r.left_uri),
            escape_inline_code(&r.right_uri)
        );
    }

    let keys_display = if r.key_columns.is_empty() {
        "-".to_owned()
    } else {
        r.key_columns.join(", ")
    };
    let _ = writeln!(
        out,
        "- **Key Columns:** {}\n- **Schema Mode:** {}",
        escape_md(&keys_display),
        fmt_schema_mode(r.schema_mode)
    );
    if r.baseline_hash_only {
        let _ = writeln!(
            out,
            "- **Baseline Mode:** snapshot hashes only (hash-only; original baseline file unavailable)"
        );
    }
    out.push('\n');

    out.push_str("### Summary\n\n");
    let mut summary_rows = vec![
        vec![
            "Left".to_owned(),
            format!("{} files, {} rows", r.left_files, r.left_rows),
        ],
        vec![
            "Right".to_owned(),
            format!("{} files, {} rows", r.right_files, r.right_rows),
        ],
        vec!["Added".to_owned(), r.added.to_string()],
        vec!["Removed".to_owned(), r.removed.to_string()],
        vec!["Modified".to_owned(), r.modified.to_string()],
    ];
    if r.within_tolerance_rows > 0 {
        summary_rows.push(vec![
            "Within Tolerance".to_owned(),
            r.within_tolerance_rows.to_string(),
        ]);
    }
    summary_rows.push(vec!["Pruned Files".to_owned(), r.pruned_files.to_string()]);
    if r.pruned_row_groups > 0 {
        summary_rows.push(vec![
            "Pruned Row Groups".to_owned(),
            r.pruned_row_groups.to_string(),
        ]);
    }
    summary_rows.extend([
        vec!["Pruned Rows".to_owned(), r.pruned_rows.to_string()],
        vec!["Spill".to_owned(), fmt_yes_no(r.spill_triggered).to_owned()],
        vec![
            "L2 Spill".to_owned(),
            fmt_yes_no(r.l2_spill_triggered).to_owned(),
        ],
        vec!["Duplicate PKs".to_owned(), r.duplicate_pk_count.to_string()],
        vec![
            "Canonicalized Floats".to_owned(),
            r.canonicalized_float_count.to_string(),
        ],
        vec![
            "Attribution Mode".to_owned(),
            fmt_attribution_mode(r.attribution_mode).to_owned(),
        ],
    ]);
    if let Some(mem_limit) =
        format_memory_limit(r.memory_limit_resolved_bytes, &r.memory_limit_source)
    {
        summary_rows.push(vec!["Memory Limit".to_owned(), mem_limit]);
    }
    if let Some(path) = &r.exported_diff_path {
        summary_rows.push(vec![
            "Exported Diff".to_owned(),
            format!("{path} ({} rows)", r.exported_diff_rows),
        ]);
    }
    if let Some(path) = &r.dirty_keys_path {
        summary_rows.push(vec![
            "Dirty Keys".to_owned(),
            format!("{path} ({} keys)", r.dirty_key_count.unwrap_or(0)),
        ]);
    }
    for (label, samples) in [
        ("Left Duplicate Keys", &r.left_duplicate_pk_samples),
        ("Right Duplicate Keys", &r.right_duplicate_pk_samples),
    ] {
        if !samples.is_empty() {
            summary_rows.push(vec![
                label.to_owned(),
                super::duplicate_sample_lines(samples).join("; "),
            ]);
        }
    }
    if let Some(path) = &r.triage_pack_path {
        summary_rows.push(vec![
            "Triage Pack".to_owned(),
            format!("{path} ({} rows)", r.triage_pack_rows),
        ]);
    }
    if r.keyless || r.iblt_fast_path {
        summary_rows.push(vec!["Keyless".to_owned(), fmt_yes_no(r.keyless).to_owned()]);
        summary_rows.push(vec![
            "IBLT Fast Path".to_owned(),
            fmt_yes_no(r.iblt_fast_path).to_owned(),
        ]);
    }
    if let Some(ps) = &r.page_skip {
        let val = if let Some(reason) = &ps.fallback_reason {
            format!(
                "{} spans ({} rows; fallback: {})",
                ps.spans_skipped, ps.rows_skipped, reason
            )
        } else {
            format!("{} spans ({} rows)", ps.spans_skipped, ps.rows_skipped)
        };
        summary_rows.push(vec!["Page Skip".to_owned(), val]);
    }
    if let Some(reason) = &r.pruning_disabled_reason {
        summary_rows.push(vec!["Pruning Disabled".to_owned(), reason.clone()]);
    }
    summary_rows.push(vec![
        "Outcome".to_owned(),
        fmt_outcome(r.outcome).to_owned(),
    ]);
    out.push_str(&format_md_table(&["Metric", "Value"], &summary_rows));

    if !r.schema_diff.added.is_empty() {
        let _ = writeln!(
            out,
            "\n- **Added Columns:** {}",
            escape_md(&r.schema_diff.added.join(", "))
        );
    }
    if !r.schema_diff.removed.is_empty() {
        let _ = writeln!(
            out,
            "\n- **Removed Columns:** {}",
            escape_md(&r.schema_diff.removed.join(", "))
        );
    }

    if !r.schema_diff.changed.is_empty() {
        out.push_str("\n### Schema Changes\n\n");
        let rows: Vec<Vec<String>> = r
            .schema_diff
            .changed
            .iter()
            .map(|c| {
                vec![
                    c.name.clone(),
                    c.left_type.clone(),
                    c.right_type.clone(),
                    fmt_compat(c.compat).to_owned(),
                ]
            })
            .collect();
        out.push_str(&format_md_table(
            &["Column", "Left Type", "Right Type", "Compatibility"],
            &rows,
        ));
    }

    if !r.column_attribution_details.is_empty() {
        if r.attribution_mode == AttributionMode::Sampled {
            out.push_str("\n### Column Attribution (sampled)\n\n");
        } else {
            out.push_str("\n### Column Attribution\n\n");
        }
        let rows: Vec<Vec<String>> = r
            .column_attribution_details
            .iter()
            .map(|d| {
                vec![
                    d.column.clone(),
                    d.modified_count.to_string(),
                    format!("{:.1}%", d.match_pct),
                    d.null_to_val.to_string(),
                    d.val_to_null.to_string(),
                    fmt_opt_f64(d.mean_delta),
                    fmt_opt_f64(d.max_abs_delta),
                ]
            })
            .collect();
        out.push_str(&format_md_table(
            &[
                "Column",
                "Modified",
                "Match %",
                "Null->Val",
                "Val->Null",
                "Mean Delta",
                "Max |Delta|",
            ],
            &rows,
        ));
    } else if !r.column_attribution.is_empty() {
        if r.attribution_mode == AttributionMode::Sampled {
            out.push_str("\n### Column Attribution (sampled)\n\n");
        } else {
            out.push_str("\n### Column Attribution\n\n");
        }
        let rows: Vec<Vec<String>> = r
            .column_attribution
            .iter()
            .map(|(col, count)| vec![col.clone(), count.to_string()])
            .collect();
        out.push_str(&format_md_table(&["Column", "Modified Rows"], &rows));
    }

    if !r.segment_attribution.is_empty() {
        out.push_str("\n### Change Concentration\n\n");
        for seg in &r.segment_attribution {
            let _ = writeln!(
                out,
                "-> {:.1}% of {} rows have {} = '{}' ({:.2}x over-represented)",
                seg.support_pct,
                fmt_sample_kind(seg.kind),
                escape_md(&seg.column),
                escape_md(&seg.value),
                seg.lift,
            );
        }
    }

    if !r.samples.is_empty() {
        out.push_str("\n### Samples\n\n");
        let rows: Vec<Vec<String>> = r
            .samples
            .iter()
            .map(|s| {
                let details = if !s.changed_columns.is_empty() {
                    s.changed_columns
                        .iter()
                        .map(|(col, (old, new))| format!("{col}: {old} -> {new}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                } else if !s.values.is_empty() {
                    s.values
                        .iter()
                        .map(|(col, val)| format!("{col}={val}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                } else {
                    "-".to_owned()
                };
                vec![fmt_sample_kind(s.kind).to_owned(), s.key.clone(), details]
            })
            .collect();
        out.push_str(&format_md_table(&["Kind", "Key", "Details"], &rows));
    }

    append_metadata_diff(&mut out, &r.metadata_diff);
    if !r.vector_diff.is_empty() {
        out.push_str("\n### Vector Diff\n\n");
        let rows = vector_diff_rows(&r.vector_diff);
        out.push_str(&format_md_table(
            &[
                "Column",
                "Matched",
                "Within Tol",
                "Drifted",
                "Mean Cos Dist",
                "Max Cos Dist",
                "Max Norm Delta",
                "SW2",
            ],
            &rows,
        ));
    }
    append_expect_results(&mut out, &r.expect_results);
    append_shapley_attributions(&mut out, &r.shapley_attributions);
    append_transition_matrix(&mut out, &r.transition_matrix);
    append_findings(&mut out, &r.findings);
    out
}

fn render_hash(r: &HashReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "## LakeDiff Hash: `{}`\n", escape_inline_code(&r.uri));
    let mut rows = vec![
        vec!["Format".to_owned(), r.format_version.clone()],
        vec!["Digest (BLAKE3)".to_owned(), r.digest_blake3.clone()],
        vec!["Schema Digest".to_owned(), r.schema_digest.clone()],
        vec!["Rows".to_owned(), r.row_count.to_string()],
        vec!["Files".to_owned(), r.files_hashed.to_string()],
        vec![
            "Columns".to_owned(),
            r.columns
                .iter()
                .map(|c| format!("{} ({})", c.name, c.canonical_type))
                .collect::<Vec<_>>()
                .join(", "),
        ],
    ];
    if let Some(mem_limit) =
        format_memory_limit(r.memory_limit_resolved_bytes, &r.memory_limit_source)
    {
        rows.push(vec!["Memory Limit".to_owned(), mem_limit]);
    }
    rows.push(vec![
        "Outcome".to_owned(),
        fmt_outcome(r.outcome).to_owned(),
    ]);
    out.push_str(&format_md_table(&["Metric", "Value"], &rows));
    append_findings(&mut out, &r.findings);
    out
}

fn render_snapshot(r: &SnapshotReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "## LakeDiff Snapshot: `{}`\n",
        escape_inline_code(&r.source_uri)
    );
    out.push_str("### Summary\n\n");
    let keys_display = if r.key_columns.is_empty() {
        "-".to_owned()
    } else {
        r.key_columns.join(", ")
    };
    let mut rows = vec![
        vec!["Output".to_owned(), r.output_path.clone()],
        vec!["Keys".to_owned(), keys_display],
        vec!["Files".to_owned(), r.file_count.to_string()],
        vec!["Rows".to_owned(), r.row_count.to_string()],
        vec![
            "Canonicalized Floats".to_owned(),
            r.canonicalized_float_count.to_string(),
        ],
    ];
    if let Some(mem_limit) =
        format_memory_limit(r.memory_limit_resolved_bytes, &r.memory_limit_source)
    {
        rows.push(vec!["Memory Limit".to_owned(), mem_limit]);
    }
    rows.extend([
        vec![
            "Schema Fingerprint".to_owned(),
            r.schema_fingerprint.clone(),
        ],
        vec!["Key Fingerprint".to_owned(), r.key_fingerprint.clone()],
        vec!["Outcome".to_owned(), fmt_outcome(r.outcome).to_owned()],
    ]);
    out.push_str(&format_md_table(&["Metric", "Value"], &rows));
    append_findings(&mut out, &r.findings);
    out
}

fn render_suite(r: &SuiteReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "## LakeDiff Suite: `{}` -> `{}`\n",
        escape_inline_code(&r.left_root),
        escape_inline_code(&r.right_root)
    );
    let _ = writeln!(
        out,
        "- **Config:** `{}`\n- **Outcome:** {}\n",
        escape_inline_code(&r.config_path),
        fmt_outcome(r.outcome)
    );

    out.push_str("### Summary\n\n");
    let mut summary_rows = vec![
        vec!["Tables Total".to_owned(), r.tables_total.to_string()],
        vec!["Tables Clean".to_owned(), r.tables_clean.to_string()],
        vec![
            "Tables With Findings".to_owned(),
            r.tables_with_findings.to_string(),
        ],
        vec!["Tables Errored".to_owned(), r.tables_errored.to_string()],
        vec!["Total Added".to_owned(), r.total_added.to_string()],
        vec!["Total Removed".to_owned(), r.total_removed.to_string()],
        vec!["Total Modified".to_owned(), r.total_modified.to_string()],
        vec![
            "Total Within Tolerance".to_owned(),
            r.total_within_tolerance.to_string(),
        ],
    ];
    if let Some(mem_limit) =
        format_memory_limit(r.memory_limit_resolved_bytes, &r.memory_limit_source)
    {
        summary_rows.push(vec!["Memory Limit".to_owned(), mem_limit]);
    }
    summary_rows.push(vec![
        "Outcome".to_owned(),
        fmt_outcome(r.outcome).to_owned(),
    ]);
    out.push_str(&format_md_table(&["Metric", "Value"], &summary_rows));

    if !r.tables.is_empty() {
        out.push_str("\n### Tables\n\n");
        let rows: Vec<Vec<String>> = r
            .tables
            .iter()
            .map(|t| {
                let contract = match t.contract_passed {
                    Some(true) => "PASS".to_owned(),
                    Some(false) => "FAIL".to_owned(),
                    None => "-".to_owned(),
                };
                let top_cols = if t.top_changed_columns.is_empty() {
                    "-".to_owned()
                } else {
                    t.top_changed_columns.join(", ")
                };
                vec![
                    t.name.clone(),
                    fmt_suite_table_status(t.status).to_owned(),
                    t.added.to_string(),
                    t.removed.to_string(),
                    t.modified.to_string(),
                    t.within_tolerance_rows.to_string(),
                    contract,
                    top_cols,
                ]
            })
            .collect();
        out.push_str(&format_md_table(
            &[
                "Table",
                "Status",
                "Added",
                "Removed",
                "Modified",
                "Within-Tol",
                "Contract",
                "Top Changed Columns",
            ],
            &rows,
        ));
    }

    let errored_tables: Vec<(&str, &str)> = r
        .tables
        .iter()
        .filter_map(|t| t.error.as_deref().map(|err| (t.name.as_str(), err)))
        .collect();
    if !errored_tables.is_empty() {
        out.push_str("\n### Table Errors\n\n");
        for (name, err) in errored_tables {
            let _ = writeln!(out, "- `{}`: {}", escape_inline_code(name), escape_md(err));
        }
    }

    append_findings(&mut out, &r.findings);
    out
}

fn render_init(r: &InitReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "## LakeDiff Init: `{}`\n",
        escape_inline_code(&r.target_uri)
    );
    let _ = writeln!(
        out,
        "- **Tables Discovered:** {}\n- **Contracts Written:** {}\n- **Outcome:** {}\n",
        r.tables.len(),
        r.contracts_written.len(),
        fmt_outcome(r.outcome)
    );
    if !r.tables.is_empty() {
        out.push_str("### Discovered Tables\n\n");
        let rows = init_table_rows(&r.tables);
        out.push_str(&format_md_table(
            &[
                "Table",
                "Path",
                "Rows",
                "Keyless",
                "Keys",
                "Vector Cols",
                "Suspected Binary Vectors",
                "Contract",
            ],
            &rows,
        ));
    }
    if !r.contracts_written.is_empty() {
        out.push_str("\n### Contracts Written\n\n");
        for path in &r.contracts_written {
            let _ = writeln!(out, "- `{}`", escape_inline_code(path));
        }
    }
    append_findings(&mut out, &r.findings);
    out
}

fn append_metadata_diff(out: &mut String, entries: &[MetadataDiffEntry]) {
    if entries.is_empty() {
        return;
    }
    out.push_str("\n### Metadata Diff\n\n");
    let rows = metadata_diff_rows(entries);
    out.push_str(&format_md_table(
        &["Key", "Left Values", "Right Values"],
        &rows,
    ));
}

fn append_expect_results(out: &mut String, results: &[RuleResult]) {
    if results.is_empty() {
        return;
    }
    out.push_str("\n### Expectations\n\n");
    let rows = expect_result_rows(results);
    out.push_str(&format_md_table(
        &["Rule", "Column", "Status", "Failed", "Message"],
        &rows,
    ));
}

fn append_shapley_attributions(
    out: &mut String,
    reports: &[lakediff_core::shapley::DimensionAttributionReport],
) {
    if reports.is_empty() {
        return;
    }
    out.push_str("\n### Shapley Attributions\n\n");
    for rep in reports {
        let metric_col = rep.metric_col.as_deref().unwrap_or("-");
        let _ = writeln!(
            out,
            "- **Dimension:** `{}` | **Metric:** {} (`{}`) | **Delta:** {:.4} | **Residual:** {:.4} | **Simpson:** {} | **Overflowed:** {} | **Unknown:** {}\n",
            escape_inline_code(&rep.dimension),
            fmt_shapley_metric(rep.metric),
            escape_inline_code(metric_col),
            rep.delta_total,
            rep.residual,
            fmt_yes_no(rep.simpson_flag),
            fmt_yes_no(rep.overflowed),
            fmt_yes_no(rep.status_unknown),
        );
        if !rep.slices.is_empty() {
            let rows = shapley_slice_rows(&rep.slices);
            out.push_str(&format_md_table(
                &[
                    "Slice",
                    "Contribution",
                    "Left Count",
                    "Right Count",
                    "Rate Effect",
                    "Mix Effect",
                ],
                &rows,
            ));
        }
    }
}

fn append_transition_matrix(out: &mut String, summaries: &[ColumnTransitionSummary]) {
    if summaries.is_empty() {
        return;
    }
    out.push_str("\n### Transition Matrix\n\n");
    for col in summaries {
        let _ = writeln!(
            out,
            "- **Column:** `{}` (modified: {}, truncated: {})\n",
            escape_inline_code(&col.column),
            col.total_modified,
            fmt_yes_no(col.truncated),
        );
        if !col.pairs.is_empty() {
            let rows = transition_pair_rows(&col.pairs);
            out.push_str(&format_md_table(
                &["From", "To", "Count", "% Modified"],
                &rows,
            ));
        }
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::collections::BTreeMap;

    use lakediff_core::schema::{SchemaDiff, SchemaMode};
    use lakediff_engine::report::{ColumnAttributionDetail, DiffSample, SegmentAttribution};

    use super::*;

    #[test]
    fn markdown_renders_diff_escapes_pipes_and_newlines_and_discloses_hash_only() {
        let mut attribution = BTreeMap::new();
        attribution.insert("col|pipe".to_owned(), 1);

        let mut changed_columns = BTreeMap::new();
        changed_columns.insert(
            "col|pipe".to_owned(),
            ("a|b\nc".to_owned(), "x|y\nz".to_owned()),
        );

        let diff = DiffReport {
            left_uri: "base.snap".to_owned(),
            right_uri: "right.parquet".to_owned(),
            against_snap: Some("base.snap".to_owned()),
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 10,
            right_rows: 10,
            added: 0,
            removed: 1,
            modified: 1,
            within_tolerance_rows: 0,
            exported_diff_path: None,
            exported_diff_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 0,
            pruned_rows: 0,
            scan_path: String::new(),
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            spill_triggered: false,
            l2_spill_triggered: false,
            duplicate_pk_count: 0,
            left_duplicate_pk_count: 0,
            right_duplicate_pk_count: 0,
            left_duplicate_pk_samples: Vec::new(),
            right_duplicate_pk_samples: Vec::new(),
            left_duplicate_stats: None,
            right_duplicate_stats: None,
            canonicalized_float_count: 2,
            baseline_hash_only: true,
            schema_diff: SchemaDiff::default(),
            attribution_mode: AttributionMode::Exact,
            column_attribution: attribution,
            column_attribution_details: Vec::new(),
            segment_attribution: Vec::new(),
            samples: vec![
                DiffSample {
                    kind: SampleKind::Removed,
                    key: "hash:0x00000000000000000000000000000001 (snapshot hashes only; baseline file unavailable)".to_owned(),
                    pk_hash: Some("0x00000000000000000000000000000001".to_owned()),
                    values: BTreeMap::new(),
                    changed_columns: BTreeMap::new(),
                },
                DiffSample {
                    kind: SampleKind::Modified,
                    key: "id=1".to_owned(),
                    pk_hash: None,
                    values: BTreeMap::new(),
                    changed_columns,
                },
            ],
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
            findings: vec![],
            outcome: ExitOutcome::Finding,
        };

        let out = render(&ReportPayload::Diff(Box::new(diff)));
        assert!(out.contains("### Summary"));
        assert!(out.contains("| --- | --- |"));
        assert!(
            out.contains("snapshot hashes only (hash-only; original baseline file unavailable)")
        );
        assert!(out.contains("hash:0x00000000000000000000000000000001"));
        assert!(out.contains("col\\|pipe"));
        assert!(out.contains("a\\|b c -> x\\|y z"));
        assert!(out.contains("| Canonicalized Floats | 2 |"));

        let snap = SnapshotReport {
            output_path: "out.snap".to_owned(),
            source_uri: "data.parquet".to_owned(),
            key_columns: vec!["id".to_owned()],
            row_count: 5,
            file_count: 1,
            schema_fingerprint: "0x01".to_owned(),
            key_fingerprint: "0x02".to_owned(),
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let snap_out = render(&ReportPayload::Snapshot(snap));
        assert!(snap_out.starts_with("## LakeDiff Snapshot:"));
        assert!(snap_out.contains("| Output | out.snap |"));
    }

    #[test]
    fn markdown_escapes_carriage_returns_in_cells() {
        let mut changed_columns = BTreeMap::new();
        changed_columns.insert("v".to_owned(), ("a\rb".to_owned(), "c\r\nd".to_owned()));
        let diff = DiffReport {
            left_uri: "l.parquet".to_owned(),
            right_uri: "r.parquet".to_owned(),
            against_snap: None,
            key_columns: vec!["k|1".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 1,
            right_rows: 1,
            added: 0,
            removed: 0,
            modified: 1,
            within_tolerance_rows: 0,
            exported_diff_path: None,
            exported_diff_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 0,
            pruned_rows: 0,
            scan_path: String::new(),
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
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
            samples: vec![DiffSample {
                kind: SampleKind::Modified,
                key: "row|1\r\nx".to_owned(),
                pk_hash: None,
                values: BTreeMap::new(),
                changed_columns,
            }],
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
            findings: vec![],
            outcome: ExitOutcome::Finding,
        };
        let out = render(&ReportPayload::Diff(Box::new(diff)));
        assert!(!out.contains('\r'));
        assert!(out.contains("row\\|1 x"));
        assert!(out.contains("v: a b -> c d"));
        for line in out.lines().filter(|l| l.starts_with('|')) {
            assert!(!line.contains('\r'));
        }

        let check_rep = CheckReport {
            uri: "ducklake:sqlite:cat.sqlite@2".to_owned(),
            baseline_uri: Some("base.json".to_owned()),
            contract_path: Some("contract.toml".to_owned()),
            total_files: 1,
            total_rows: 50,
            unique_spill_triggered: false,
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            rules: vec![lakediff_engine::report::RuleResult {
                duplicate_stats: None,
                duplicate_key_samples: Vec::new(),
                violation_samples: Vec::new(),
                redacted: false,
                rule_id: "contract.regex".to_owned(),
                column: Some("s|col".to_owned()),
                passed: false,
                failed_count: 1,
                message: "bad\r\nval".to_owned(),
            }],
            drift: BTreeMap::new(),
            vector_drift: Vec::new(),
            stitching_drift: Vec::new(),
            findings: vec![],
            outcome: ExitOutcome::Finding,
        };
        let check_md = render(&ReportPayload::Check(check_rep));
        assert!(!check_md.contains('\r'));
        assert!(check_md.contains("s\\|col"));
        assert!(check_md.contains("bad val"));

        let inspect_rep = InspectReport {
            uri: "data.parquet".to_owned(),
            total_files: 1,
            total_rows: 50,
            total_bytes: 1024,
            total_row_groups: 1,
            max_estimated_page_bytes: 0,
            max_estimated_page_column: None,
            file_kv_metadata: BTreeMap::new(),
            columns: vec![lakediff_engine::report::InspectColumnSummary {
                name: "col|1".to_owned(),
                arrow_type: "Utf8".to_owned(),
                null_count: Some(0),
                distinct_count: Some(10),
                nan_count: None,
                min_display: Some("a\r\nb".to_owned()),
                max_display: Some("z".to_owned()),
                min_is_exact: true,
                max_is_exact: true,
                stats_status: StatsStatus::Exact,
                has_bloom_filter: false,
                has_column_index: true,
                has_offset_index: true,
                is_sorted_asc: false,
            }],
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let insp_md = render(&ReportPayload::Inspect(inspect_rep));
        assert!(!insp_md.contains('\r'));
        assert!(insp_md.contains("col\\|1"));
        assert!(insp_md.contains("a b"));
    }

    #[test]
    fn markdown_sanitizes_ansi_controls_backticks_and_renders_enriched_attribution() {
        let diff = DiffReport {
            left_uri: "left`1.parquet".to_owned(),
            right_uri: "right\x1b[31m.parquet\n".to_owned(),
            against_snap: None,
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 100,
            right_rows: 100,
            added: 0,
            removed: 0,
            modified: 5,
            within_tolerance_rows: 0,
            exported_diff_path: None,
            exported_diff_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 0,
            pruned_rows: 0,
            scan_path: String::new(),
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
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
            schema_diff: SchemaDiff {
                added: vec!["new\x1b[31m_col\0".to_owned()],
                removed: vec![],
                changed: vec![],
                shared_columns: vec!["id".to_owned()],
            },
            attribution_mode: AttributionMode::Sampled,
            column_attribution: BTreeMap::new(),
            column_attribution_details: vec![ColumnAttributionDetail {
                column: "price".to_owned(),
                modified_count: 5,
                denominator: 100,
                match_pct: 95.0,
                null_to_val: 1,
                val_to_null: 0,
                mean_delta: Some(2.5),
                max_abs_delta: Some(10.0),
            }],
            segment_attribution: vec![SegmentAttribution {
                kind: SampleKind::Modified,
                column: "tier\x1b[31m".to_owned(),
                value: "pro\0|a".to_owned(),
                segment_count: 4,
                support_pct: 80.0,
                baseline_pct: 20.0,
                lift: 4.0,
                js_surprise: 0.5,
            }],
            samples: vec![DiffSample {
                kind: SampleKind::Modified,
                key: "k=1".to_owned(),
                pk_hash: None,
                values: BTreeMap::new(),
                changed_columns: BTreeMap::new(),
            }],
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
            findings: vec![],
            outcome: ExitOutcome::Finding,
        };

        let out = render(&ReportPayload::Diff(Box::new(diff)));
        assert!(!out.contains('\x1b'));
        assert!(!out.contains('\0'));
        assert!(out.contains("## LakeDiff Diff: `left\\`1.parquet` -> `right.parquet\\n`"));
        assert!(out.contains("- **Added Columns:** new_col\\0"));
        assert!(out.contains("### Column Attribution (sampled)"));
        assert!(out.contains(
            "| Column | Modified | Match % | Null->Val | Val->Null | Mean Delta | Max \\|Delta\\| |"
        ));
        assert!(out.contains("| price | 5 | 95.0% | 1 | 0 | 2.5000 | 10.0000 |"));
        assert!(out.contains("### Change Concentration\n\n-> 80.0% of modified rows have tier = 'pro\\0\\|a' (4.00x over-represented)"));

        let conc_idx = out.find("### Change Concentration").unwrap();
        let samp_idx = out.find("### Samples").unwrap();
        assert!(conc_idx < samp_idx);
    }

    #[test]
    fn markdown_renders_pruned_row_groups_and_memory_limit_across_reports() {
        let diff = DiffReport {
            left_uri: "left.parquet".to_owned(),
            right_uri: "right.parquet".to_owned(),
            against_snap: None,
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 2,
            right_files: 2,
            left_rows: 100,
            right_rows: 100,
            added: 0,
            removed: 0,
            modified: 1,
            within_tolerance_rows: 0,
            exported_diff_path: None,
            exported_diff_rows: 0,
            pruned_files: 1,
            pruned_row_groups: 3,
            pruned_rows: 50,
            scan_path: "path_a".to_owned(),
            memory_limit_resolved_bytes: 128 * 1024 * 1024,
            memory_limit_source: "explicit".to_owned(),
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
            samples: vec![],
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
            findings: vec![],
            outcome: ExitOutcome::Finding,
        };
        let diff_md = render(&ReportPayload::Diff(Box::new(diff)));
        assert!(diff_md.contains("| Pruned Files | 1 |"));
        assert!(diff_md.contains("| Pruned Row Groups | 3 |"));
        assert!(
            diff_md.contains("| Memory Limit | 128 MiB (134217728 bytes) (source: explicit) |")
        );

        let snap = SnapshotReport {
            output_path: "out.snap".to_owned(),
            source_uri: "data.parquet".to_owned(),
            key_columns: vec!["id".to_owned()],
            row_count: 10,
            file_count: 1,
            schema_fingerprint: "0x01".to_owned(),
            key_fingerprint: "0x02".to_owned(),
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 2 * 1024 * 1024 * 1024,
            memory_limit_source: "macos_sysctl".to_owned(),
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let snap_md = render(&ReportPayload::Snapshot(snap));
        assert!(
            snap_md.contains("| Memory Limit | 2 GiB (2147483648 bytes) (source: macos_sysctl) |")
        );

        let check_rep = CheckReport {
            uri: "data.parquet".to_owned(),
            baseline_uri: None,
            contract_path: None,
            total_files: 1,
            total_rows: 10,
            unique_spill_triggered: false,
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 64 * 1024 * 1024,
            memory_limit_source: "cgroup_v2|line\n".to_owned(),
            rules: vec![],
            drift: BTreeMap::new(),
            vector_drift: Vec::new(),
            stitching_drift: Vec::new(),
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let check_md = render(&ReportPayload::Check(check_rep));
        assert!(
            check_md.contains(
                "- **Memory Limit:** 64 MiB (67108864 bytes) (source: cgroup_v2\\|line )"
            )
        );

        let unset_diff = DiffReport {
            left_uri: "l.parquet".to_owned(),
            right_uri: "r.parquet".to_owned(),
            against_snap: None,
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 10,
            right_rows: 10,
            added: 0,
            removed: 0,
            modified: 0,
            within_tolerance_rows: 0,
            exported_diff_path: None,
            exported_diff_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 0,
            pruned_rows: 0,
            scan_path: String::new(),
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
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
            samples: vec![],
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
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let unset_md = render(&ReportPayload::Diff(Box::new(unset_diff)));
        assert!(!unset_md.contains("Pruned Row Groups"));
        assert!(!unset_md.contains("Memory Limit"));
        assert!(!unset_md.contains("Within Tolerance"));
        assert!(!unset_md.contains("Exported Diff"));
    }

    #[test]
    fn markdown_renders_diff_tolerance_export_and_suite_report() {
        let diff = DiffReport {
            left_uri: "left.parquet".to_owned(),
            right_uri: "right.parquet".to_owned(),
            against_snap: None,
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 10,
            right_rows: 10,
            added: 1,
            removed: 0,
            modified: 2,
            within_tolerance_rows: 6,
            exported_diff_path: Some("diff|out.parquet".to_owned()),
            exported_diff_rows: 3,
            pruned_files: 0,
            pruned_row_groups: 0,
            pruned_rows: 0,
            scan_path: String::new(),
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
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
            samples: vec![],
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
            findings: vec![],
            outcome: ExitOutcome::Finding,
        };
        let diff_md = render(&ReportPayload::Diff(Box::new(diff)));
        assert!(diff_md.contains("| Within Tolerance | 6 |"));
        assert!(diff_md.contains("| Exported Diff | diff\\|out.parquet (3 rows) |"));

        let suite = SuiteReport {
            tables_skipped: 0,
            as_of: None,
            failures: Vec::new(),
            left_root: "v1".to_owned(),
            right_root: "v2".to_owned(),
            config_path: "suite.toml".to_owned(),
            tables_total: 2,
            tables_clean: 1,
            tables_with_findings: 1,
            tables_errored: 0,
            total_added: 3,
            total_removed: 1,
            total_modified: 2,
            total_within_tolerance: 5,
            tables: vec![
                lakediff_engine::report::SuiteTableReport {
                    name: "users".to_owned(),
                    left_uri: "v1/users".to_owned(),
                    right_uri: "v2/users".to_owned(),
                    status: SuiteTableStatus::Clean,
                    outcome: ExitOutcome::Clean,
                    added: 0,
                    removed: 0,
                    modified: 0,
                    within_tolerance_rows: 5,
                    pruned_files: 0,
                    pruned_row_groups: 0,
                    contract_passed: Some(true),
                    top_changed_columns: vec![],
                    error: None,
                    diff_report: None,
                    check_report: None,
                    dirty_keys_path: None,
                    dirty_key_count: None,
                },
                lakediff_engine::report::SuiteTableReport {
                    name: "orders|v2".to_owned(),
                    left_uri: "v1/orders".to_owned(),
                    right_uri: "v2/orders".to_owned(),
                    status: SuiteTableStatus::MissingLeft,
                    outcome: ExitOutcome::Finding,
                    added: 3,
                    removed: 1,
                    modified: 2,
                    within_tolerance_rows: 0,
                    pruned_files: 0,
                    pruned_row_groups: 0,
                    contract_passed: Some(false),
                    top_changed_columns: vec!["amt".to_owned(), "qty\x1b[31m".to_owned()],
                    error: Some("missing\x1b[31m|left".to_owned()),
                    diff_report: None,
                    check_report: None,
                    dirty_keys_path: None,
                    dirty_key_count: None,
                },
            ],
            findings: vec![Finding {
                rule_id: "suite.missing_left".to_owned(),
                severity: Severity::Warning,
                column: None,
                message: "left missing".to_owned(),
                location: Some("v1/orders".to_owned()),
            }],
            outcome: ExitOutcome::Finding,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
        };

        let suite_md = render(&ReportPayload::Suite(Box::new(suite)));
        assert!(!suite_md.contains('\x1b'));
        assert!(suite_md.contains("## LakeDiff Suite: `v1` -> `v2`"));
        assert!(suite_md.contains(
            "| Table | Status | Added | Removed | Modified | Within-Tol | Contract | Top Changed Columns |"
        ));
        assert!(suite_md.contains("| users | Clean | 0 | 0 | 0 | 5 | PASS | - |"));
        assert!(
            suite_md.contains("| orders\\|v2 | Missing Left | 3 | 1 | 2 | 0 | FAIL | amt, qty |")
        );
        assert!(suite_md.contains("### Table Errors"));
        assert!(suite_md.contains("- `orders|v2`: missing\\|left"));
        assert!(suite_md.contains("suite.missing_left"));
    }

    #[test]
    fn markdown_renders_v05_vector_keyless_page_skip_triage_and_stitching() {
        let diff = DiffReport {
            left_uri: "l.parquet".to_owned(),
            right_uri: "r.parquet".to_owned(),
            against_snap: None,
            key_columns: vec![],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 100,
            right_rows: 100,
            added: 2,
            removed: 1,
            modified: 0,
            within_tolerance_rows: 0,
            exported_diff_path: None,
            exported_diff_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 0,
            pruned_rows: 0,
            scan_path: String::new(),
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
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
            samples: vec![],
            metadata_diff: Vec::new(),
            pruning_disabled_reason: None,
            expect_results: Vec::new(),
            shapley_attributions: Vec::new(),
            transition_matrix: Vec::new(),
            keyless: true,
            iblt_fast_path: true,
            page_skip: Some(lakediff_source::traits::PageSkipSummary {
                spans_skipped: 2,
                rows_skipped: 64,
                fallback_reason: Some("dense_hits".to_owned()),
            }),
            vector_diff: vec![lakediff_engine::report::VectorDiffSummary {
                column: "emb".to_owned(),
                matched_pairs: 90,
                within_tolerance_pairs: 85,
                drifted_pairs: 5,
                zero_vector_pairs: 0,
                nan_vector_pairs: 0,
                dim_mismatch_rows: 0,
                mean_cosine_distance: 0.012345,
                max_cosine_distance: 0.25,
                max_norm_rel_delta: 0.125,
                sw2: Some(lakediff_core::vector_drift::Sw2Report {
                    metric_name: "sw2_64_rademacher".to_owned(),
                    directions: 64,
                    cells_per_direction: 128,
                    estimate: 0.04,
                    lower_bound: 0.02,
                    upper_bound: 0.06,
                }),
            }],
            triage_pack_path: Some("triage.parquet".to_owned()),
            triage_pack_rows: 8,
            dirty_keys_path: None,
            dirty_key_count: None,
            findings: vec![],
            outcome: ExitOutcome::Finding,
        };
        let diff_md = render(&ReportPayload::Diff(Box::new(diff)));
        assert!(diff_md.contains("| Keyless | yes |"));
        assert!(diff_md.contains("| IBLT Fast Path | yes |"));
        assert!(diff_md.contains("| Page Skip | 2 spans (64 rows; fallback: dense_hits) |"));
        assert!(diff_md.contains("| Triage Pack | triage.parquet (8 rows) |"));
        assert!(diff_md.contains("### Vector Diff"));
        assert!(diff_md.contains("sw2_64_rademacher: 0.040000 [0.020000, 0.060000]"));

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
                status: DriftStatus::Drifted,
                dim: Some(128),
                baseline_count: 100,
                current_count: 100,
                baseline_null_count: 0,
                current_null_count: 0,
                baseline_zero_count: 0,
                current_zero_count: 0,
                baseline_nan_count: 0,
                current_nan_count: 0,
                dim_mismatch_rows: 0,
                sw2: Some(lakediff_core::vector_drift::Sw2Report {
                    metric_name: "sw2_64_rademacher".to_owned(),
                    directions: 64,
                    cells_per_direction: 128,
                    estimate: 0.15,
                    lower_bound: 0.10,
                    upper_bound: 0.20,
                }),
                reason: None,
            }],
            stitching_drift: vec![lakediff_engine::report::StitchingDriftReport {
                vector_column: "emb".to_owned(),
                tabular_column: "category".to_owned(),
                status: StitchingStatus::Ok,
                cjsd_bits: 0.321,
                mi_corr_left: 0.45,
                mi_corr_right: 0.12,
                n_left: 100,
                n_right: 100,
                active_cells: 12,
                reason: None,
            }],
            findings: vec![],
            outcome: ExitOutcome::Finding,
        };
        let check_md = render(&ReportPayload::Check(check));
        assert!(check_md.contains("### Vector Drift"));
        assert!(check_md.contains("sw2_64_rademacher"));
        assert!(check_md.contains("[0.100000, 0.200000]"));
        assert!(check_md.contains("### Stitching Drift"));
        assert!(check_md.contains("0.321000"));
        assert!(check_md.contains("0.4500 / 0.1200"));
    }
}
