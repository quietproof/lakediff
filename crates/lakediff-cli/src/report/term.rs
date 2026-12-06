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

fn fmt_outcome(outcome: ExitOutcome) -> &'static str {
    match outcome {
        ExitOutcome::Clean => "CLEAN",
        ExitOutcome::Finding => "FINDING",
        ExitOutcome::Error => "ERROR",
    }
}

fn fmt_severity(severity: Severity) -> &'static str {
    match severity {
        Severity::Info => "INFO",
        Severity::Warning => "WARN",
        Severity::Error => "ERROR",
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
        DriftStatus::Drifted => "DRIFTED",
        DriftStatus::Unknown => "UNKNOWN",
    }
}

fn fmt_stitching_status(status: StitchingStatus) -> &'static str {
    match status {
        StitchingStatus::Ok => "OK",
        StitchingStatus::Unknown => "UNKNOWN",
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
        SuiteTableStatus::Clean => "CLEAN",
        SuiteTableStatus::Finding => "FINDING",
        SuiteTableStatus::MissingLeft => "MISSING_LEFT",
        SuiteTableStatus::MissingRight => "MISSING_RIGHT",
        SuiteTableStatus::Error => "ERROR",
        SuiteTableStatus::SkippedIdentical => "SKIPPED_IDENTICAL",
    }
}

fn fmt_opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "-".to_owned(), |n| n.to_string())
}

fn fmt_opt_str(v: Option<&str>) -> String {
    v.unwrap_or("-").to_owned()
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
    let clean_source = sanitize_display(source);
    match (bytes > 0, !source.is_empty()) {
        (true, true) => Some(format!(
            "{} (source: {clean_source})",
            format_memory_bytes(bytes)
        )),
        (true, false) => Some(format_memory_bytes(bytes)),
        (false, true) => Some(format!("source: {clean_source}")),
        (false, false) => None,
    }
}

fn format_ascii_table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let sanitized_headers: Vec<String> = headers.iter().map(|h| sanitize_display(h)).collect();
    let sanitized_rows: Vec<Vec<String>> = rows
        .iter()
        .map(|row| row.iter().map(|c| sanitize_display(c)).collect())
        .collect();

    let mut widths: Vec<usize> = sanitized_headers
        .iter()
        .map(|h| h.chars().count())
        .collect();
    for row in &sanitized_rows {
        for (i, cell) in row.iter().enumerate() {
            if let Some(w) = widths.get_mut(i) {
                *w = (*w).max(cell.chars().count());
            }
        }
    }

    let mut out = String::new();
    let write_row = |buf: &mut String, cells: &[String]| {
        for (i, cell) in cells.iter().enumerate() {
            if i > 0 {
                buf.push_str(" | ");
            }
            let w = widths.get(i).copied().unwrap_or(0);
            let char_len = cell.chars().count();
            buf.push_str(cell);
            for _ in char_len..w {
                buf.push(' ');
            }
        }
        buf.push('\n');
    };

    write_row(&mut out, &sanitized_headers);

    for (i, w) in widths.iter().enumerate() {
        if i > 0 {
            out.push_str("-+-");
        }
        for _ in 0..*w {
            out.push('-');
        }
    }
    out.push('\n');

    for row in &sanitized_rows {
        write_row(&mut out, row);
    }
    out
}

fn append_findings(out: &mut String, findings: &[Finding]) {
    if findings.is_empty() {
        return;
    }
    out.push_str("\nFindings:\n");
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
    out.push_str(&format_ascii_table(
        &["Severity", "Rule", "Column", "Message"],
        &rows,
    ));
}

fn render_inspect(r: &InspectReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Inspect: {}", sanitize_display(&r.uri));
    let _ = writeln!(
        out,
        "Files: {} | Rows: {} | Bytes: {} | Row Groups: {} | Outcome: {}",
        r.total_files,
        r.total_rows,
        r.total_bytes,
        r.total_row_groups,
        fmt_outcome(r.outcome)
    );
    if r.max_estimated_page_bytes > 0 {
        let col = r
            .max_estimated_page_column
            .as_deref()
            .map(sanitize_display)
            .unwrap_or_else(|| "-".to_owned());
        let _ = writeln!(
            out,
            "Max Estimated Page: {} (column: {col})",
            format_memory_bytes(r.max_estimated_page_bytes as usize)
        );
    }

    if !r.columns.is_empty() {
        out.push('\n');
        let rows: Vec<Vec<String>> = r
            .columns
            .iter()
            .map(|c| {
                let mut idx_flags = String::new();
                if c.has_bloom_filter {
                    idx_flags.push('B');
                }
                if c.has_column_index {
                    idx_flags.push('C');
                }
                if c.has_offset_index {
                    idx_flags.push('O');
                }
                if c.is_sorted_asc {
                    idx_flags.push('S');
                }
                if idx_flags.is_empty() {
                    idx_flags.push('-');
                }
                vec![
                    c.name.clone(),
                    c.arrow_type.clone(),
                    fmt_opt_u64(c.null_count),
                    fmt_opt_u64(c.distinct_count),
                    fmt_opt_u64(c.nan_count),
                    fmt_opt_str(c.min_display.as_deref()),
                    fmt_opt_str(c.max_display.as_deref()),
                    fmt_stats_status(c.status_or_fallback()).to_owned(),
                    idx_flags,
                ]
            })
            .collect();
        out.push_str(&format_ascii_table(
            &[
                "Column", "Type", "Nulls", "NDV", "NaNs", "Min", "Max", "Stats", "Indexes",
            ],
            &rows,
        ));
    }

    append_findings(&mut out, &r.findings);
    out
}

trait InspectColExt {
    fn status_or_fallback(&self) -> StatsStatus;
}

impl InspectColExt for lakediff_engine::report::InspectColumnSummary {
    fn status_or_fallback(&self) -> StatsStatus {
        self.stats_status
    }
}

fn render_meta_diff(r: &MetaDiffReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "MetaDiff: {} -> {} (mode: {})",
        sanitize_display(&r.left_uri),
        sanitize_display(&r.right_uri),
        fmt_schema_mode(r.schema_mode)
    );
    let _ = writeln!(
        out,
        "Left: {} files, {} rows, {} bytes | Right: {} files, {} rows, {} bytes | Outcome: {}",
        r.left_files,
        r.left_rows,
        r.left_bytes,
        r.right_files,
        r.right_rows,
        r.right_bytes,
        fmt_outcome(r.outcome)
    );

    if !r.schema_diff.added.is_empty() {
        let added: Vec<String> = r
            .schema_diff
            .added
            .iter()
            .map(|c| sanitize_display(c))
            .collect();
        let _ = writeln!(out, "Added columns: {}", added.join(", "));
    }
    if !r.schema_diff.removed.is_empty() {
        let removed: Vec<String> = r
            .schema_diff
            .removed
            .iter()
            .map(|c| sanitize_display(c))
            .collect();
        let _ = writeln!(out, "Removed columns: {}", removed.join(", "));
    }

    if !r.schema_diff.changed.is_empty() {
        out.push_str("\nSchema Changes:\n");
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
        out.push_str(&format_ascii_table(
            &["Column", "Left Type", "Right Type", "Compatibility"],
            &rows,
        ));
    }

    if !r.column_stats.is_empty() {
        out.push_str("\nColumn Stats:\n");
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
        out.push_str(&format_ascii_table(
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
    let _ = writeln!(out, "Check: {}", sanitize_display(&r.uri));
    if let Some(b) = &r.baseline_uri {
        let _ = writeln!(out, "Baseline: {}", sanitize_display(b));
    }
    if let Some(c) = &r.contract_path {
        let _ = writeln!(out, "Contract: {}", sanitize_display(c));
    }
    let _ = writeln!(
        out,
        "Files: {} | Rows: {} | Unique Spill: {} | Canonicalized Floats: {} | Outcome: {}",
        r.total_files,
        r.total_rows,
        if r.unique_spill_triggered {
            "yes"
        } else {
            "no"
        },
        r.canonicalized_float_count,
        fmt_outcome(r.outcome)
    );
    if let Some(mem_limit) =
        format_memory_limit(r.memory_limit_resolved_bytes, &r.memory_limit_source)
    {
        let _ = writeln!(out, "Memory Limit: {mem_limit}");
    }

    if !r.rules.is_empty() {
        out.push_str("\nContract Rules:\n");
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
        out.push_str(&format_ascii_table(
            &["Rule", "Column", "Status", "Failed", "Message"],
            &rows,
        ));
    }

    if !r.drift.is_empty() {
        out.push_str("\nDistribution Drift:\n");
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
        out.push_str(&format_ascii_table(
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
        out.push_str("\nVector Drift:\n");
        let rows = vector_drift_rows(&r.vector_drift, fmt_drift_status);
        out.push_str(&format_ascii_table(
            &[
                "Column", "Status", "Dim", "Metric", "Estimate", "Bounds", "Reason",
            ],
            &rows,
        ));
    }

    if !r.stitching_drift.is_empty() {
        out.push_str("\nStitching Drift:\n");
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
        out.push_str(&format_ascii_table(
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
    let keys_display = if r.key_columns.is_empty() {
        "-".to_owned()
    } else {
        r.key_columns
            .iter()
            .map(|k| sanitize_display(k))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if let Some(snap) = &r.against_snap {
        let _ = writeln!(
            out,
            "Diff (against snapshot {}): {} (mode: {}, keys: {})",
            sanitize_display(snap),
            sanitize_display(&r.right_uri),
            fmt_schema_mode(r.schema_mode),
            keys_display
        );
    } else {
        let _ = writeln!(
            out,
            "Diff: {} -> {} (mode: {}, keys: {})",
            sanitize_display(&r.left_uri),
            sanitize_display(&r.right_uri),
            fmt_schema_mode(r.schema_mode),
            keys_display
        );
    }

    let _ = writeln!(
        out,
        "Left: {} files, {} rows | Right: {} files, {} rows | Outcome: {}",
        r.left_files,
        r.left_rows,
        r.right_files,
        r.right_rows,
        fmt_outcome(r.outcome)
    );
    if r.pruned_row_groups > 0 {
        let _ = writeln!(
            out,
            "Added: {} | Removed: {} | Modified: {} | Pruned: {} files ({} rows) | Pruned Row Groups: {}",
            r.added, r.removed, r.modified, r.pruned_files, r.pruned_rows, r.pruned_row_groups
        );
    } else {
        let _ = writeln!(
            out,
            "Added: {} | Removed: {} | Modified: {} | Pruned: {} files ({} rows)",
            r.added, r.removed, r.modified, r.pruned_files, r.pruned_rows
        );
    }
    if r.within_tolerance_rows > 0 {
        let _ = writeln!(out, "Within Tolerance: {} rows", r.within_tolerance_rows);
    }
    if let Some(path) = &r.dirty_keys_path {
        let _ = writeln!(
            out,
            "Dirty Keys: {} ({} keys)",
            sanitize_display(path),
            r.dirty_key_count.unwrap_or(0)
        );
    }
    for (side, samples) in [
        ("Left", &r.left_duplicate_pk_samples),
        ("Right", &r.right_duplicate_pk_samples),
    ] {
        if !samples.is_empty() {
            let _ = writeln!(
                out,
                "{side} Duplicate Keys: {}",
                super::duplicate_sample_lines(samples).join("; ")
            );
        }
    }
    if let Some(path) = &r.exported_diff_path {
        let _ = writeln!(
            out,
            "Exported Diff: {} ({} rows)",
            sanitize_display(path),
            r.exported_diff_rows
        );
    }
    if let Some(path) = &r.triage_pack_path {
        let _ = writeln!(
            out,
            "Triage Pack: {} ({} rows)",
            sanitize_display(path),
            r.triage_pack_rows
        );
    }
    if r.keyless || r.iblt_fast_path {
        let _ = writeln!(
            out,
            "Keyless: {} | IBLT Fast Path: {}",
            fmt_yes_no(r.keyless),
            fmt_yes_no(r.iblt_fast_path),
        );
    }
    if let Some(ps) = &r.page_skip {
        if let Some(reason) = &ps.fallback_reason {
            let _ = writeln!(
                out,
                "Page Skip: {} spans ({} rows) | Fallback: {}",
                ps.spans_skipped,
                ps.rows_skipped,
                sanitize_display(reason)
            );
        } else {
            let _ = writeln!(
                out,
                "Page Skip: {} spans ({} rows)",
                ps.spans_skipped, ps.rows_skipped
            );
        }
    }
    let _ = writeln!(
        out,
        "Spill: {} | L2 Spill: {} | Duplicate PKs: {} | Canonicalized Floats: {} | Attribution: {}",
        fmt_yes_no(r.spill_triggered),
        fmt_yes_no(r.l2_spill_triggered),
        r.duplicate_pk_count,
        r.canonicalized_float_count,
        fmt_attribution_mode(r.attribution_mode)
    );
    if let Some(mem_limit) =
        format_memory_limit(r.memory_limit_resolved_bytes, &r.memory_limit_source)
    {
        let _ = writeln!(out, "Memory Limit: {mem_limit}");
    }
    if let Some(reason) = &r.pruning_disabled_reason {
        let _ = writeln!(out, "Pruning Disabled: {}", sanitize_display(reason));
    }
    if r.baseline_hash_only {
        let _ = writeln!(
            out,
            "Baseline: snapshot hashes only (hash-only; original baseline file unavailable)"
        );
    }

    if !r.schema_diff.added.is_empty() {
        let added: Vec<String> = r
            .schema_diff
            .added
            .iter()
            .map(|c| sanitize_display(c))
            .collect();
        let _ = writeln!(out, "Added columns: {}", added.join(", "));
    }
    if !r.schema_diff.removed.is_empty() {
        let removed: Vec<String> = r
            .schema_diff
            .removed
            .iter()
            .map(|c| sanitize_display(c))
            .collect();
        let _ = writeln!(out, "Removed columns: {}", removed.join(", "));
    }
    if !r.schema_diff.changed.is_empty() {
        out.push_str("\nSchema Changes:\n");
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
        out.push_str(&format_ascii_table(
            &["Column", "Left Type", "Right Type", "Compatibility"],
            &rows,
        ));
    }

    if !r.column_attribution_details.is_empty() {
        if r.attribution_mode == AttributionMode::Sampled {
            out.push_str("\nColumn Attribution (sampled):\n");
        } else {
            out.push_str("\nColumn Attribution:\n");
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
        out.push_str(&format_ascii_table(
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
            out.push_str("\nColumn Attribution (sampled):\n");
        } else {
            out.push_str("\nColumn Attribution:\n");
        }
        let rows: Vec<Vec<String>> = r
            .column_attribution
            .iter()
            .map(|(col, count)| vec![col.clone(), count.to_string()])
            .collect();
        out.push_str(&format_ascii_table(&["Column", "Modified Rows"], &rows));
    }

    if !r.segment_attribution.is_empty() {
        out.push_str("\nChange Concentration:\n");
        for seg in &r.segment_attribution {
            let _ = writeln!(
                out,
                "-> {:.1}% of {} rows have {} = '{}' ({:.2}x over-represented)",
                seg.support_pct,
                fmt_sample_kind(seg.kind),
                sanitize_display(&seg.column),
                sanitize_display(&seg.value),
                seg.lift,
            );
        }
    }

    if !r.samples.is_empty() {
        out.push_str("\nSamples:\n");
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
        out.push_str(&format_ascii_table(&["Kind", "Key", "Details"], &rows));
    }

    append_metadata_diff(&mut out, &r.metadata_diff);
    if !r.vector_diff.is_empty() {
        out.push_str("\nVector Diff:\n");
        let rows = vector_diff_rows(&r.vector_diff);
        out.push_str(&format_ascii_table(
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

fn render_snapshot(r: &SnapshotReport) -> String {
    let mut out = String::new();
    let keys_display = if r.key_columns.is_empty() {
        "-".to_owned()
    } else {
        r.key_columns
            .iter()
            .map(|k| sanitize_display(k))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let _ = writeln!(
        out,
        "Snapshot: {} -> {}",
        sanitize_display(&r.source_uri),
        sanitize_display(&r.output_path)
    );
    let _ = writeln!(
        out,
        "Files: {} | Rows: {} | Keys: {} | Canonicalized Floats: {} | Outcome: {}",
        r.file_count,
        r.row_count,
        keys_display,
        r.canonicalized_float_count,
        fmt_outcome(r.outcome)
    );
    if let Some(mem_limit) =
        format_memory_limit(r.memory_limit_resolved_bytes, &r.memory_limit_source)
    {
        let _ = writeln!(out, "Memory Limit: {mem_limit}");
    }
    let _ = writeln!(
        out,
        "Schema Fingerprint: {} | Key Fingerprint: {}",
        sanitize_display(&r.schema_fingerprint),
        sanitize_display(&r.key_fingerprint)
    );
    append_findings(&mut out, &r.findings);
    out
}

fn render_hash(r: &HashReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Hash: {}", sanitize_display(&r.uri));
    let _ = writeln!(
        out,
        "Format: {} | Files: {} | Rows: {} | Columns: {} | Outcome: {}",
        sanitize_display(&r.format_version),
        r.files_hashed,
        r.row_count,
        r.columns.len(),
        fmt_outcome(r.outcome)
    );
    let _ = writeln!(
        out,
        "Digest (BLAKE3): {}",
        sanitize_display(&r.digest_blake3)
    );
    let _ = writeln!(out, "Schema Digest: {}", sanitize_display(&r.schema_digest));
    if let Some(mem_limit) =
        format_memory_limit(r.memory_limit_resolved_bytes, &r.memory_limit_source)
    {
        let _ = writeln!(out, "Memory Limit: {mem_limit}");
    }
    append_findings(&mut out, &r.findings);
    out
}

fn render_suite(r: &SuiteReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Suite: {} -> {} (config: {})",
        sanitize_display(&r.left_root),
        sanitize_display(&r.right_root),
        sanitize_display(&r.config_path)
    );
    let _ = writeln!(
        out,
        "Tables: {} total ({} clean, {} findings, {} errored) | Outcome: {}",
        r.tables_total,
        r.tables_clean,
        r.tables_with_findings,
        r.tables_errored,
        fmt_outcome(r.outcome)
    );
    if r.total_within_tolerance > 0 {
        let _ = writeln!(
            out,
            "Added: {} | Removed: {} | Modified: {} | Within Tolerance: {}",
            r.total_added, r.total_removed, r.total_modified, r.total_within_tolerance
        );
    } else {
        let _ = writeln!(
            out,
            "Added: {} | Removed: {} | Modified: {}",
            r.total_added, r.total_removed, r.total_modified
        );
    }
    if let Some(mem_limit) =
        format_memory_limit(r.memory_limit_resolved_bytes, &r.memory_limit_source)
    {
        let _ = writeln!(out, "Memory Limit: {mem_limit}");
    }

    if !r.tables.is_empty() {
        out.push_str("\nTables:\n");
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
        out.push_str(&format_ascii_table(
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

    if r.tables_skipped > 0 {
        let _ = writeln!(out, "\nSkipped (identical inputs): {}", r.tables_skipped);
    }
    let dirty: Vec<&lakediff_engine::report::SuiteTableReport> = r
        .tables
        .iter()
        .filter(|t| t.dirty_keys_path.is_some())
        .collect();
    if !dirty.is_empty() {
        out.push_str("\nDirty Keys:\n");
        for t in dirty {
            let _ = writeln!(
                out,
                "- {}: {} ({} keys)",
                sanitize_display(&t.name),
                sanitize_display(t.dirty_keys_path.as_deref().unwrap_or("-")),
                t.dirty_key_count.unwrap_or(0)
            );
        }
    }
    if !r.failures.is_empty() {
        out.push_str("\nFailures:\n");
        for f in &r.failures {
            let _ = writeln!(
                out,
                "- {} [{}] {}: {}",
                sanitize_display(&f.table),
                sanitize_display(&f.kind),
                sanitize_display(&f.rule_id),
                sanitize_display(&f.message)
            );
        }
    }

    let errored_tables: Vec<(&str, &str)> = r
        .tables
        .iter()
        .filter_map(|t| t.error.as_deref().map(|err| (t.name.as_str(), err)))
        .collect();
    if !errored_tables.is_empty() {
        out.push_str("\nTable Errors:\n");
        for (name, err) in errored_tables {
            let _ = writeln!(
                out,
                "- {}: {}",
                sanitize_display(name),
                sanitize_display(err)
            );
        }
    }

    append_findings(&mut out, &r.findings);
    out
}

fn render_init(r: &InitReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Init: {} | Outcome: {}",
        sanitize_display(&r.target_uri),
        fmt_outcome(r.outcome)
    );
    let _ = writeln!(
        out,
        "Tables Discovered: {} | Contracts Written: {}",
        r.tables.len(),
        r.contracts_written.len()
    );
    if !r.tables.is_empty() {
        out.push_str("\nDiscovered Tables:\n");
        let rows = init_table_rows(&r.tables);
        out.push_str(&format_ascii_table(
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
        out.push_str("\nContracts Written:\n");
        for path in &r.contracts_written {
            let _ = writeln!(out, "- {}", sanitize_display(path));
        }
    }
    append_findings(&mut out, &r.findings);
    out
}

fn append_metadata_diff(out: &mut String, entries: &[MetadataDiffEntry]) {
    if entries.is_empty() {
        return;
    }
    out.push_str("\nMetadata Diff:\n");
    let rows = metadata_diff_rows(entries);
    out.push_str(&format_ascii_table(
        &["Key", "Left Values", "Right Values"],
        &rows,
    ));
}

fn append_expect_results(out: &mut String, results: &[RuleResult]) {
    if results.is_empty() {
        return;
    }
    out.push_str("\nExpectations:\n");
    let rows = expect_result_rows(results);
    out.push_str(&format_ascii_table(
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
    out.push_str("\nShapley Attributions:\n");
    for rep in reports {
        let metric_col = rep.metric_col.as_deref().unwrap_or("-");
        let _ = writeln!(
            out,
            "- Dimension: {} | Metric: {} ({}) | Delta: {:.4} | Residual: {:.4} | Simpson: {} | Overflowed: {} | Unknown: {}",
            sanitize_display(&rep.dimension),
            fmt_shapley_metric(rep.metric),
            sanitize_display(metric_col),
            rep.delta_total,
            rep.residual,
            fmt_yes_no(rep.simpson_flag),
            fmt_yes_no(rep.overflowed),
            fmt_yes_no(rep.status_unknown),
        );
        if !rep.slices.is_empty() {
            let rows = shapley_slice_rows(&rep.slices);
            out.push_str(&format_ascii_table(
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
    out.push_str("\nTransition Matrix:\n");
    for col in summaries {
        let _ = writeln!(
            out,
            "- Column: {} (modified: {}, truncated: {})",
            sanitize_display(&col.column),
            col.total_modified,
            fmt_yes_no(col.truncated),
        );
        if !col.pairs.is_empty() {
            let rows = transition_pair_rows(&col.pairs);
            out.push_str(&format_ascii_table(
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
    fn term_renders_diff_against_and_snapshot() {
        let mut attribution = BTreeMap::new();
        attribution.insert("amount".to_owned(), 2);

        let mut changed_columns = BTreeMap::new();
        changed_columns.insert("amount".to_owned(), ("10.0".to_owned(), "12.5".to_owned()));

        let diff = DiffReport {
            left_uri: "base.snap".to_owned(),
            right_uri: "right.parquet".to_owned(),
            against_snap: Some("base.snap".to_owned()),
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 100,
            right_rows: 101,
            added: 2,
            removed: 1,
            modified: 2,
            within_tolerance_rows: 0,
            exported_diff_path: None,
            exported_diff_rows: 0,
            pruned_files: 1,
            pruned_row_groups: 0,
            pruned_rows: 50,
            scan_path: String::new(),
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            spill_triggered: true,
            l2_spill_triggered: false,
            duplicate_pk_count: 0,
            left_duplicate_pk_count: 0,
            right_duplicate_pk_count: 0,
            left_duplicate_pk_samples: Vec::new(),
            right_duplicate_pk_samples: Vec::new(),
            left_duplicate_stats: None,
            right_duplicate_stats: None,
            canonicalized_float_count: 3,
            baseline_hash_only: true,
            schema_diff: SchemaDiff::default(),
            attribution_mode: AttributionMode::Exact,
            column_attribution: attribution,
            column_attribution_details: Vec::new(),
            segment_attribution: Vec::new(),
            samples: vec![
                DiffSample {
                    kind: SampleKind::Removed,
                    key: "hash:0x0000000000000000000000000000002a (snapshot hashes only; baseline file unavailable)".to_owned(),
                    pk_hash: Some("0x0000000000000000000000000000002a".to_owned()),
                    values: BTreeMap::new(),
                    changed_columns: BTreeMap::new(),
                },
                DiffSample {
                    kind: SampleKind::Modified,
                    key: "id=7".to_owned(),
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
        assert!(out.contains("Added: 2 | Removed: 1 | Modified: 2"));
        assert!(out.contains("Canonicalized Floats: 3"));
        assert!(
            out.contains("snapshot hashes only (hash-only; original baseline file unavailable)")
        );
        assert!(out.contains("hash:0x0000000000000000000000000000002a"));
        assert!(out.contains("Outcome: FINDING"));

        let snap = SnapshotReport {
            output_path: "out.snap".to_owned(),
            source_uri: "data.parquet".to_owned(),
            key_columns: vec!["id".to_owned()],
            row_count: 10,
            file_count: 1,
            schema_fingerprint: "0xabc".to_owned(),
            key_fingerprint: "0xdef".to_owned(),
            canonicalized_float_count: 1,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let snap_out = render(&ReportPayload::Snapshot(snap));
        assert!(snap_out.contains("Outcome: CLEAN"));
        assert!(snap_out.contains("Canonicalized Floats: 1"));
    }

    #[test]
    fn term_sanitizes_ansi_controls_and_aligns_utf8_and_renders_enriched_attribution() {
        let mut changed_columns = BTreeMap::new();
        changed_columns.insert(
            "café".to_owned(),
            ("\x1b[31mbad\x1b[0m".to_owned(), "ok\nline\0".to_owned()),
        );

        let diff = DiffReport {
            left_uri: "left\x1b[31m.parquet".to_owned(),
            right_uri: "right\n.parquet".to_owned(),
            against_snap: None,
            key_columns: vec!["id\0".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 100,
            right_rows: 100,
            added: 0,
            removed: 0,
            modified: 10,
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
            attribution_mode: AttributionMode::Sampled,
            column_attribution: BTreeMap::new(),
            column_attribution_details: vec![ColumnAttributionDetail {
                column: "café".to_owned(),
                modified_count: 10,
                denominator: 100,
                match_pct: 90.0,
                null_to_val: 2,
                val_to_null: 1,
                mean_delta: Some(1.25),
                max_abs_delta: Some(5.5),
            }],
            segment_attribution: vec![SegmentAttribution {
                kind: SampleKind::Modified,
                column: "region\x1b[31m".to_owned(),
                value: "EU\n1".to_owned(),
                segment_count: 8,
                support_pct: 80.0,
                baseline_pct: 25.0,
                lift: 3.2,
                js_surprise: 0.4,
            }],
            samples: vec![DiffSample {
                kind: SampleKind::Modified,
                key: "k=1".to_owned(),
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
        assert!(!out.contains('\x1b'));
        assert!(!out.contains('\0'));
        assert!(out.contains("Diff: left.parquet -> right\\n.parquet (mode: evolve, keys: id\\0)"));
        assert!(out.contains("Column Attribution (sampled):"));
        assert!(out.contains(
            "Column | Modified | Match % | Null->Val | Val->Null | Mean Delta | Max |Delta|"
        ));
        assert!(
            out.contains(
                "café   | 10       | 90.0%   | 2         | 1         | 1.2500     | 5.5000"
            )
        );
        assert!(out.contains("Change Concentration:\n-> 80.0% of modified rows have region = 'EU\\n1' (3.20x over-represented)"));
        assert!(out.contains("café: bad -> ok\\nline\\0"));

        // Verify Change Concentration appears right above Samples:
        let conc_idx = out.find("Change Concentration:").unwrap();
        let samp_idx = out.find("Samples:").unwrap();
        assert!(conc_idx < samp_idx);
    }

    #[test]
    fn term_renders_pruned_row_groups_and_memory_limit_across_reports() {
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
            pruned_row_groups: 4,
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
        let diff_out = render(&ReportPayload::Diff(Box::new(diff)));
        assert!(diff_out.contains("Pruned: 1 files (50 rows) | Pruned Row Groups: 4"));
        assert!(diff_out.contains("Memory Limit: 128 MiB (134217728 bytes) (source: explicit)"));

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
        let snap_out = render(&ReportPayload::Snapshot(snap));
        assert!(snap_out.contains("Memory Limit: 2 GiB (2147483648 bytes) (source: macos_sysctl)"));

        let check_rep = CheckReport {
            uri: "data.parquet".to_owned(),
            baseline_uri: None,
            contract_path: None,
            total_files: 1,
            total_rows: 10,
            unique_spill_triggered: false,
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 64 * 1024 * 1024,
            memory_limit_source: "cgroup_v2\x1b[31m\n".to_owned(),
            rules: vec![],
            drift: BTreeMap::new(),
            vector_drift: Vec::new(),
            stitching_drift: Vec::new(),
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let check_out = render(&ReportPayload::Check(check_rep));
        assert!(!check_out.contains('\x1b'));
        assert!(check_out.contains("Memory Limit: 64 MiB (67108864 bytes) (source: cgroup_v2\\n)"));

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
        let unset_out = render(&ReportPayload::Diff(Box::new(unset_diff)));
        assert!(!unset_out.contains("Pruned Row Groups"));
        assert!(!unset_out.contains("Memory Limit"));
        assert!(!unset_out.contains("Within Tolerance"));
        assert!(!unset_out.contains("Exported Diff"));
    }

    #[test]
    fn term_renders_diff_tolerance_export_and_suite_report() {
        let diff = DiffReport {
            left_uri: "l.parquet".to_owned(),
            right_uri: "r.parquet".to_owned(),
            against_snap: None,
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 10,
            right_rows: 10,
            added: 1,
            removed: 0,
            modified: 1,
            within_tolerance_rows: 4,
            exported_diff_path: Some("out/diff_\x1b[31m1\x1b[0m.parquet".to_owned()),
            exported_diff_rows: 2,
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
        let diff_out = render(&ReportPayload::Diff(Box::new(diff)));
        assert!(diff_out.contains("Within Tolerance: 4 rows"));
        assert!(diff_out.contains("Exported Diff: out/diff_1.parquet (2 rows)"));
        assert!(!diff_out.contains('\x1b'));

        let suite = SuiteReport {
            tables_skipped: 0,
            as_of: None,
            failures: Vec::new(),
            left_root: "v1\x1b[31m".to_owned(),
            right_root: "v2".to_owned(),
            config_path: "suite.toml".to_owned(),
            tables_total: 3,
            tables_clean: 1,
            tables_with_findings: 1,
            tables_errored: 1,
            total_added: 3,
            total_removed: 1,
            total_modified: 2,
            total_within_tolerance: 7,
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
                    within_tolerance_rows: 7,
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
                    name: "orders".to_owned(),
                    left_uri: "v1/orders".to_owned(),
                    right_uri: "v2/orders".to_owned(),
                    status: SuiteTableStatus::Finding,
                    outcome: ExitOutcome::Finding,
                    added: 3,
                    removed: 1,
                    modified: 2,
                    within_tolerance_rows: 0,
                    pruned_files: 0,
                    pruned_row_groups: 0,
                    contract_passed: Some(false),
                    top_changed_columns: vec!["amount\x1b[31m".to_owned(), "status".to_owned()],
                    error: None,
                    diff_report: None,
                    check_report: None,
                    dirty_keys_path: None,
                    dirty_key_count: None,
                },
                lakediff_engine::report::SuiteTableReport {
                    name: "events".to_owned(),
                    left_uri: "v1/events".to_owned(),
                    right_uri: "v2/events".to_owned(),
                    status: SuiteTableStatus::Error,
                    outcome: ExitOutcome::Error,
                    added: 0,
                    removed: 0,
                    modified: 0,
                    within_tolerance_rows: 0,
                    pruned_files: 0,
                    pruned_row_groups: 0,
                    contract_passed: None,
                    top_changed_columns: vec![],
                    error: Some("bad\nparquet".to_owned()),
                    diff_report: None,
                    check_report: None,
                    dirty_keys_path: None,
                    dirty_key_count: None,
                },
            ],
            findings: vec![Finding {
                rule_id: "diff.row_changes".to_owned(),
                severity: Severity::Warning,
                column: None,
                message: "orders changed".to_owned(),
                location: Some("v2/orders".to_owned()),
            }],
            outcome: ExitOutcome::Error,
            memory_limit_resolved_bytes: 128 * 1024 * 1024,
            memory_limit_source: "explicit".to_owned(),
        };

        let suite_out = render(&ReportPayload::Suite(Box::new(suite)));
        assert!(!suite_out.contains('\x1b'));
        assert!(suite_out.contains("Suite: v1 -> v2 (config: suite.toml)"));
        assert!(
            suite_out.contains("Tables: 3 total (1 clean, 1 findings, 1 errored) | Outcome: ERROR")
        );
        assert!(suite_out.contains("Added: 3 | Removed: 1 | Modified: 2 | Within Tolerance: 7"));
        assert!(suite_out.contains("Memory Limit: 128 MiB (134217728 bytes) (source: explicit)"));
        assert!(suite_out.contains("Table"));
        assert!(suite_out.contains("Top Changed Columns"));
        assert!(suite_out.contains("amount, status"));
        assert!(suite_out.contains("PASS"));
        assert!(suite_out.contains("FAIL"));
        assert!(suite_out.contains("- events: bad\\nparquet"));
        assert!(suite_out.contains("diff.row_changes"));
    }

    #[test]
    fn term_renders_v05_vector_keyless_page_skip_triage_and_stitching() {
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
                spans_skipped: 3,
                rows_skipped: 120,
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
        let diff_out = render(&ReportPayload::Diff(Box::new(diff)));
        assert!(diff_out.contains("Keyless: yes | IBLT Fast Path: yes"));
        assert!(diff_out.contains("Page Skip: 3 spans (120 rows) | Fallback: dense_hits"));
        assert!(diff_out.contains("Triage Pack: triage.parquet (8 rows)"));
        assert!(diff_out.contains("Vector Diff:"));
        assert!(diff_out.contains("sw2_64_rademacher: 0.040000 [0.020000, 0.060000]"));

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
        let check_out = render(&ReportPayload::Check(check));
        assert!(check_out.contains("Vector Drift:"));
        assert!(check_out.contains("sw2_64_rademacher"));
        assert!(check_out.contains("[0.100000, 0.200000]"));
        assert!(check_out.contains("Stitching Drift:"));
        assert!(check_out.contains("0.321000"));
        assert!(check_out.contains("0.4500 / 0.1200"));
    }
}
