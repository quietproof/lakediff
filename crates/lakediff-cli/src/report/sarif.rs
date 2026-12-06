use std::collections::BTreeMap;

use lakediff_core::{LakeDiffError, Result};
use lakediff_engine::report::{ExitOutcome, Severity, SuiteReport, SuiteTableStatus};
use serde::Serialize;

use super::{ReportPayload, sanitize_display};

const SARIF_SCHEMA: &str = "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json";

#[derive(Serialize)]
struct SarifLog {
    #[serde(rename = "$schema")]
    schema: &'static str,
    version: &'static str,
    runs: Vec<SarifRun>,
}

#[derive(Serialize)]
struct SarifRun {
    tool: SarifTool,
    results: Vec<SarifResult>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    invocations: Vec<SarifInvocation>,
}

#[derive(Serialize)]
struct SarifInvocation {
    #[serde(rename = "executionSuccessful")]
    execution_successful: bool,
    #[serde(rename = "exitCode")]
    exit_code: u8,
    properties: SarifSuiteProperties,
}

#[derive(Serialize)]
struct SarifSuiteProperties {
    left_root: String,
    right_root: String,
    config_path: String,
    outcome: ExitOutcome,
    tables_total: usize,
    tables_clean: usize,
    tables_with_findings: usize,
    tables_errored: usize,
    total_added: u64,
    total_removed: u64,
    total_modified: u64,
    total_within_tolerance: u64,
    tables: Vec<SarifSuiteTableSummary>,
}

#[derive(Serialize)]
struct SarifSuiteTableSummary {
    name: String,
    status: SuiteTableStatus,
    outcome: ExitOutcome,
    added: u64,
    removed: u64,
    modified: u64,
    within_tolerance_rows: u64,
    contract_passed: Option<bool>,
    top_changed_columns: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Serialize)]
struct SarifTool {
    driver: SarifDriver,
}

#[derive(Serialize)]
struct SarifDriver {
    name: &'static str,
    version: &'static str,
    rules: Vec<SarifRule>,
}

#[derive(Serialize)]
struct SarifRule {
    id: String,
    #[serde(rename = "shortDescription")]
    short_description: SarifMessage,
}

#[derive(Serialize)]
struct SarifResult {
    #[serde(rename = "ruleId")]
    rule_id: String,
    level: &'static str,
    message: SarifMessage,
    locations: Vec<SarifLocation>,
}

#[derive(Serialize)]
struct SarifMessage {
    text: String,
}

#[derive(Serialize)]
struct SarifLocation {
    #[serde(rename = "physicalLocation")]
    physical_location: SarifPhysicalLocation,
}

#[derive(Serialize)]
struct SarifPhysicalLocation {
    #[serde(rename = "artifactLocation")]
    artifact_location: SarifArtifactLocation,
}

#[derive(Serialize)]
struct SarifArtifactLocation {
    uri: String,
}

fn severity_to_sarif_level(severity: Severity) -> &'static str {
    match severity {
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Info => "note",
    }
}

fn suite_invocation(rep: &SuiteReport) -> SarifInvocation {
    let exit_code = match rep.outcome {
        ExitOutcome::Clean => 0,
        ExitOutcome::Finding => 1,
        ExitOutcome::Error => 2,
    };
    let tables = rep
        .tables
        .iter()
        .map(|t| SarifSuiteTableSummary {
            name: sanitize_display(&t.name),
            status: t.status,
            outcome: t.outcome,
            added: t.added,
            removed: t.removed,
            modified: t.modified,
            within_tolerance_rows: t.within_tolerance_rows,
            contract_passed: t.contract_passed,
            top_changed_columns: t
                .top_changed_columns
                .iter()
                .map(|c| sanitize_display(c))
                .collect(),
            error: t.error.as_deref().map(sanitize_display),
        })
        .collect();
    SarifInvocation {
        execution_successful: rep.outcome != ExitOutcome::Error && rep.tables_errored == 0,
        exit_code,
        properties: SarifSuiteProperties {
            left_root: sanitize_display(&rep.left_root),
            right_root: sanitize_display(&rep.right_root),
            config_path: sanitize_display(&rep.config_path),
            outcome: rep.outcome,
            tables_total: rep.tables_total,
            tables_clean: rep.tables_clean,
            tables_with_findings: rep.tables_with_findings,
            tables_errored: rep.tables_errored,
            total_added: rep.total_added,
            total_removed: rep.total_removed,
            total_modified: rep.total_modified,
            total_within_tolerance: rep.total_within_tolerance,
            tables,
        },
    }
}

pub(crate) fn render(payload: &ReportPayload) -> Result<String> {
    let default_uri = payload.default_uri();
    let mut rule_map: BTreeMap<String, String> = BTreeMap::new();
    let mut results: Vec<SarifResult> = Vec::with_capacity(payload.findings().len());

    for finding in payload.findings() {
        let rule_id = sanitize_display(&finding.rule_id);
        rule_map
            .entry(rule_id.clone())
            .or_insert_with(|| rule_id.clone());
        let uri = sanitize_display(finding.location.as_deref().unwrap_or(default_uri));
        results.push(SarifResult {
            rule_id,
            level: severity_to_sarif_level(finding.severity),
            message: SarifMessage {
                text: sanitize_display(&finding.message),
            },
            locations: vec![SarifLocation {
                physical_location: SarifPhysicalLocation {
                    artifact_location: SarifArtifactLocation { uri },
                },
            }],
        });
    }

    if let ReportPayload::Diff(diff) = payload {
        for rule in diff.expect_results.iter().filter(|r| !r.passed) {
            let rule_id = sanitize_display(&rule.rule_id);
            rule_map
                .entry(rule_id.clone())
                .or_insert_with(|| rule_id.clone());
            results.push(SarifResult {
                rule_id,
                level: "error",
                message: SarifMessage {
                    text: sanitize_display(&rule.message),
                },
                locations: vec![SarifLocation {
                    physical_location: SarifPhysicalLocation {
                        artifact_location: SarifArtifactLocation {
                            uri: sanitize_display(default_uri),
                        },
                    },
                }],
            });
        }
    }

    results.sort_by(|a, b| {
        a.rule_id
            .cmp(&b.rule_id)
            .then_with(|| a.level.cmp(b.level))
            .then_with(|| {
                a.locations
                    .first()
                    .map(|l| l.physical_location.artifact_location.uri.as_str())
                    .cmp(
                        &b.locations
                            .first()
                            .map(|l| l.physical_location.artifact_location.uri.as_str()),
                    )
            })
            .then_with(|| a.message.text.cmp(&b.message.text))
    });

    let rules = rule_map
        .into_iter()
        .map(|(id, desc)| SarifRule {
            id,
            short_description: SarifMessage { text: desc },
        })
        .collect();

    let invocations = match payload {
        ReportPayload::Suite(rep) => vec![suite_invocation(rep)],
        _ => Vec::new(),
    };

    let log = SarifLog {
        schema: SARIF_SCHEMA,
        version: "2.1.0",
        runs: vec![SarifRun {
            tool: SarifTool {
                driver: SarifDriver {
                    name: "lakediff",
                    version: env!("CARGO_PKG_VERSION"),
                    rules,
                },
            },
            results,
            invocations,
        }],
    };

    serde_json::to_string_pretty(&log)
        .map_err(|err| LakeDiffError::External(format!("failed to serialize SARIF report: {err}")))
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::collections::BTreeMap;

    use lakediff_core::schema::{SchemaDiff, SchemaMode};
    use lakediff_engine::report::{
        AttributionMode, DiffReport, ExitOutcome, Finding, InspectReport, SnapshotReport,
    };

    use super::*;

    #[test]
    fn sarif_output_is_2_1_0_and_deterministically_sorted() {
        let report = InspectReport {
            uri: "data/events.parquet".to_owned(),
            total_files: 1,
            total_rows: 100,
            total_bytes: 2048,
            total_row_groups: 1,
            max_estimated_page_bytes: 0,
            max_estimated_page_column: None,
            file_kv_metadata: BTreeMap::new(),
            columns: vec![],
            findings: vec![
                Finding {
                    rule_id: "z_rule".to_owned(),
                    severity: Severity::Warning,
                    column: Some("score".to_owned()),
                    message: "NaN contaminated stats".to_owned(),
                    location: None,
                },
                Finding {
                    rule_id: "a_rule".to_owned(),
                    severity: Severity::Error,
                    column: Some("id".to_owned()),
                    message: "Nulls found".to_owned(),
                    location: Some("data/part-0.parquet".to_owned()),
                },
            ],
            outcome: ExitOutcome::Finding,
        };

        let rendered = render(&ReportPayload::Inspect(report)).unwrap();
        let val: serde_json::Value = serde_json::from_str(&rendered).unwrap();

        assert_eq!(val["$schema"], SARIF_SCHEMA);
        assert_eq!(val["version"], "2.1.0");
        assert_eq!(val["runs"][0]["tool"]["driver"]["name"], "lakediff");

        let rules = val["runs"][0]["tool"]["driver"]["rules"]
            .as_array()
            .unwrap();
        assert_eq!(rules[0]["id"], "a_rule");
        assert_eq!(rules[1]["id"], "z_rule");

        let results = val["runs"][0]["results"].as_array().unwrap();
        assert_eq!(results[0]["ruleId"], "a_rule");
        assert_eq!(results[0]["level"], "error");
        assert_eq!(
            results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
            "data/part-0.parquet"
        );
        assert_eq!(results[1]["ruleId"], "z_rule");
        assert_eq!(results[1]["level"], "warning");
        assert_eq!(
            results[1]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
            "data/events.parquet"
        );
    }

    #[test]
    fn sarif_output_handles_clean_and_finding_diff_and_snapshot() {
        let clean_diff = DiffReport {
            left_uri: "a.parquet".to_owned(),
            right_uri: "b.parquet".to_owned(),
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
        let rendered_clean = render(&ReportPayload::Diff(Box::new(clean_diff))).unwrap();
        let val_clean: serde_json::Value = serde_json::from_str(&rendered_clean).unwrap();
        assert_eq!(val_clean["version"], "2.1.0");
        assert!(
            val_clean["runs"][0]["results"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        let finding_diff = DiffReport {
            left_uri: "base.snap".to_owned(),
            right_uri: "b.parquet".to_owned(),
            against_snap: Some("base.snap".to_owned()),
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 10,
            right_rows: 11,
            added: 1,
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
            baseline_hash_only: true,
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
            findings: vec![Finding {
                rule_id: "diff.row_changes".to_owned(),
                severity: Severity::Warning,
                column: None,
                message: "1 added, 0 removed, 0 modified".to_owned(),
                location: None,
            }],
            outcome: ExitOutcome::Finding,
        };
        let rendered_finding = render(&ReportPayload::Diff(Box::new(finding_diff))).unwrap();
        let val_finding: serde_json::Value = serde_json::from_str(&rendered_finding).unwrap();
        let results = val_finding["runs"][0]["results"].as_array().unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["ruleId"], "diff.row_changes");
        assert_eq!(
            results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
            "b.parquet"
        );

        let snap = SnapshotReport {
            output_path: "out.snap".to_owned(),
            source_uri: "a.parquet".to_owned(),
            key_columns: vec!["id".to_owned()],
            row_count: 10,
            file_count: 1,
            schema_fingerprint: "0x01".to_owned(),
            key_fingerprint: "0x02".to_owned(),
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let rendered_snap = render(&ReportPayload::Snapshot(snap)).unwrap();
        let val_snap: serde_json::Value = serde_json::from_str(&rendered_snap).unwrap();
        assert!(
            val_snap["runs"][0]["results"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        let check_rep = lakediff_engine::report::CheckReport {
            uri: "ducklake:sqlite:cat.sqlite@2".to_owned(),
            baseline_uri: Some("base.profile.json".to_owned()),
            contract_path: Some("contract.toml".to_owned()),
            total_files: 2,
            total_rows: 100,
            unique_spill_triggered: true,
            canonicalized_float_count: 1,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            rules: vec![lakediff_engine::report::RuleResult {
                duplicate_stats: None,
                duplicate_key_samples: Vec::new(),
                violation_samples: Vec::new(),
                redacted: false,
                rule_id: "contract.min".to_owned(),
                column: Some("amt".to_owned()),
                passed: false,
                failed_count: 2,
                message: "2 row(s) below min".to_owned(),
            }],
            drift: BTreeMap::new(),
            vector_drift: Vec::new(),
            stitching_drift: Vec::new(),
            findings: vec![Finding {
                rule_id: "contract.min".to_owned(),
                severity: Severity::Error,
                column: Some("amt".to_owned()),
                message: "2 row(s) below min".to_owned(),
                location: None,
            }],
            outcome: ExitOutcome::Finding,
        };
        let rendered_check = render(&ReportPayload::Check(check_rep)).unwrap();
        let val_check: serde_json::Value = serde_json::from_str(&rendered_check).unwrap();
        assert_eq!(val_check["runs"][0]["results"][0]["ruleId"], "contract.min");
        assert_eq!(
            val_check["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]
                ["uri"],
            "ducklake:sqlite:cat.sqlite@2"
        );

        let inspect_rep = lakediff_engine::report::InspectReport {
            uri: "ducklake:sqlite:cat.sqlite@2".to_owned(),
            total_files: 2,
            total_rows: 100,
            total_bytes: 2048,
            total_row_groups: 2,
            max_estimated_page_bytes: 0,
            max_estimated_page_column: None,
            file_kv_metadata: BTreeMap::new(),
            columns: vec![],
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let rendered_insp = render(&ReportPayload::Inspect(inspect_rep)).unwrap();
        let val_insp: serde_json::Value = serde_json::from_str(&rendered_insp).unwrap();
        assert!(
            val_insp["runs"][0]["results"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(val_insp["runs"][0].get("invocations").is_none());
    }

    #[test]
    fn sarif_renders_suite_findings_and_invocation_summary() {
        use lakediff_engine::report::SuiteTableReport;

        let suite = SuiteReport {
            tables_skipped: 0,
            as_of: None,
            failures: Vec::new(),
            left_root: "s3://bucket/v1\x1b[31m".to_owned(),
            right_root: "s3://bucket/v2".to_owned(),
            config_path: "suite.toml".to_owned(),
            tables_total: 2,
            tables_clean: 1,
            tables_with_findings: 1,
            tables_errored: 0,
            total_added: 2,
            total_removed: 1,
            total_modified: 3,
            total_within_tolerance: 4,
            tables: vec![
                SuiteTableReport {
                    name: "users".to_owned(),
                    left_uri: "s3://bucket/v1/users".to_owned(),
                    right_uri: "s3://bucket/v2/users".to_owned(),
                    status: SuiteTableStatus::Clean,
                    outcome: ExitOutcome::Clean,
                    added: 0,
                    removed: 0,
                    modified: 0,
                    within_tolerance_rows: 4,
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
                SuiteTableReport {
                    name: "orders".to_owned(),
                    left_uri: "s3://bucket/v1/orders".to_owned(),
                    right_uri: "s3://bucket/v2/orders".to_owned(),
                    status: SuiteTableStatus::Finding,
                    outcome: ExitOutcome::Finding,
                    added: 2,
                    removed: 1,
                    modified: 3,
                    within_tolerance_rows: 0,
                    pruned_files: 0,
                    pruned_row_groups: 0,
                    contract_passed: Some(false),
                    top_changed_columns: vec!["amount\x1b[31m".to_owned()],
                    error: None,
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
                message: "orders changed\x1b[0m".to_owned(),
                location: Some("s3://bucket/v2/orders".to_owned()),
            }],
            outcome: ExitOutcome::Finding,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
        };

        let rendered = render(&ReportPayload::Suite(Box::new(suite))).unwrap();
        assert!(!rendered.contains('\x1b'));
        let val: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(val["version"], "2.1.0");
        assert_eq!(val["runs"][0]["results"][0]["ruleId"], "diff.row_changes");
        assert_eq!(
            val["runs"][0]["results"][0]["message"]["text"],
            "orders changed"
        );
        assert_eq!(
            val["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
            "s3://bucket/v2/orders"
        );

        let inv = &val["runs"][0]["invocations"][0];
        assert_eq!(inv["executionSuccessful"], true);
        assert_eq!(inv["exitCode"], 1);
        assert_eq!(inv["properties"]["left_root"], "s3://bucket/v1");
        assert_eq!(inv["properties"]["tables_total"], 2);
        assert_eq!(inv["properties"]["total_within_tolerance"], 4);
        assert_eq!(inv["properties"]["tables"][1]["name"], "orders");
        assert_eq!(
            inv["properties"]["tables"][1]["top_changed_columns"][0],
            "amount"
        );

        let errored_suite = SuiteReport {
            tables_skipped: 0,
            as_of: None,
            failures: Vec::new(),
            left_root: "v1".to_owned(),
            right_root: "v2".to_owned(),
            config_path: "suite.toml".to_owned(),
            tables_total: 1,
            tables_clean: 0,
            tables_with_findings: 0,
            tables_errored: 1,
            total_added: 0,
            total_removed: 0,
            total_modified: 0,
            total_within_tolerance: 0,
            tables: vec![SuiteTableReport {
                name: "broken".to_owned(),
                left_uri: "v1/broken".to_owned(),
                right_uri: "v2/broken".to_owned(),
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
                error: Some("read\x1b[31m failed".to_owned()),
                diff_report: None,
                check_report: None,
                dirty_keys_path: None,
                dirty_key_count: None,
            }],
            findings: vec![],
            outcome: ExitOutcome::Error,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
        };
        let err_rendered = render(&ReportPayload::Suite(Box::new(errored_suite))).unwrap();
        assert!(!err_rendered.contains('\x1b'));
        let err_val: serde_json::Value = serde_json::from_str(&err_rendered).unwrap();
        assert_eq!(
            err_val["runs"][0]["invocations"][0]["executionSuccessful"],
            false
        );
        assert_eq!(err_val["runs"][0]["invocations"][0]["exitCode"], 2);
        assert_eq!(
            err_val["runs"][0]["invocations"][0]["properties"]["tables"][0]["error"],
            "read failed"
        );
    }
}
