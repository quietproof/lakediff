use lakediff_core::{LakeDiffError, Result};

use super::ReportPayload;

pub(crate) fn render(payload: &ReportPayload) -> Result<String> {
    let serialized = match payload {
        ReportPayload::Inspect(report) => serde_json::to_string_pretty(report),
        ReportPayload::MetaDiff(report) => serde_json::to_string_pretty(report),
        ReportPayload::Diff(report) => serde_json::to_string_pretty(report),
        ReportPayload::Check(report) => serde_json::to_string_pretty(report),
        ReportPayload::Snapshot(report) => serde_json::to_string_pretty(report),
        ReportPayload::Suite(report) => serde_json::to_string_pretty(report),
        ReportPayload::Init(report) => serde_json::to_string_pretty(report),
        ReportPayload::Hash(report) => serde_json::to_string_pretty(report),
    };
    serialized
        .map_err(|err| LakeDiffError::External(format!("failed to serialize JSON report: {err}")))
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::collections::BTreeMap;

    use lakediff_core::schema::{SchemaDiff, SchemaMode};
    use lakediff_engine::report::{
        AttributionMode, CheckReport, DiffReport, ExitOutcome, SnapshotReport,
    };

    use super::*;

    #[test]
    fn json_renders_diff_and_snapshot_reports() {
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
            removed: 2,
            modified: 3,
            within_tolerance_rows: 0,
            exported_diff_path: None,
            exported_diff_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 2,
            pruned_rows: 0,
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
            canonicalized_float_count: 4,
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
        let rendered_diff = render(&ReportPayload::Diff(Box::new(diff))).unwrap();
        let val_diff: serde_json::Value = serde_json::from_str(&rendered_diff).unwrap();
        assert_eq!(val_diff["outcome"], "finding");
        assert_eq!(val_diff["added"], 1);
        assert_eq!(val_diff["removed"], 2);
        assert_eq!(val_diff["modified"], 3);
        assert_eq!(val_diff["canonicalized_float_count"], 4);
        assert_eq!(val_diff["pruned_row_groups"], 2);
        assert_eq!(val_diff["scan_path"], "path_a");
        assert_eq!(val_diff["memory_limit_resolved_bytes"], 128 * 1024 * 1024);
        assert_eq!(val_diff["memory_limit_source"], "explicit");

        let snap = SnapshotReport {
            output_path: "out.snap".to_owned(),
            source_uri: "left.parquet".to_owned(),
            key_columns: vec!["id".to_owned()],
            row_count: 10,
            file_count: 1,
            schema_fingerprint: "0x01".to_owned(),
            key_fingerprint: "0x02".to_owned(),
            canonicalized_float_count: 2,
            memory_limit_resolved_bytes: 64 * 1024 * 1024,
            memory_limit_source: "cgroup_v2".to_owned(),
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let rendered_snap = render(&ReportPayload::Snapshot(snap)).unwrap();
        let val_snap: serde_json::Value = serde_json::from_str(&rendered_snap).unwrap();
        assert_eq!(val_snap["outcome"], "clean");
        assert_eq!(val_snap["row_count"], 10);
        assert_eq!(val_snap["canonicalized_float_count"], 2);
        assert_eq!(val_snap["memory_limit_resolved_bytes"], 64 * 1024 * 1024);
        assert_eq!(val_snap["memory_limit_source"], "cgroup_v2");

        let check = CheckReport {
            uri: "left.parquet".to_owned(),
            baseline_uri: None,
            contract_path: None,
            total_rows: 10,
            total_files: 1,
            unique_spill_triggered: false,
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 2 * 1024 * 1024 * 1024,
            memory_limit_source: "macos_sysctl".to_owned(),
            rules: vec![],
            drift: BTreeMap::new(),
            vector_drift: Vec::new(),
            stitching_drift: Vec::new(),
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let rendered_check = render(&ReportPayload::Check(check)).unwrap();
        let val_check: serde_json::Value = serde_json::from_str(&rendered_check).unwrap();
        assert_eq!(
            val_check["memory_limit_resolved_bytes"],
            2_u64 * 1024 * 1024 * 1024
        );
        assert_eq!(val_check["memory_limit_source"], "macos_sysctl");

        // Verify deterministic output across repeated renders.
        assert_eq!(
            render(&ReportPayload::Snapshot(SnapshotReport {
                output_path: "out.snap".to_owned(),
                source_uri: "left.parquet".to_owned(),
                key_columns: vec!["id".to_owned()],
                row_count: 10,
                file_count: 1,
                schema_fingerprint: "0x01".to_owned(),
                key_fingerprint: "0x02".to_owned(),
                canonicalized_float_count: 2,
                memory_limit_resolved_bytes: 64 * 1024 * 1024,
                memory_limit_source: "cgroup_v2".to_owned(),
                findings: vec![],
                outcome: ExitOutcome::Clean,
            }))
            .unwrap(),
            rendered_snap
        );
    }

    #[test]
    fn json_renders_suite_report() {
        use lakediff_engine::report::{SuiteReport, SuiteTableReport, SuiteTableStatus};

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
                SuiteTableReport {
                    name: "users".to_owned(),
                    left_uri: "v1/users".to_owned(),
                    right_uri: "v2/users".to_owned(),
                    status: SuiteTableStatus::Clean,
                    outcome: ExitOutcome::Clean,
                    added: 0,
                    removed: 0,
                    modified: 0,
                    within_tolerance_rows: 5,
                    pruned_files: 1,
                    pruned_row_groups: 2,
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
                    top_changed_columns: vec!["amount".to_owned(), "status".to_owned()],
                    error: None,
                    diff_report: None,
                    check_report: None,
                    dirty_keys_path: None,
                    dirty_key_count: None,
                },
            ],
            findings: vec![],
            outcome: ExitOutcome::Finding,
            memory_limit_resolved_bytes: 128 * 1024 * 1024,
            memory_limit_source: "explicit".to_owned(),
        };

        let rendered = render(&ReportPayload::Suite(Box::new(suite))).unwrap();
        let val: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(val["outcome"], "finding");
        assert_eq!(val["tables_total"], 2);
        assert_eq!(val["total_within_tolerance"], 5);
        assert_eq!(val["tables"][0]["status"], "clean");
        assert_eq!(val["tables"][1]["top_changed_columns"][0], "amount");
    }
}
