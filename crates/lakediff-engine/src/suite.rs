use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use lakediff_core::contract::Contract;
use lakediff_core::expect::DiffExpectation;
use lakediff_core::schema::SchemaMode;
use lakediff_core::vector_drift::VectorSpec;
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_source::{LakeSource, SourceUri, open_source};
use serde::{Deserialize, Serialize};

use crate::report::{
    CheckReport, DiffReport, ExitOutcome, Finding, MaxDiffThreshold, OnDupPolicy, Severity,
    SuiteReport, SuiteTableReport, SuiteTableStatus,
};
use crate::tier0_meta::{MetaDiffOptions, meta_diff};
use crate::tier1_check::{BaselineInput, CheckOptions, check};
use crate::tier2_diff::{DiffOptions, tier2_diff};

const REMOTE_PREFIXES: [&str; 7] = [
    "s3://", "r2://", "gs://", "az://", "http://", "https://", "file://",
];

fn deserialize_opt_schema_mode<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<SchemaMode>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    match opt {
        None => Ok(None),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "evolve" => Ok(Some(SchemaMode::Evolve)),
            "intersect" => Ok(Some(SchemaMode::Intersect)),
            "strict" => Ok(Some(SchemaMode::Strict)),
            other => Err(serde::de::Error::custom(format!(
                "invalid schema_mode `{other}`; expected one of `evolve`, `intersect`, or `strict`"
            ))),
        },
    }
}

/// Top-level multi-table suite configuration loaded from TOML.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SuiteConfig {
    #[serde(default)]
    pub defaults: SuiteDefaults,
    #[serde(default)]
    pub tables: Vec<SuiteTableConfig>,
}

/// Suite-wide defaults inherited by each table unless overridden.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SuiteDefaults {
    pub memory_limit: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_schema_mode")]
    pub schema_mode: Option<SchemaMode>,
    pub on_dup: Option<OnDupPolicy>,
    pub strict: Option<bool>,
    pub float_tol: Option<f64>,
    pub rel_tol: Option<f64>,
    pub max_diff: Option<String>,
    pub sample: Option<usize>,
    pub attribution_samples: Option<usize>,
    #[serde(default)]
    pub select: Vec<String>,
    pub shapley: Option<bool>,
    pub expect: Option<DiffExpectation>,
    pub contract_object: Option<String>,
    pub keyless: Option<bool>,
    #[serde(default)]
    pub vector_columns: Vec<String>,
    pub min_cosine: Option<f64>,
    pub norm_tol: Option<f64>,
}

/// Per-table suite entry defining paths, keys, diff overrides, and optional contract.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SuiteTableConfig {
    pub name: Option<String>,
    #[serde(default)]
    pub path: String,
    pub left_path: Option<String>,
    pub right_path: Option<String>,
    #[serde(default)]
    pub key: Vec<String>,
    #[serde(default)]
    pub ignore_columns: Vec<String>,
    #[serde(default)]
    pub rename: BTreeMap<String, String>,
    #[serde(default, deserialize_with = "deserialize_opt_schema_mode")]
    pub schema_mode: Option<SchemaMode>,
    pub on_dup: Option<OnDupPolicy>,
    pub max_diff: Option<String>,
    pub float_tol: Option<f64>,
    pub rel_tol: Option<f64>,
    pub contract: Option<PathBuf>,
    #[serde(default)]
    pub meta_only: bool,
    #[serde(default)]
    pub allow_missing: bool,
    pub sample: Option<usize>,
    pub attribution_samples: Option<usize>,
    #[serde(default)]
    pub select: Vec<String>,
    pub shapley: Option<bool>,
    pub expect: Option<DiffExpectation>,
    pub contract_object: Option<String>,
    pub keyless: Option<bool>,
    #[serde(default)]
    pub vector_columns: Vec<String>,
    pub min_cosine: Option<f64>,
    pub norm_tol: Option<f64>,
}

/// Runtime options governing `run_suite` execution.
#[derive(Debug, Clone)]
pub struct SuiteRunOptions {
    pub config_path: PathBuf,
    pub memory_limit_override: Option<String>,
    pub strict_override: bool,
    pub fail_fast: bool,
    pub write_diff_dir: Option<PathBuf>,
    pub budget: Arc<MemoryBudget>,
    pub resolved_limit_bytes: usize,
    pub resolved_limit_source: String,
}

impl SuiteConfig {
    /// Parse and validate a [`SuiteConfig`] from a TOML string.
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let config: Self = toml::from_str(input).map_err(|err| {
            LakeDiffError::InvalidContract(format!("failed to parse TOML suite config: {err}"))
        })?;
        config.validate()?;
        Ok(config)
    }

    /// Read, parse, and validate a [`SuiteConfig`] from a TOML file on disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_toml_str(&content)
    }

    /// Return all raw and resolved table/contract paths for containment validation.
    pub fn resolved_paths(
        &self,
        left_root: &str,
        right_root: &str,
        config_path: &Path,
    ) -> Vec<(String, Option<PathBuf>)> {
        let mut out = Vec::with_capacity(self.tables.len() * 3);
        for table in &self.tables {
            if is_right_only(table) {
                if let Some(right_rel) = table.right_path.as_deref() {
                    out.push((
                        join_root_and_path(right_root, right_rel),
                        Some(PathBuf::from(right_rel)),
                    ));
                }
            } else {
                let left_rel = table.left_path.as_deref().unwrap_or(&table.path);
                let right_rel = table.right_path.as_deref().unwrap_or(&table.path);
                out.push((
                    join_root_and_path(left_root, left_rel),
                    Some(PathBuf::from(left_rel)),
                ));
                out.push((
                    join_root_and_path(right_root, right_rel),
                    Some(PathBuf::from(right_rel)),
                ));
            }
            if let Some(contract_ref) = &table.contract {
                let resolved = resolve_contract_path(config_path, contract_ref);
                out.push((
                    resolved.to_string_lossy().into_owned(),
                    Some(contract_ref.clone()),
                ));
            }
        }
        out
    }

    /// Validate all suite defaults and per-table configuration fields.
    pub fn validate(&self) -> Result<()> {
        if let Some(mem) = &self.defaults.memory_limit {
            MemoryBudget::resolve_memory_limit_with_source(mem)?;
        }
        if let Some(max_diff) = &self.defaults.max_diff {
            MaxDiffThreshold::parse(max_diff)?;
        }
        validate_optional_tolerance("defaults.float_tol", self.defaults.float_tol)?;
        validate_optional_tolerance("defaults.rel_tol", self.defaults.rel_tol)?;
        validate_optional_min_cosine("defaults.min_cosine", self.defaults.min_cosine)?;
        validate_optional_tolerance("defaults.norm_tol", self.defaults.norm_tol)?;
        if self.defaults.norm_tol.is_some() && self.defaults.min_cosine.is_none() {
            return Err(LakeDiffError::InvalidContract(
                "defaults.norm_tol requires defaults.min_cosine".to_owned(),
            ));
        }
        for raw_vec in &self.defaults.vector_columns {
            VectorSpec::parse(raw_vec)?;
        }
        if let Some(expect) = &self.defaults.expect {
            expect.validate()?;
        }

        for (idx, table) in self.tables.iter().enumerate() {
            let has_path = !table.path.trim().is_empty();
            let has_left = table
                .left_path
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
            let has_right = table
                .right_path
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
            let valid_symmetric =
                has_path && table.left_path.is_none() && table.right_path.is_none();
            let valid_asymmetric = !has_path && has_left && has_right;
            let right_only = is_right_only(table);
            if right_only && table.contract.is_none() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}] sets only `right_path` (right-only mode) and requires `contract`"
                )));
            }
            let valid_right_only = right_only && table.contract.is_some();
            if !(valid_symmetric || valid_asymmetric || valid_right_only) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}] must set `path`, both `left_path` and `right_path`, or `right_path` with `contract`"
                )));
            }
            let keyless = table.keyless.or(self.defaults.keyless).unwrap_or(false);
            if !valid_right_only && !keyless && !table.meta_only && table.key.is_empty() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}] must specify `key` unless `keyless = true` or `meta_only = true`"
                )));
            }
            if table.key.iter().any(|k| k.trim().is_empty()) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}].key cannot contain empty column names"
                )));
            }
            if let Some(max_diff) = &table.max_diff {
                MaxDiffThreshold::parse(max_diff)?;
            }
            validate_optional_tolerance(&format!("tables[{idx}].float_tol"), table.float_tol)?;
            validate_optional_tolerance(&format!("tables[{idx}].rel_tol"), table.rel_tol)?;
            validate_optional_min_cosine(&format!("tables[{idx}].min_cosine"), table.min_cosine)?;
            validate_optional_tolerance(&format!("tables[{idx}].norm_tol"), table.norm_tol)?;
            if table.norm_tol.or(self.defaults.norm_tol).is_some()
                && table.min_cosine.or(self.defaults.min_cosine).is_none()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}].norm_tol requires min_cosine"
                )));
            }
            for raw_vec in &table.vector_columns {
                VectorSpec::parse(raw_vec)?;
            }
            if let Some(contract) = &table.contract
                && contract.as_os_str().is_empty()
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}].contract cannot be empty"
                )));
            }
            if table.meta_only && (table.expect.is_some() || self.defaults.expect.is_some()) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}] sets `meta_only = true` which cannot be combined with `expect` assertions"
                )));
            }
            if let Some(expect) = &table.expect {
                expect.validate()?;
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_optional_tolerance(field: &str, value: Option<f64>) -> Result<()> {
    if let Some(v) = value
        && (!v.is_finite() || v < 0.0)
    {
        return Err(LakeDiffError::InvalidContract(format!(
            "{field} ({v}) must be finite and >= 0.0"
        )));
    }
    Ok(())
}

pub(crate) fn validate_optional_min_cosine(field: &str, value: Option<f64>) -> Result<()> {
    if let Some(v) = value
        && (!v.is_finite() || !(-1.0..=1.0).contains(&v))
    {
        return Err(LakeDiffError::InvalidContract(format!(
            "{field} ({v}) must be finite and in [-1.0, 1.0]"
        )));
    }
    Ok(())
}

/// Execute all configured tables sequentially so peak RSS stays bounded to one table at a time.
pub async fn run_suite(
    left_root: &str,
    right_root: &str,
    config: &SuiteConfig,
    opts: &SuiteRunOptions,
) -> Result<SuiteReport> {
    config.validate()?;

    let (budget, resolved_limit_bytes, resolved_limit_source) =
        if opts.memory_limit_override.is_none()
            && let Some(cfg_limit) = config.defaults.memory_limit.as_deref()
        {
            let resolved = MemoryBudget::resolve_memory_limit_with_source(cfg_limit)?;
            (
                Arc::new(MemoryBudget::new(resolved.bytes)),
                resolved.bytes,
                resolved.source.as_str().to_owned(),
            )
        } else {
            (
                Arc::clone(&opts.budget),
                opts.resolved_limit_bytes,
                opts.resolved_limit_source.clone(),
            )
        };

    if let Some(dir) = &opts.write_diff_dir {
        std::fs::create_dir_all(dir)?;
    }

    let mut tables = Vec::with_capacity(config.tables.len());
    let mut findings = Vec::new();
    let mut tables_clean = 0usize;
    let mut tables_with_findings = 0usize;
    let mut tables_errored = 0usize;
    let mut total_added = 0u64;
    let mut total_removed = 0u64;
    let mut total_modified = 0u64;
    let mut total_within_tolerance = 0u64;
    let mut suite_outcome = ExitOutcome::Clean;

    for table in &config.tables {
        let table_result =
            run_single_table(left_root, right_root, config, table, opts, &budget).await;

        let table_outcome = table_result.report.outcome;
        suite_outcome = suite_outcome.max(table_outcome);

        match table_outcome {
            ExitOutcome::Clean => tables_clean += 1,
            ExitOutcome::Finding => tables_with_findings += 1,
            ExitOutcome::Error => tables_errored += 1,
        }

        total_added = total_added.saturating_add(table_result.report.added);
        total_removed = total_removed.saturating_add(table_result.report.removed);
        total_modified = total_modified.saturating_add(table_result.report.modified);
        total_within_tolerance =
            total_within_tolerance.saturating_add(table_result.report.within_tolerance_rows);

        findings.extend(table_result.findings);
        tables.push(table_result.report);

        if opts.fail_fast && table_outcome != ExitOutcome::Clean {
            break;
        }
    }

    Ok(SuiteReport {
        tables_skipped: 0,
        as_of: None,
        failures: Vec::new(),
        left_root: left_root.to_owned(),
        right_root: right_root.to_owned(),
        config_path: opts.config_path.display().to_string(),
        tables_total: tables.len(),
        tables_clean,
        tables_with_findings,
        tables_errored,
        total_added,
        total_removed,
        total_modified,
        total_within_tolerance,
        tables,
        findings,
        outcome: suite_outcome,
        memory_limit_resolved_bytes: resolved_limit_bytes,
        memory_limit_source: resolved_limit_source,
    })
}

struct SingleTableOutcome {
    report: SuiteTableReport,
    findings: Vec<Finding>,
}

async fn run_single_table(
    left_root: &str,
    right_root: &str,
    config: &SuiteConfig,
    table: &SuiteTableConfig,
    opts: &SuiteRunOptions,
    budget: &Arc<MemoryBudget>,
) -> SingleTableOutcome {
    let table_name = resolve_table_name(table);
    let left_rel = table.left_path.as_deref().unwrap_or(&table.path);
    let right_rel = table.right_path.as_deref().unwrap_or(&table.path);
    let contract_object = table
        .contract_object
        .clone()
        .or_else(|| config.defaults.contract_object.clone());
    let raw_vector_columns = if table.vector_columns.is_empty() {
        &config.defaults.vector_columns
    } else {
        &table.vector_columns
    };
    let parsed_vector_columns: Vec<VectorSpec> = match raw_vector_columns
        .iter()
        .map(|s| VectorSpec::parse(s))
        .collect::<Result<Vec<_>>>()
    {
        Ok(v) => v,
        Err(err) => {
            let left_uri = if is_right_only(table) {
                String::new()
            } else {
                join_root_and_path(left_root, left_rel)
            };
            let right_uri = join_root_and_path(right_root, right_rel);
            return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
        }
    };

    if is_right_only(table) {
        let left_uri = String::new();
        let right_uri = join_root_and_path(right_root, right_rel);
        if is_missing_local_table(&right_uri) {
            return missing_table_outcome(
                table_name,
                left_uri,
                right_uri,
                SuiteTableStatus::MissingRight,
                "suite.missing_right",
                "right",
                table.allow_missing,
            );
        }
        let right_src: Box<dyn LakeSource> = match open_source(&right_uri).await {
            Ok(src) => src,
            Err(err) => {
                return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
            }
        };
        let Some(contract_ref) = &table.contract else {
            return error_table_outcome(
                table_name,
                left_uri,
                right_uri,
                "right-only table requires `contract`".to_owned(),
                None,
            );
        };
        let resolved_contract = resolve_contract_path(&opts.config_path, contract_ref);
        let check_opts = CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: Some(resolved_contract),
            contract_object,
            baseline: None,
            save_profile: None,
            budget: Arc::clone(budget),
            vector_columns: parsed_vector_columns,
        };
        return match check(right_src.as_ref(), &check_opts).await {
            Ok(rep) => {
                let outcome = rep.outcome;
                let status = match outcome {
                    ExitOutcome::Clean => SuiteTableStatus::Clean,
                    ExitOutcome::Finding => SuiteTableStatus::Finding,
                    ExitOutcome::Error => SuiteTableStatus::Error,
                };
                let mut suite_findings = Vec::new();
                extend_tagged_findings(&mut suite_findings, &table_name, &right_uri, &rep.findings);
                SingleTableOutcome {
                    report: SuiteTableReport {
                        name: table_name,
                        left_uri,
                        right_uri,
                        status,
                        outcome,
                        added: 0,
                        removed: 0,
                        modified: 0,
                        within_tolerance_rows: 0,
                        pruned_files: 0,
                        pruned_row_groups: 0,
                        contract_passed: Some(outcome == ExitOutcome::Clean),
                        top_changed_columns: Vec::new(),
                        error: None,
                        diff_report: None,
                        check_report: Some(Box::new(rep)),
                        dirty_keys_path: None,
                        dirty_key_count: None,
                    },
                    findings: suite_findings,
                }
            }
            Err(err) => error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None),
        };
    }

    let left_uri = join_root_and_path(left_root, left_rel);
    let right_uri = join_root_and_path(right_root, right_rel);
    let left_missing = is_missing_local_table(&left_uri);
    let right_missing = is_missing_local_table(&right_uri);

    if left_missing {
        if !right_missing
            && table.allow_missing
            && let Some(contract_ref) = &table.contract
        {
            let right_src: Box<dyn LakeSource> = match open_source(&right_uri).await {
                Ok(src) => src,
                Err(err) => {
                    return error_table_outcome(
                        table_name,
                        left_uri,
                        right_uri,
                        err.to_string(),
                        None,
                    );
                }
            };
            let resolved_contract = resolve_contract_path(&opts.config_path, contract_ref);
            let check_opts = CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(resolved_contract),
                contract_object,
                baseline: None,
                save_profile: None,
                budget: Arc::clone(budget),
                vector_columns: parsed_vector_columns,
            };
            return match check(right_src.as_ref(), &check_opts).await {
                Ok(rep) => {
                    let outcome = rep.outcome;
                    let passed = outcome == ExitOutcome::Clean;
                    let status = match outcome {
                        ExitOutcome::Clean => SuiteTableStatus::MissingLeft,
                        ExitOutcome::Finding => SuiteTableStatus::Finding,
                        ExitOutcome::Error => SuiteTableStatus::Error,
                    };
                    let mut suite_findings = Vec::new();
                    extend_tagged_findings(
                        &mut suite_findings,
                        &table_name,
                        &right_uri,
                        &rep.findings,
                    );
                    SingleTableOutcome {
                        report: SuiteTableReport {
                            name: table_name,
                            left_uri,
                            right_uri,
                            status,
                            outcome,
                            added: 0,
                            removed: 0,
                            modified: 0,
                            within_tolerance_rows: 0,
                            pruned_files: 0,
                            pruned_row_groups: 0,
                            contract_passed: Some(passed),
                            top_changed_columns: Vec::new(),
                            error: None,
                            diff_report: None,
                            check_report: Some(Box::new(rep)),
                            dirty_keys_path: None,
                            dirty_key_count: None,
                        },
                        findings: suite_findings,
                    }
                }
                Err(err) => {
                    error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None)
                }
            };
        }
        return missing_table_outcome(
            table_name,
            left_uri,
            right_uri,
            SuiteTableStatus::MissingLeft,
            "suite.missing_left",
            "left",
            table.allow_missing,
        );
    }

    if right_missing {
        return missing_table_outcome(
            table_name,
            left_uri,
            right_uri,
            SuiteTableStatus::MissingRight,
            "suite.missing_right",
            "right",
            table.allow_missing,
        );
    }

    let (left_res, right_res) = tokio::join!(open_source(&left_uri), open_source(&right_uri));
    let left_src: Box<dyn LakeSource> = match left_res {
        Ok(src) => src,
        Err(err) => {
            return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
        }
    };
    let right_src: Box<dyn LakeSource> = match right_res {
        Ok(src) => src,
        Err(err) => {
            return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
        }
    };

    let schema_mode = table
        .schema_mode
        .or(config.defaults.schema_mode)
        .unwrap_or(SchemaMode::Evolve);
    let on_dup = table
        .on_dup
        .or(config.defaults.on_dup)
        .unwrap_or(OnDupPolicy::Error);
    let strict = opts.strict_override || config.defaults.strict.unwrap_or(false);
    let float_abs_tol = table.float_tol.or(config.defaults.float_tol);
    let float_rel_tol = table.rel_tol.or(config.defaults.rel_tol);
    let max_diff = match table
        .max_diff
        .as_deref()
        .or(config.defaults.max_diff.as_deref())
        .map(MaxDiffThreshold::parse)
        .transpose()
    {
        Ok(parsed) => parsed,
        Err(err) => {
            return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
        }
    };
    let sample_limit = table.sample.or(config.defaults.sample).unwrap_or(20);
    let attribution_samples = table
        .attribution_samples
        .or(config.defaults.attribution_samples)
        .unwrap_or(4096);
    let select_columns = if table.select.is_empty() {
        config.defaults.select.clone()
    } else {
        table.select.clone()
    };
    let expect = table
        .expect
        .clone()
        .or_else(|| config.defaults.expect.clone());
    let shapley = table.shapley.or(config.defaults.shapley).unwrap_or(false);
    let keyless = table.keyless.or(config.defaults.keyless).unwrap_or(false);
    let min_cosine = table.min_cosine.or(config.defaults.min_cosine);
    let norm_tol = table.norm_tol.or(config.defaults.norm_tol);

    let mut suite_findings = Vec::new();
    let mut added = 0u64;
    let mut removed = 0u64;
    let mut modified = 0u64;
    let mut within_tolerance_rows = 0u64;
    let mut pruned_files = 0usize;
    let mut pruned_row_groups = 0usize;
    let mut top_changed_columns = Vec::new();
    let mut diff_report: Option<Box<DiffReport>> = None;

    let diff_outcome = if table.meta_only {
        let meta_opts = MetaDiffOptions {
            schema_mode,
            ignore_columns: table.ignore_columns.clone(),
            select_columns: select_columns.clone(),
            renames: table.rename.clone(),
            coerce_naive_utc: false,
        };
        match meta_diff(left_src.as_ref(), right_src.as_ref(), &meta_opts).await {
            Ok(meta_rep) => {
                let strict_schema_error = strict && meta_rep.schema_diff.has_lossy_or_tz_warnings();
                let outcome = if strict_schema_error {
                    ExitOutcome::Error
                } else {
                    meta_rep.outcome
                };
                extend_tagged_findings(
                    &mut suite_findings,
                    &table_name,
                    &right_uri,
                    &meta_rep.findings,
                );
                outcome
            }
            Err(err) => {
                return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
            }
        }
    } else {
        let mut diff_opts = DiffOptions::with_budget(Arc::clone(budget));
        diff_opts.key_columns = table.key.clone();
        diff_opts.schema_mode = schema_mode;
        diff_opts.ignore_columns = table.ignore_columns.clone();
        diff_opts.select_columns = select_columns;
        diff_opts.renames = table.rename.clone();
        diff_opts.strict = strict;
        diff_opts.max_diff = max_diff;
        diff_opts.expect = expect;
        diff_opts.shapley = shapley;
        diff_opts.float_abs_tol = float_abs_tol;
        diff_opts.float_rel_tol = float_rel_tol;
        diff_opts.write_diff = opts
            .write_diff_dir
            .as_ref()
            .map(|dir| dir.join(format!("{}.parquet", sanitize_table_filename(&table_name))));
        diff_opts.on_dup = on_dup;
        diff_opts.sample_limit = sample_limit;
        diff_opts.attribution_samples = attribution_samples;
        diff_opts.keyless = keyless;
        diff_opts.vector_columns = parsed_vector_columns.clone();
        diff_opts.min_cosine = min_cosine;
        diff_opts.norm_tol = norm_tol;

        match tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &diff_opts).await {
            Ok(rep) => {
                added = rep.added;
                removed = rep.removed;
                modified = rep.modified;
                within_tolerance_rows = rep.within_tolerance_rows;
                pruned_files = rep.pruned_files;
                pruned_row_groups = rep.pruned_row_groups;
                top_changed_columns = compute_top_changed_columns(&rep.column_attribution);
                let outcome = rep.outcome;
                extend_tagged_findings(&mut suite_findings, &table_name, &right_uri, &rep.findings);
                diff_report = Some(Box::new(rep));
                outcome
            }
            Err(err) => {
                return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
            }
        }
    };

    let mut contract_passed: Option<bool> = None;
    let mut check_report: Option<Box<CheckReport>> = None;
    let mut table_outcome = diff_outcome;

    if let Some(contract_ref) = &table.contract {
        let resolved_contract = resolve_contract_path(&opts.config_path, contract_ref);
        let (loaded_contract, _) =
            match Contract::from_file_with_object(&resolved_contract, contract_object.as_deref()) {
                Ok(parsed) => parsed,
                Err(err) => {
                    return error_table_outcome(
                        table_name,
                        left_uri,
                        right_uri,
                        err.to_string(),
                        diff_report,
                    );
                }
            };
        let needs_full_baseline =
            loaded_contract.needs_full_baseline() || !parsed_vector_columns.is_empty();
        let needs_row_count_baseline = loaded_contract.table.max_row_count_drop_pct.is_some();

        let baseline = if needs_full_baseline {
            Some(BaselineInput::Source(left_src))
        } else if needs_row_count_baseline {
            let left_rows = match diff_report.as_ref() {
                Some(d) => d.left_rows,
                None => match left_src.snapshot_meta().await {
                    Ok(meta) => meta.total_rows,
                    Err(err) => {
                        return error_table_outcome(
                            table_name,
                            left_uri,
                            right_uri,
                            err.to_string(),
                            diff_report,
                        );
                    }
                },
            };
            drop(left_src);
            Some(BaselineInput::RowCount {
                row_count: left_rows,
                uri: left_uri.clone(),
            })
        } else {
            drop(left_src);
            None
        };

        let check_opts = CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: Some(resolved_contract),
            contract_object,
            baseline,
            save_profile: None,
            budget: Arc::clone(budget),
            vector_columns: parsed_vector_columns,
        };
        match check(right_src.as_ref(), &check_opts).await {
            Ok(rep) => {
                let passed = rep.outcome == ExitOutcome::Clean;
                contract_passed = Some(passed);
                table_outcome = table_outcome.max(rep.outcome);
                extend_tagged_findings(&mut suite_findings, &table_name, &right_uri, &rep.findings);
                check_report = Some(Box::new(rep));
            }
            Err(err) => {
                let msg = err.to_string();
                suite_findings.push(Finding {
                    rule_id: "suite.table_error".to_owned(),
                    severity: Severity::Error,
                    column: None,
                    message: format!("[{table_name}] {msg}"),
                    location: Some(right_uri.clone()),
                });
                return SingleTableOutcome {
                    report: SuiteTableReport {
                        name: table_name,
                        left_uri,
                        right_uri,
                        status: SuiteTableStatus::Error,
                        outcome: ExitOutcome::Error,
                        added,
                        removed,
                        modified,
                        within_tolerance_rows,
                        pruned_files,
                        pruned_row_groups,
                        contract_passed: Some(false),
                        top_changed_columns,
                        error: Some(msg),
                        diff_report,
                        check_report: None,
                        dirty_keys_path: None,
                        dirty_key_count: None,
                    },
                    findings: suite_findings,
                };
            }
        }
    }

    let status = match table_outcome {
        ExitOutcome::Clean => SuiteTableStatus::Clean,
        ExitOutcome::Finding => SuiteTableStatus::Finding,
        ExitOutcome::Error => SuiteTableStatus::Error,
    };

    SingleTableOutcome {
        report: SuiteTableReport {
            name: table_name,
            left_uri,
            right_uri,
            status,
            outcome: table_outcome,
            added,
            removed,
            modified,
            within_tolerance_rows,
            pruned_files,
            pruned_row_groups,
            contract_passed,
            top_changed_columns,
            error: None,
            diff_report,
            check_report,
            dirty_keys_path: None,
            dirty_key_count: None,
        },
        findings: suite_findings,
    }
}

fn missing_table_outcome(
    table_name: String,
    left_uri: String,
    right_uri: String,
    status: SuiteTableStatus,
    rule_id: &str,
    side: &str,
    allow_missing: bool,
) -> SingleTableOutcome {
    let missing_uri = if status == SuiteTableStatus::MissingLeft {
        &left_uri
    } else {
        &right_uri
    };
    let (outcome, findings) = if allow_missing {
        (ExitOutcome::Clean, Vec::new())
    } else {
        (
            ExitOutcome::Finding,
            vec![Finding {
                rule_id: rule_id.to_owned(),
                severity: Severity::Error,
                column: None,
                message: format!("[{table_name}] {side} table is missing at `{missing_uri}`"),
                location: Some(missing_uri.clone()),
            }],
        )
    };

    SingleTableOutcome {
        report: SuiteTableReport {
            name: table_name,
            left_uri,
            right_uri,
            status,
            outcome,
            added: 0,
            removed: 0,
            modified: 0,
            within_tolerance_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 0,
            contract_passed: None,
            top_changed_columns: Vec::new(),
            error: None,
            diff_report: None,
            check_report: None,
            dirty_keys_path: None,
            dirty_key_count: None,
        },
        findings,
    }
}

fn error_table_outcome(
    table_name: String,
    left_uri: String,
    right_uri: String,
    error: String,
    diff_report: Option<Box<DiffReport>>,
) -> SingleTableOutcome {
    let finding = Finding {
        rule_id: "suite.table_error".to_owned(),
        severity: Severity::Error,
        column: None,
        message: format!("[{table_name}] {error}"),
        location: Some(right_uri.clone()),
    };
    SingleTableOutcome {
        report: SuiteTableReport {
            name: table_name,
            left_uri,
            right_uri,
            status: SuiteTableStatus::Error,
            outcome: ExitOutcome::Error,
            added: 0,
            removed: 0,
            modified: 0,
            within_tolerance_rows: 0,
            pruned_files: 0,
            pruned_row_groups: 0,
            contract_passed: None,
            top_changed_columns: Vec::new(),
            error: Some(error),
            diff_report,
            check_report: None,
            dirty_keys_path: None,
            dirty_key_count: None,
        },
        findings: vec![finding],
    }
}

fn extend_tagged_findings(
    out: &mut Vec<Finding>,
    table_name: &str,
    default_location: &str,
    src: &[Finding],
) {
    for finding in src {
        out.push(Finding {
            rule_id: finding.rule_id.clone(),
            severity: finding.severity,
            column: finding.column.clone(),
            message: format!("[{table_name}] {}", finding.message),
            location: finding
                .location
                .clone()
                .or_else(|| Some(default_location.to_owned())),
        });
    }
}

fn is_right_only(table: &SuiteTableConfig) -> bool {
    table.path.trim().is_empty()
        && table.left_path.is_none()
        && table
            .right_path
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
}

fn resolve_table_name(table: &SuiteTableConfig) -> String {
    table
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let p = table.path.trim();
            if !p.is_empty() {
                Some(p)
            } else {
                table
                    .left_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        table
                            .right_path
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    })
            }
        })
        .unwrap_or("")
        .to_owned()
}

fn resolve_contract_path(config_path: &Path, contract: &Path) -> PathBuf {
    if contract.is_absolute() {
        contract.to_path_buf()
    } else {
        match config_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(contract),
            _ => contract.to_path_buf(),
        }
    }
}

fn sanitize_table_filename(name: &str) -> String {
    let raw: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = raw.trim_matches('_');
    if trimmed.is_empty() {
        "table".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn compute_top_changed_columns(column_attribution: &BTreeMap<String, u64>) -> Vec<String> {
    let mut entries: Vec<(&str, u64)> = column_attribution
        .iter()
        .filter(|(_, count)| **count > 0)
        .map(|(col, count)| (col.as_str(), *count))
        .collect();
    entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    entries
        .into_iter()
        .take(5)
        .map(|(col, _)| col.to_owned())
        .collect()
}

fn is_missing_local_table(uri: &str) -> bool {
    matches!(SourceUri::parse(uri), Ok(SourceUri::LocalPath(path)) if !path.exists())
}

fn join_root_and_path(root: &str, table_path: &str) -> String {
    let root_trimmed = root.trim();
    let mut sub = table_path.trim().trim_start_matches(['/', '\\']);
    while let Some(rest) = sub.strip_prefix("./") {
        sub = rest.trim_start_matches(['/', '\\']);
    }
    let sub = sub.trim_end_matches(['/', '\\']);

    let lower = root_trimmed.to_ascii_lowercase();
    if REMOTE_PREFIXES.iter().any(|p| lower.starts_with(p)) {
        if lower.starts_with("file:///") && root_trimmed.len() == "file:///".len() {
            return if sub.is_empty() {
                root_trimmed.to_owned()
            } else {
                format!("{root_trimmed}{sub}")
            };
        }
        let base = root_trimmed.trim_end_matches('/');
        if sub.is_empty() {
            base.to_owned()
        } else {
            format!("{base}/{sub}")
        }
    } else if sub.is_empty() {
        root_trimmed.to_string()
    } else if !root_trimmed.contains('\\') && !sub.contains('\\') {
        format!(
            "{}/{}",
            root_trimmed.trim_end_matches('/'),
            sub.trim_start_matches('/')
        )
    } else {
        Path::new(root_trimmed)
            .join(sub)
            .to_string_lossy()
            .into_owned()
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::fs::File;

    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;

    use super::*;

    fn write_parquet_table(dir: &Path, file_name: &str, ids: &[i64], names: &[&str]) {
        std::fs::create_dir_all(dir).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(StringArray::from(names.to_vec())),
            ],
        )
        .unwrap();
        let path = dir.join(file_name);
        let file = File::create(&path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    #[test]
    fn toml_parsing_and_deny_unknown_fields() {
        let valid = r#"
[defaults]
memory_limit = "64MiB"
schema_mode = "strict"
on_dup = "warn"
strict = true
float_tol = 0.001
rel_tol = 0.01
max_diff = "5%"
sample = 10
attribution_samples = 512

[[tables]]
name = "users"
path = "core/users"
key = ["id"]
ignore_columns = ["updated_at"]
schema_mode = "evolve"
on_dup = "error"
max_diff = "0"
float_tol = 0.0
rel_tol = 0.0
contract = "contracts/users.toml"
meta_only = false
allow_missing = false
sample = 5
attribution_samples = 128

[tables.rename]
email_v2 = "email"
"#;

        let cfg = SuiteConfig::from_toml_str(valid).unwrap();
        assert_eq!(cfg.defaults.schema_mode, Some(SchemaMode::Strict));
        assert_eq!(cfg.defaults.on_dup, Some(OnDupPolicy::Warn));
        assert_eq!(cfg.defaults.strict, Some(true));
        assert_eq!(cfg.tables.len(), 1);
        assert_eq!(cfg.tables[0].name.as_deref(), Some("users"));
        assert_eq!(cfg.tables[0].schema_mode, Some(SchemaMode::Evolve));
        assert_eq!(
            cfg.tables[0].rename.get("email_v2").map(String::as_str),
            Some("email")
        );

        let unknown_top = r#"
extra = true
[[tables]]
path = "users"
"#;
        assert!(matches!(
            SuiteConfig::from_toml_str(unknown_top),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let unknown_defaults = r#"
[defaults]
bogus = 42
[[tables]]
path = "users"
"#;
        assert!(matches!(
            SuiteConfig::from_toml_str(unknown_defaults),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let unknown_table = r#"
[[tables]]
path = "users"
unknown_field = "nope"
"#;
        assert!(matches!(
            SuiteConfig::from_toml_str(unknown_table),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn meta_only_rejects_table_or_default_expect() {
        let with_table_expect = r#"
[[tables]]
path = "users"
meta_only = true
[tables.expect]
max_added = 0
"#;
        assert!(matches!(
            SuiteConfig::from_toml_str(with_table_expect),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let with_default_expect = r#"
[defaults.expect]
max_added = 0
[[tables]]
path = "users"
meta_only = true
"#;
        assert!(matches!(
            SuiteConfig::from_toml_str(with_default_expect),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn join_root_and_path_local_and_remote() {
        assert_eq!(
            join_root_and_path("/warehouse/left", "orders"),
            "/warehouse/left/orders"
        );
        assert_eq!(
            join_root_and_path("/warehouse/left/", "/sales/orders/"),
            "/warehouse/left/sales/orders"
        );
        assert_eq!(
            join_root_and_path("/warehouse/left", "./orders.parquet"),
            "/warehouse/left/orders.parquet"
        );

        for prefix in [
            "s3://bucket/base",
            "r2://bucket/base/",
            "gs://bucket/base",
            "az://container/base/",
            "http://localhost:9000/base",
            "https://storage.example.com/base/",
        ] {
            let trimmed = prefix.trim_end_matches('/');
            assert_eq!(
                join_root_and_path(prefix, "events"),
                format!("{trimmed}/events")
            );
            assert_eq!(
                join_root_and_path(prefix, "/sales/events/"),
                format!("{trimmed}/sales/events")
            );
        }

        assert_eq!(
            join_root_and_path("file:///tmp/lake/", "users"),
            "file:///tmp/lake/users"
        );
        assert_eq!(join_root_and_path("file:///", "users"), "file:///users");
    }

    #[tokio::test]
    async fn run_suite_clean_modified_missing_and_contract_failure() {
        let tmp = tempfile::tempdir().unwrap();
        let left_root = tmp.path().join("left");
        let right_root = tmp.path().join("right");
        let diff_dir = tmp.path().join("diffs");
        let contracts_dir = tmp.path().join("contracts");
        std::fs::create_dir_all(&contracts_dir).unwrap();

        // 1. Clean table
        write_parquet_table(
            &left_root.join("clean_tbl"),
            "part-0.parquet",
            &[1, 2],
            &["a", "b"],
        );
        write_parquet_table(
            &right_root.join("clean_tbl"),
            "part-0.parquet",
            &[1, 2],
            &["a", "b"],
        );

        // 2. Modified table
        write_parquet_table(
            &left_root.join("mod_tbl"),
            "part-0.parquet",
            &[1, 2],
            &["alice", "bob"],
        );
        write_parquet_table(
            &right_root.join("mod_tbl"),
            "part-0.parquet",
            &[1, 2, 3],
            &["alice", "bobby", "charlie"],
        );

        // 3. Missing right table with allow_missing = false
        write_parquet_table(
            &left_root.join("missing_tbl"),
            "part-0.parquet",
            &[1],
            &["only_left"],
        );

        // 4. Missing left table with allow_missing = true
        write_parquet_table(
            &right_root.join("optional_tbl"),
            "part-0.parquet",
            &[1],
            &["only_right"],
        );

        // 5. Contract failure on right (identical data, but contract requires >= 10 rows)
        write_parquet_table(
            &left_root.join("contract_tbl"),
            "part-0.parquet",
            &[1, 2],
            &["x", "y"],
        );
        write_parquet_table(
            &right_root.join("contract_tbl"),
            "part-0.parquet",
            &[1, 2],
            &["x", "y"],
        );
        let contract_path = contracts_dir.join("min_rows.toml");
        std::fs::write(&contract_path, "[table]\nrow_count_min = 10\n").unwrap();

        let config_path = tmp.path().join("lakediff-suite.toml");
        let toml_cfg = r#"
[defaults]
schema_mode = "evolve"

[[tables]]
name = "clean"
path = "clean_tbl"
key = ["id"]

[[tables]]
name = "modified"
path = "mod_tbl"
key = ["id"]

[[tables]]
name = "missing_disallowed"
path = "missing_tbl"
key = ["id"]
allow_missing = false

[[tables]]
name = "missing_allowed"
path = "optional_tbl"
key = ["id"]
allow_missing = true

[[tables]]
name = "contract_fail"
path = "contract_tbl"
key = ["id"]
contract = "contracts/min_rows.toml"
"#;
        std::fs::write(&config_path, toml_cfg).unwrap();
        let config = SuiteConfig::from_file(&config_path).unwrap();

        let budget = Arc::new(MemoryBudget::default());
        let opts = SuiteRunOptions {
            config_path: config_path.clone(),
            memory_limit_override: None,
            strict_override: false,
            fail_fast: false,
            write_diff_dir: Some(diff_dir.clone()),
            resolved_limit_bytes: budget.total_bytes(),
            resolved_limit_source: "fallback_default".to_owned(),
            budget,
        };

        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &config,
            &opts,
        )
        .await
        .unwrap();

        assert_eq!(report.tables_total, 5);
        assert_eq!(report.tables_clean, 2);
        assert_eq!(report.tables_with_findings, 3);
        assert_eq!(report.tables_errored, 0);
        assert_eq!(report.total_added, 1);
        assert_eq!(report.total_removed, 0);
        assert_eq!(report.total_modified, 1);
        assert_eq!(report.outcome, ExitOutcome::Finding);

        assert_eq!(report.tables[0].status, SuiteTableStatus::Clean);
        assert_eq!(report.tables[1].status, SuiteTableStatus::Finding);
        assert_eq!(report.tables[1].added, 1);
        assert_eq!(report.tables[1].modified, 1);
        assert_eq!(
            report.tables[1].top_changed_columns,
            vec!["name".to_owned()]
        );

        assert_eq!(report.tables[2].status, SuiteTableStatus::MissingRight);
        assert_eq!(report.tables[2].outcome, ExitOutcome::Finding);

        assert_eq!(report.tables[3].status, SuiteTableStatus::MissingLeft);
        assert_eq!(report.tables[3].outcome, ExitOutcome::Clean);

        assert_eq!(report.tables[4].status, SuiteTableStatus::Finding);
        assert_eq!(report.tables[4].contract_passed, Some(false));
        assert!(report.tables[4].check_report.is_some());

        // Verify fail_fast stops on the first non-clean table ("modified").
        let mut ff_opts = opts;
        ff_opts.fail_fast = true;
        let ff_report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &config,
            &ff_opts,
        )
        .await
        .unwrap();
        assert_eq!(ff_report.tables_total, 2);
        assert_eq!(ff_report.tables.len(), 2);
        assert_eq!(ff_report.outcome, ExitOutcome::Finding);
    }

    #[test]
    fn top_changed_columns_caps_at_five_and_sorts_deterministically() {
        let mut attr = BTreeMap::new();
        attr.insert("z_col".to_owned(), 10);
        attr.insert("a_col".to_owned(), 10);
        attr.insert("c1".to_owned(), 50);
        attr.insert("c2".to_owned(), 40);
        attr.insert("c3".to_owned(), 30);
        attr.insert("c4".to_owned(), 20);
        attr.insert("zero_col".to_owned(), 0);

        let top = compute_top_changed_columns(&attr);
        assert_eq!(top, vec!["c1", "c2", "c3", "c4", "a_col"]);
    }

    #[tokio::test]
    async fn run_suite_meta_only_and_table_error_outcome() {
        let tmp = tempfile::tempdir().unwrap();
        let left_root = tmp.path().join("left");
        let right_root = tmp.path().join("right");

        write_parquet_table(
            &left_root.join("m_tbl"),
            "part-0.parquet",
            &[1, 2],
            &["a", "b"],
        );
        write_parquet_table(
            &right_root.join("m_tbl"),
            "part-0.parquet",
            &[1, 2, 3],
            &["a", "b", "c"],
        );

        write_parquet_table(&left_root.join("err_tbl"), "part-0.parquet", &[1], &["a"]);
        write_parquet_table(&right_root.join("err_tbl"), "part-0.parquet", &[1], &["a"]);

        let config_path = tmp.path().join("suite.toml");
        let toml_cfg = r#"
[[tables]]
name = "meta_mismatch"
path = "m_tbl"
meta_only = true

[[tables]]
name = "bad_key"
path = "err_tbl"
key = ["nonexistent_col"]
"#;
        let config = SuiteConfig::from_toml_str(toml_cfg).unwrap();
        let budget = Arc::new(MemoryBudget::default());
        let opts = SuiteRunOptions {
            config_path,
            memory_limit_override: None,
            strict_override: false,
            fail_fast: false,
            write_diff_dir: None,
            resolved_limit_bytes: budget.total_bytes(),
            resolved_limit_source: "fallback_default".to_owned(),
            budget,
        };

        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &config,
            &opts,
        )
        .await
        .unwrap();

        assert_eq!(report.tables_total, 2);
        assert_eq!(report.tables_with_findings, 1);
        assert_eq!(report.tables_errored, 1);
        assert_eq!(report.outcome, ExitOutcome::Error);
        assert_eq!(report.tables[0].status, SuiteTableStatus::Finding);
        assert_eq!(report.tables[1].status, SuiteTableStatus::Error);
        assert!(report.tables[1].error.is_some());
    }

    #[test]
    fn v04_fields_parsing_and_expect_validation() {
        let valid = r#"
[defaults]
select = ["id", "name"]
shapley = false
contract_object = "default_obj"

[defaults.expect]
min_row_count_ratio = 0.8
max_row_count_ratio = 1.2
max_removed_pct = 1.0

[[tables]]
name = "orders"
path = "sales/orders"
key = ["id"]
select = ["id", "amount"]
shapley = true
contract = "contracts/suite.toml"
contract_object = "orders_obj"

[tables.expect]
max_added_pct = 5.0
forbid_changes_on = ["id"]
"#;

        let cfg = SuiteConfig::from_toml_str(valid).unwrap();
        assert_eq!(cfg.defaults.select, vec!["id", "name"]);
        assert_eq!(cfg.defaults.shapley, Some(false));
        assert_eq!(cfg.defaults.contract_object.as_deref(), Some("default_obj"));
        let def_exp = cfg.defaults.expect.as_ref().unwrap();
        assert_eq!(def_exp.min_row_count_ratio, Some(0.8));
        assert_eq!(def_exp.max_row_count_ratio, Some(1.2));
        assert_eq!(def_exp.max_removed_pct, Some(1.0));

        assert_eq!(cfg.tables[0].select, vec!["id", "amount"]);
        assert_eq!(cfg.tables[0].shapley, Some(true));
        assert_eq!(cfg.tables[0].contract_object.as_deref(), Some("orders_obj"));
        let tbl_exp = cfg.tables[0].expect.as_ref().unwrap();
        assert_eq!(tbl_exp.max_added_pct, Some(5.0));
        assert_eq!(tbl_exp.forbid_changes_on, vec!["id"]);

        let invalid_defaults_expect = r#"
[defaults.expect]
min_row_count_ratio = 2.0
max_row_count_ratio = 1.0

[[tables]]
path = "orders"
"#;
        assert!(matches!(
            SuiteConfig::from_toml_str(invalid_defaults_expect),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let invalid_table_expect = r#"
[[tables]]
path = "orders"

[tables.expect]
forbid_changes_on = ["  "]
"#;
        assert!(matches!(
            SuiteConfig::from_toml_str(invalid_table_expect),
            Err(LakeDiffError::InvalidContract(_))
        ));

        let negative_pct_expect = r#"
[[tables]]
path = "orders"

[tables.expect]
max_modified_pct = -0.1
"#;
        assert!(matches!(
            SuiteConfig::from_toml_str(negative_pct_expect),
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[tokio::test]
    async fn run_suite_v04_select_expect_shapley_and_contract_object() {
        let tmp = tempfile::tempdir().unwrap();
        let left_root = tmp.path().join("left");
        let right_root = tmp.path().join("right");
        let contracts_dir = tmp.path().join("contracts");
        std::fs::create_dir_all(&contracts_dir).unwrap();

        write_parquet_table(
            &left_root.join("users"),
            "part-0.parquet",
            &[1, 2],
            &["alice", "bob"],
        );
        write_parquet_table(
            &right_root.join("users"),
            "part-0.parquet",
            &[1, 2],
            &["ALICE", "BOB"],
        );

        write_parquet_table(
            &left_root.join("events"),
            "part-0.parquet",
            &[1, 2],
            &["e1", "e2"],
        );
        write_parquet_table(
            &right_root.join("events"),
            "part-0.parquet",
            &[1, 2, 3],
            &["e1", "e2", "e3"],
        );

        std::fs::write(
            contracts_dir.join("multi.yaml"),
            r#"
apiVersion: v3.2.0
kind: DataContract
schema:
  - name: users_obj
    properties:
      - name: id
        required: true
  - name: strict_obj
    properties:
      - name: missing_required_col
        required: true
"#,
        )
        .unwrap();

        let config_path = tmp.path().join("suite.toml");
        let toml_cfg = r#"
[defaults]
shapley = false
contract_object = "strict_obj"

[[tables]]
name = "users_selected"
path = "users"
key = ["id"]
select = ["id"]
contract = "contracts/multi.yaml"
contract_object = "users_obj"

[[tables]]
name = "events_expect"
path = "events"
key = ["id"]

[tables.expect]
max_added_pct = 0.0
"#;
        std::fs::write(&config_path, toml_cfg).unwrap();
        let config = SuiteConfig::from_file(&config_path).unwrap();
        let budget = Arc::new(MemoryBudget::default());
        let opts = SuiteRunOptions {
            config_path,
            memory_limit_override: None,
            strict_override: false,
            fail_fast: false,
            write_diff_dir: None,
            resolved_limit_bytes: budget.total_bytes(),
            resolved_limit_source: "fallback_default".to_owned(),
            budget,
        };

        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &config,
            &opts,
        )
        .await
        .unwrap();

        assert_eq!(report.tables_total, 2);
        assert_eq!(report.tables[0].status, SuiteTableStatus::Clean);
        assert_eq!(report.tables[0].contract_passed, Some(true));
        assert_eq!(report.tables[1].status, SuiteTableStatus::Finding);
        assert!(
            report
                .findings
                .iter()
                .any(|f| f.rule_id.starts_with("expect."))
        );
    }

    #[tokio::test]
    async fn run_suite_defaults_shapley_false_and_preserves_gate2_pruning() {
        let tmp = tempfile::tempdir().unwrap();
        let left_root = tmp.path().join("left");
        let right_root = tmp.path().join("right");

        write_parquet_table(
            &left_root.join("users"),
            "part-0.parquet",
            &[1, 2],
            &["alice", "bob"],
        );
        write_parquet_table(
            &right_root.join("users"),
            "part-0.parquet",
            &[1, 2],
            &["alice", "bob"],
        );

        let config_path = tmp.path().join("suite.toml");
        let toml_cfg = r#"
[[tables]]
name = "users_default"
path = "users"
key = ["id"]
"#;
        std::fs::write(&config_path, toml_cfg).unwrap();
        let config = SuiteConfig::from_file(&config_path).unwrap();
        let budget = Arc::new(MemoryBudget::default());
        let opts = SuiteRunOptions {
            config_path: config_path.clone(),
            memory_limit_override: None,
            strict_override: false,
            fail_fast: false,
            write_diff_dir: None,
            resolved_limit_bytes: budget.total_bytes(),
            resolved_limit_source: "fallback_default".to_owned(),
            budget: Arc::clone(&budget),
        };

        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &config,
            &opts,
        )
        .await
        .unwrap();

        assert_eq!(report.tables_total, 1);
        assert_eq!(report.tables[0].status, SuiteTableStatus::Clean);
        let diff_rep = report.tables[0].diff_report.as_ref().unwrap();
        assert_eq!(diff_rep.pruning_disabled_reason, None);
        assert!(diff_rep.pruned_row_groups > 0);
        assert!(diff_rep.shapley_attributions.is_empty());

        let explicit_cfg = SuiteConfig::from_toml_str(
            r#"
[[tables]]
name = "users_shapley"
path = "users"
key = ["id"]
shapley = true
"#,
        )
        .unwrap();
        let explicit_report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &explicit_cfg,
            &opts,
        )
        .await
        .unwrap();
        let explicit_diff = explicit_report.tables[0].diff_report.as_ref().unwrap();
        assert!(explicit_diff.pruning_disabled_reason.is_some());
        assert_eq!(explicit_diff.pruned_row_groups, 0);
        assert!(!explicit_diff.shapley_attributions.is_empty());
    }

    #[tokio::test]
    async fn asymmetric_left_and_right_path_validation_and_execution() {
        assert!(
            SuiteConfig::from_toml_str(
                r#"
[[tables]]
path = "a.parquet"
left_path = "a.parquet"
right_path = "b.parquet"
"#,
            )
            .is_err()
        );
        assert!(
            SuiteConfig::from_toml_str(
                r#"
[[tables]]
left_path = "a.parquet"
"#,
            )
            .is_err()
        );

        let dir = tempfile::tempdir().unwrap();
        let left_root = dir.path().join("left");
        let right_root = dir.path().join("right");
        std::fs::create_dir_all(&left_root).unwrap();
        std::fs::create_dir_all(&right_root).unwrap();

        write_parquet_table(&left_root, "users_v1.parquet", &[1, 2], &["a", "b"]);
        write_parquet_table(&right_root, "users_v2.parquet", &[1, 2], &["a", "b"]);

        let cfg = SuiteConfig::from_toml_str(
            r#"
[[tables]]
left_path = "users_v1.parquet"
right_path = "users_v2.parquet"
key = ["id"]
"#,
        )
        .unwrap();
        assert_eq!(resolve_table_name(&cfg.tables[0]), "users_v1.parquet");

        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &cfg,
            &SuiteRunOptions {
                config_path: dir.path().join("suite.toml"),
                memory_limit_override: None,
                strict_override: false,
                fail_fast: false,
                write_diff_dir: None,
                budget: Arc::new(MemoryBudget::default()),
                resolved_limit_bytes: 64 * 1024 * 1024,
                resolved_limit_source: "test".to_owned(),
            },
        )
        .await
        .unwrap();

        assert_eq!(report.tables_total, 1);
        assert_eq!(report.tables[0].name, "users_v1.parquet");
        assert_eq!(report.tables[0].status, SuiteTableStatus::Clean);
    }

    #[tokio::test]
    async fn run_suite_max_row_count_drop_pct_passes_and_fails() {
        let tmp = tempfile::tempdir().unwrap();
        let left_root = tmp.path().join("left");
        let right_root = tmp.path().join("right");
        let contracts_dir = tmp.path().join("contracts");
        std::fs::create_dir_all(&contracts_dir).unwrap();

        write_parquet_table(
            &left_root.join("orders_drop"),
            "part-0.parquet",
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            &["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
        );
        write_parquet_table(
            &right_root.join("orders_drop"),
            "part-0.parquet",
            &[1, 2, 3, 4, 5],
            &["a", "b", "c", "d", "e"],
        );

        write_parquet_table(
            &left_root.join("orders_ok"),
            "part-0.parquet",
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            &["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
        );
        write_parquet_table(
            &right_root.join("orders_ok"),
            "part-0.parquet",
            &[1, 2, 3, 4, 5, 6, 7, 8, 9],
            &["a", "b", "c", "d", "e", "f", "g", "h", "i"],
        );

        std::fs::write(
            contracts_dir.join("drop.toml"),
            "[table]\nmax_row_count_drop_pct = 20.0\n",
        )
        .unwrap();

        let config_path = tmp.path().join("suite.toml");
        let cfg = SuiteConfig::from_toml_str(
            r#"
[[tables]]
name = "drop_fail"
path = "orders_drop"
key = ["id"]
contract = "contracts/drop.toml"

[[tables]]
name = "drop_pass"
path = "orders_ok"
key = ["id"]
contract = "contracts/drop.toml"
"#,
        )
        .unwrap();
        let budget = Arc::new(MemoryBudget::default());
        let opts = SuiteRunOptions {
            config_path,
            memory_limit_override: None,
            strict_override: false,
            fail_fast: false,
            write_diff_dir: None,
            resolved_limit_bytes: budget.total_bytes(),
            resolved_limit_source: "test".to_owned(),
            budget,
        };

        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &cfg,
            &opts,
        )
        .await
        .unwrap();

        assert_eq!(report.tables_total, 2);
        assert_eq!(report.tables[0].status, SuiteTableStatus::Finding);
        assert_eq!(report.tables[0].contract_passed, Some(false));
        assert_eq!(report.tables[1].status, SuiteTableStatus::Finding);
        assert_eq!(report.tables[1].contract_passed, Some(true));
    }

    #[tokio::test]
    async fn run_suite_drift_rule_evaluates_against_left_source() {
        let tmp = tempfile::tempdir().unwrap();
        let left_root = tmp.path().join("left");
        let right_root = tmp.path().join("right");
        let contracts_dir = tmp.path().join("contracts");
        std::fs::create_dir_all(&contracts_dir).unwrap();

        write_parquet_table(
            &left_root.join("users"),
            "part-0.parquet",
            &[1, 2, 3, 4],
            &["a", "a", "a", "a"],
        );
        write_parquet_table(
            &right_root.join("users"),
            "part-0.parquet",
            &[1, 2, 3, 4],
            &["a", "b", "c", "d"],
        );

        std::fs::write(
            contracts_dir.join("drift.toml"),
            "[columns.name]\nmax_ndv_change_pct = 10.0\n",
        )
        .unwrap();

        let config_path = tmp.path().join("suite.toml");
        let cfg = SuiteConfig::from_toml_str(
            r#"
[[tables]]
name = "users_drift"
path = "users"
key = ["id"]
contract = "contracts/drift.toml"
"#,
        )
        .unwrap();
        let budget = Arc::new(MemoryBudget::default());
        let opts = SuiteRunOptions {
            config_path,
            memory_limit_override: None,
            strict_override: false,
            fail_fast: false,
            write_diff_dir: None,
            resolved_limit_bytes: budget.total_bytes(),
            resolved_limit_source: "test".to_owned(),
            budget,
        };

        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &cfg,
            &opts,
        )
        .await
        .unwrap();

        assert_eq!(report.tables_total, 1);
        assert_eq!(report.tables[0].status, SuiteTableStatus::Finding);
        assert_eq!(report.tables[0].contract_passed, Some(false));
        let check_rep = report.tables[0].check_report.as_ref().unwrap();
        assert!(check_rep.baseline_uri.is_some());
        assert!(!check_rep.drift.is_empty());
    }

    #[tokio::test]
    async fn run_suite_defaults_keyless_overridden_by_table_keyless_false() {
        let tmp = tempfile::tempdir().unwrap();
        let left_root = tmp.path().join("left");
        let right_root = tmp.path().join("right");

        write_parquet_table(
            &left_root.join("events"),
            "part-0.parquet",
            &[1, 2],
            &["a", "b"],
        );
        write_parquet_table(
            &right_root.join("events"),
            "part-0.parquet",
            &[1, 2],
            &["a", "b"],
        );
        write_parquet_table(
            &left_root.join("users"),
            "part-0.parquet",
            &[1, 2],
            &["a", "b"],
        );
        write_parquet_table(
            &right_root.join("users"),
            "part-0.parquet",
            &[1, 2],
            &["a", "c"],
        );

        let cfg = SuiteConfig::from_toml_str(
            r#"
[defaults]
keyless = true

[[tables]]
name = "events_keyless"
path = "events"

[[tables]]
name = "users_keyed"
path = "users"
keyless = false
key = ["id"]
"#,
        )
        .unwrap();

        let budget = Arc::new(MemoryBudget::default());
        let opts = SuiteRunOptions {
            config_path: tmp.path().join("suite.toml"),
            memory_limit_override: None,
            strict_override: false,
            fail_fast: false,
            write_diff_dir: None,
            resolved_limit_bytes: budget.total_bytes(),
            resolved_limit_source: "test".to_owned(),
            budget,
        };

        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &cfg,
            &opts,
        )
        .await
        .unwrap();

        assert_eq!(report.tables_total, 2);
        assert_eq!(report.tables[0].status, SuiteTableStatus::Clean);
        assert_eq!(report.tables[1].status, SuiteTableStatus::Finding);
        assert_eq!(report.tables[1].modified, 1);
    }

    #[tokio::test]
    async fn run_suite_right_only_table_passing_failing_and_resolved_paths() {
        assert!(
            SuiteConfig::from_toml_str(
                r#"
[[tables]]
right_path = "only_right.parquet"
"#,
            )
            .is_err()
        );

        let tmp = tempfile::tempdir().unwrap();
        let left_root = tmp.path().join("left");
        let right_root = tmp.path().join("right");
        let contracts_dir = tmp.path().join("contracts");
        std::fs::create_dir_all(&left_root).unwrap();
        std::fs::create_dir_all(&contracts_dir).unwrap();

        write_parquet_table(&right_root, "ro_pass.parquet", &[1, 2], &["a", "b"]);
        write_parquet_table(&right_root, "ro_fail.parquet", &[1], &["a"]);

        std::fs::write(
            contracts_dir.join("ro.toml"),
            "[table]\nrow_count_min = 2\n",
        )
        .unwrap();

        let config_path = tmp.path().join("suite.toml");
        let cfg = SuiteConfig::from_toml_str(
            r#"
[[tables]]
right_path = "ro_pass.parquet"
contract = "contracts/ro.toml"

[[tables]]
name = "ro_fail_named"
right_path = "ro_fail.parquet"
contract = "contracts/ro.toml"
"#,
        )
        .unwrap();

        let resolved = cfg.resolved_paths(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &config_path,
        );
        assert_eq!(resolved.len(), 4);
        assert!(
            resolved
                .iter()
                .all(|(p, _)| !p.starts_with(left_root.to_str().unwrap()))
        );

        let budget = Arc::new(MemoryBudget::default());
        let opts = SuiteRunOptions {
            config_path,
            memory_limit_override: None,
            strict_override: false,
            fail_fast: false,
            write_diff_dir: None,
            resolved_limit_bytes: budget.total_bytes(),
            resolved_limit_source: "test".to_owned(),
            budget,
        };

        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &cfg,
            &opts,
        )
        .await
        .unwrap();

        assert_eq!(report.tables_total, 2);
        assert_eq!(report.tables[0].name, "ro_pass.parquet");
        assert_eq!(report.tables[0].left_uri, "");
        assert_eq!(report.tables[0].status, SuiteTableStatus::Clean);
        assert_eq!(report.tables[0].contract_passed, Some(true));
        assert!(report.tables[0].diff_report.is_none());
        assert!(report.tables[0].check_report.is_some());

        assert_eq!(report.tables[1].name, "ro_fail_named");
        assert_eq!(report.tables[1].status, SuiteTableStatus::Finding);
        assert_eq!(report.tables[1].outcome, ExitOutcome::Finding);
        assert_eq!(report.tables[1].contract_passed, Some(false));
        assert!(report.tables[1].diff_report.is_none());
        assert!(report.tables[1].check_report.is_some());
    }

    #[tokio::test]
    async fn run_suite_allow_missing_left_runs_contract_check() {
        let tmp = tempfile::tempdir().unwrap();
        let left_root = tmp.path().join("left");
        let right_root = tmp.path().join("right");
        let contracts_dir = tmp.path().join("contracts");
        std::fs::create_dir_all(&left_root).unwrap();
        std::fs::create_dir_all(&contracts_dir).unwrap();

        write_parquet_table(&right_root, "new_ok.parquet", &[1, 2], &["a", "b"]);
        write_parquet_table(&right_root, "new_bad.parquet", &[1], &["a"]);

        std::fs::write(
            contracts_dir.join("new_tbl.toml"),
            "[table]\nrow_count_min = 2\nmax_row_count_drop_pct = 5.0\n",
        )
        .unwrap();

        let config_path = tmp.path().join("suite.toml");
        let cfg = SuiteConfig::from_toml_str(
            r#"
[[tables]]
name = "new_ok"
path = "new_ok.parquet"
key = ["id"]
allow_missing = true
contract = "contracts/new_tbl.toml"

[[tables]]
name = "new_bad"
path = "new_bad.parquet"
key = ["id"]
allow_missing = true
contract = "contracts/new_tbl.toml"
"#,
        )
        .unwrap();

        let budget = Arc::new(MemoryBudget::default());
        let opts = SuiteRunOptions {
            config_path,
            memory_limit_override: None,
            strict_override: false,
            fail_fast: false,
            write_diff_dir: None,
            resolved_limit_bytes: budget.total_bytes(),
            resolved_limit_source: "test".to_owned(),
            budget,
        };

        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &cfg,
            &opts,
        )
        .await
        .unwrap();

        assert_eq!(report.tables_total, 2);
        assert_eq!(report.tables[0].status, SuiteTableStatus::MissingLeft);
        assert_eq!(report.tables[0].outcome, ExitOutcome::Clean);
        assert_eq!(report.tables[0].contract_passed, Some(true));
        assert!(report.tables[0].check_report.is_some());

        assert_eq!(report.tables[1].status, SuiteTableStatus::Finding);
        assert_eq!(report.tables[1].outcome, ExitOutcome::Finding);
        assert_eq!(report.tables[1].contract_passed, Some(false));
        assert!(report.tables[1].check_report.is_some());
    }
}
