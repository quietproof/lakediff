use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use lakediff_core::contract::Contract;
use lakediff_core::expect::DiffExpectation;
use lakediff_core::schema::SchemaMode;
use lakediff_core::temporal::AsOf;
use lakediff_core::vector_drift::VectorSpec;
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_source::{LakeSource, SourceUri, open_source, open_source_files};
use serde::{Deserialize, Serialize};

use crate::dirty_keys::DirtyKeysFormat;
use crate::report::{
    CheckReport, DiffReport, ExitOutcome, Finding, MaxDiffThreshold, OnDupPolicy, Severity,
    SuiteFailure, SuiteReport, SuiteTableReport, SuiteTableStatus,
};
use crate::tier0_meta::{MetaDiffOptions, meta_diff};
use crate::tier1_check::PrecomputedDuplicates;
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
    /// Skip tables whose resolved left/right inputs are identical (default `false`).
    pub skip_if_same_inputs: Option<bool>,
    /// Still evaluate `contract` on tables skipped as identical (default `false`).
    pub check_skipped: Option<bool>,
    /// Write dirty keys for keyed tables when `--write-dirty-keys-dir` is set (default `true`).
    pub write_dirty_keys: Option<bool>,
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
    /// Explicit left Parquet files (relative to `<LEFT_DIR>` or absolute); no directory globbing.
    pub left_files: Option<Vec<String>>,
    /// Explicit right Parquet files (relative to `<RIGHT_DIR>` or absolute); no directory globbing.
    pub right_files: Option<Vec<String>>,
    /// `LKDFSNAP` baseline replacing the left dataset (relative to `<LEFT_DIR>` or absolute).
    pub left_snapshot: Option<String>,
    pub skip_if_same_inputs: Option<bool>,
    pub check_skipped: Option<bool>,
    /// Caller-supplied content hash of the left input (compared only with `right_sha256`).
    pub left_sha256: Option<String>,
    /// Caller-supplied content hash of the right input (compared only with `left_sha256`).
    pub right_sha256: Option<String>,
    /// Per-table override of dirty-key export (default `true` when `--write-dirty-keys-dir` is set).
    pub write_dirty_keys: Option<bool>,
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
    /// Directory receiving one dirty-key export per keyed table.
    pub write_dirty_keys_dir: Option<PathBuf>,
    /// Dirty-key export encoding for `write_dirty_keys_dir`.
    pub dirty_keys_format: DirtyKeysFormat,
    /// Concurrent table workers (`1` = sequential, the v0.6 behaviour).
    pub jobs: usize,
    /// Optional fixed per-table memory budget in bytes (must fit `jobs` times in the total).
    pub per_table_memory_limit: Option<usize>,
    /// Deterministic `--as-of` instant for freshness rules.
    pub as_of: Option<AsOf>,
}

impl SuiteRunOptions {
    /// Construct options with v0.6-compatible defaults for the new v0.7 fields.
    #[must_use]
    pub fn new(config_path: PathBuf, budget: Arc<MemoryBudget>) -> Self {
        let bytes = budget.total_bytes();
        Self {
            config_path,
            memory_limit_override: None,
            strict_override: false,
            fail_fast: false,
            write_diff_dir: None,
            budget,
            resolved_limit_bytes: bytes,
            resolved_limit_source: String::new(),
            write_dirty_keys_dir: None,
            dirty_keys_format: DirtyKeysFormat::Parquet,
            jobs: 1,
            per_table_memory_limit: None,
            as_of: None,
        }
    }
}

/// Minimum per-worker budget when `--jobs > 1` splits `--memory-limit` across workers.
pub const MIN_WORKER_MEMORY_BYTES: usize = 64 * 1024 * 1024;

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
            let mut entries: Vec<(&str, &str, bool)> = Vec::new();
            if let Some(snap) = table.left_snapshot.as_deref() {
                entries.push((left_root, snap, true));
            } else if let Some(files) = &table.left_files {
                entries.extend(files.iter().map(|f| (left_root, f.as_str(), true)));
            } else if let Some(left_rel) = table.left_path.as_deref() {
                entries.push((left_root, left_rel, false));
            } else if !table.path.trim().is_empty() {
                entries.push((left_root, table.path.as_str(), false));
            }
            if let Some(files) = &table.right_files {
                entries.extend(files.iter().map(|f| (right_root, f.as_str(), true)));
            } else if let Some(right_rel) = table.right_path.as_deref() {
                entries.push((right_root, right_rel, false));
            } else if !table.path.trim().is_empty() {
                entries.push((right_root, table.path.as_str(), false));
            }
            for (root, rel, allow_abs) in entries {
                let resolved = if allow_abs {
                    join_root_or_abs(root, rel)
                } else {
                    join_root_and_path(root, rel)
                };
                out.push((resolved, Some(PathBuf::from(rel))));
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
            let non_empty = |v: &Option<String>| v.as_deref().is_some_and(|s| !s.trim().is_empty());
            let has_path = !table.path.trim().is_empty();
            let has_left_path = non_empty(&table.left_path);
            let has_right_path = non_empty(&table.right_path);
            let has_left_snapshot = non_empty(&table.left_snapshot);
            for (field, files) in [
                ("left_files", &table.left_files),
                ("right_files", &table.right_files),
            ] {
                if let Some(list) = files {
                    if list.is_empty() || list.iter().any(|f| f.trim().is_empty()) {
                        return Err(LakeDiffError::InvalidContract(format!(
                            "tables[{idx}].{field} must list at least one non-empty file path"
                        )));
                    }
                    let mut seen = std::collections::HashSet::new();
                    for f in list {
                        if !seen.insert(f.trim()) {
                            return Err(LakeDiffError::InvalidContract(format!(
                                "tables[{idx}].{field} lists `{f}` more than once"
                            )));
                        }
                    }
                }
            }
            let has_left_files = table.left_files.is_some();
            let has_right_files = table.right_files.is_some();
            let left_specific = usize::from(has_left_path)
                + usize::from(has_left_files)
                + usize::from(has_left_snapshot);
            let right_specific = usize::from(has_right_path) + usize::from(has_right_files);
            if left_specific > 1 {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}]: `left_path`, `left_files`, and `left_snapshot` are mutually exclusive"
                )));
            }
            if right_specific > 1 {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}]: `right_path` and `right_files` are mutually exclusive"
                )));
            }
            if (table.left_path.is_some() && !has_left_path)
                || (table.right_path.is_some() && !has_right_path)
                || (table.left_snapshot.is_some() && !has_left_snapshot)
            {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}] must set `path`, both `left_path` and `right_path`, or `right_path` with `contract`"
                )));
            }
            if has_path && (has_left_path || has_left_files || right_specific > 0) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}] must set `path`, both `left_path` and `right_path`, or `right_path` with `contract` (`path` may only be combined with `left_snapshot`)"
                )));
            }
            let left_resolved = has_path || left_specific == 1;
            let right_resolved = has_path || right_specific == 1;
            let right_only = is_right_only(table);
            if right_only && table.contract.is_none() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}] sets only a right side (right-only mode) and requires `contract`"
                )));
            }
            if !right_resolved || (!left_resolved && !right_only) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}] must set `path`, both `left_path` and `right_path`, or `right_path` with `contract`"
                )));
            }
            let keyless = table.keyless.or(self.defaults.keyless).unwrap_or(false);
            if !right_only && !keyless && !table.meta_only && table.key.is_empty() {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}] must specify `key` unless `keyless = true` or `meta_only = true`"
                )));
            }
            if has_left_snapshot && (keyless || table.meta_only) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "tables[{idx}].left_snapshot requires a keyed diff (not `keyless` or `meta_only`)"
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
            for (field, v) in [
                ("left_sha256", &table.left_sha256),
                ("right_sha256", &table.right_sha256),
            ] {
                if let Some(h) = v
                    && (h.trim().is_empty() || !h.trim().chars().all(|c| c.is_ascii_hexdigit()))
                {
                    return Err(LakeDiffError::InvalidContract(format!(
                        "tables[{idx}].{field} must be a non-empty hex digest"
                    )));
                }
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

/// Execute all configured tables and aggregate a [`SuiteReport`].
///
/// With `opts.jobs == 1` tables run sequentially (v0.6 behaviour, one table's peak RSS at a time).
/// With `jobs > 1` up to `jobs` tables run concurrently on dedicated worker threads, each with its
/// own runtime and a per-table [`MemoryBudget`] of `per_table_memory_limit` (or
/// `total / workers`, floored at [`MIN_WORKER_MEMORY_BYTES`]), so the sum of active budgets never
/// exceeds the suite `--memory-limit`. The `tables` array, `findings`, and `failures` are always
/// emitted in `suite.toml` declaration order regardless of worker finish order.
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

    if opts.as_of.is_none() {
        prevalidate_as_of_requirements(config, &opts.config_path)?;
    }

    let total_bytes = budget.total_bytes();
    let table_count = config.tables.len();
    let requested_jobs = opts.jobs.max(1);
    let (workers, per_table_bytes) = match opts.per_table_memory_limit {
        Some(per) => {
            if per > total_bytes {
                return Err(LakeDiffError::InvalidContract(format!(
                    "--per-table-memory-limit ({per} bytes) exceeds the suite --memory-limit ({total_bytes} bytes)"
                )));
            }
            let fit = (total_bytes / per.max(1)).max(1);
            (requested_jobs.min(fit).min(table_count.max(1)), Some(per))
        }
        None => {
            let fit = (total_bytes / MIN_WORKER_MEMORY_BYTES).max(1);
            let workers = requested_jobs.min(fit).min(table_count.max(1));
            if workers <= 1 {
                (1, None)
            } else {
                (workers, Some(total_bytes / workers))
            }
        }
    };
    let table_budget = match per_table_bytes {
        Some(bytes) => Arc::new(MemoryBudget::new(bytes)),
        None => Arc::clone(&budget),
    };
    let output_paths = plan_output_paths(config, opts);
    reset_outputs(config, left_root, right_root, opts, &output_paths)?;

    let results: Vec<Option<SingleTableOutcome>> = if workers <= 1 {
        let mut out = Vec::with_capacity(table_count);
        for (idx, table) in config.tables.iter().enumerate() {
            let res = run_single_table(
                left_root,
                right_root,
                config,
                table,
                opts,
                &table_budget,
                &output_paths[idx],
            )
            .await;
            let stop = opts.fail_fast && res.report.outcome != ExitOutcome::Clean;
            out.push(Some(res));
            if stop {
                break;
            }
        }
        out
    } else {
        run_tables_parallel(
            left_root,
            right_root,
            config,
            opts,
            &table_budget,
            &output_paths,
            workers,
        )?
    };

    let mut tables = Vec::with_capacity(table_count);
    let mut findings = Vec::new();
    let mut failures = Vec::new();
    let mut tables_clean = 0usize;
    let mut tables_with_findings = 0usize;
    let mut tables_errored = 0usize;
    let mut tables_skipped = 0usize;
    let mut total_added = 0u64;
    let mut total_removed = 0u64;
    let mut total_modified = 0u64;
    let mut total_within_tolerance = 0u64;
    let mut suite_outcome = ExitOutcome::Clean;

    for table_result in results.into_iter().flatten() {
        let table_outcome = table_result.report.outcome;
        suite_outcome = suite_outcome.max(table_outcome);
        match table_outcome {
            ExitOutcome::Clean => tables_clean += 1,
            ExitOutcome::Finding => tables_with_findings += 1,
            ExitOutcome::Error => tables_errored += 1,
        }
        if table_result.report.status == SuiteTableStatus::SkippedIdentical {
            tables_skipped += 1;
        }
        total_added = total_added.saturating_add(table_result.report.added);
        total_removed = total_removed.saturating_add(table_result.report.removed);
        total_modified = total_modified.saturating_add(table_result.report.modified);
        total_within_tolerance =
            total_within_tolerance.saturating_add(table_result.report.within_tolerance_rows);
        if table_outcome != ExitOutcome::Clean {
            failures.extend(summarize_failures(
                &table_result.report.name,
                &table_result.findings,
            ));
        }
        findings.extend(table_result.findings);
        let stop = opts.fail_fast && table_outcome != ExitOutcome::Clean;
        tables.push(table_result.report);
        if stop {
            break;
        }
    }
    // Fail-fast cuts the report after the first non-clean table; its files go with it.
    for path in output_paths
        .iter()
        .skip(tables.len())
        .flat_map(TableOutputPaths::files)
    {
        remove_stale_file(path)?;
    }

    Ok(SuiteReport {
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
        tables_skipped,
        as_of: opts.as_of.as_ref().map(|a| a.rfc3339_utc.clone()),
        failures,
    })
}

/// Run tables on `workers` OS threads (each with its own 2-thread Tokio runtime, mirroring the
/// CLI's single-table runtime) and return results indexed by declaration order.
fn run_tables_parallel(
    left_root: &str,
    right_root: &str,
    config: &SuiteConfig,
    opts: &SuiteRunOptions,
    table_budget: &Arc<MemoryBudget>,
    output_paths: &[TableOutputPaths],
    workers: usize,
) -> Result<Vec<Option<SingleTableOutcome>>> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    let table_count = config.tables.len();
    let slots: Vec<Mutex<Option<SingleTableOutcome>>> =
        (0..table_count).map(|_| Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);
    // Smallest declaration index of a non-clean table (fail-fast cut-off); usize::MAX = none.
    let first_failure = AtomicUsize::new(usize::MAX);
    let worker_error: Mutex<Option<LakeDiffError>> = Mutex::new(None);

    let run_workers = || {
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    let runtime = match tokio::runtime::Builder::new_multi_thread()
                        .worker_threads(2)
                        .enable_all()
                        .build()
                    {
                        Ok(rt) => rt,
                        Err(err) => {
                            if let Ok(mut slot) = worker_error.lock() {
                                slot.get_or_insert(LakeDiffError::External(format!(
                                    "failed to start suite worker runtime: {err}"
                                )));
                            }
                            return;
                        }
                    };
                    loop {
                        let idx = next_idx.fetch_add(1, AtomicOrdering::SeqCst);
                        if idx >= table_count {
                            break;
                        }
                        if opts.fail_fast && idx > first_failure.load(AtomicOrdering::SeqCst) {
                            continue;
                        }
                        let table = &config.tables[idx];
                        // A fresh budget per table: MemoryBudget reservations are shared atomic
                        // counters, so concurrent tables must never draw from one pool.
                        let own_budget = Arc::new(MemoryBudget::new(table_budget.total_bytes()));
                        let res = runtime.block_on(run_single_table(
                            left_root,
                            right_root,
                            config,
                            table,
                            opts,
                            &own_budget,
                            &output_paths[idx],
                        ));
                        if res.report.outcome != ExitOutcome::Clean {
                            first_failure.fetch_min(idx, AtomicOrdering::SeqCst);
                        }
                        if let Ok(mut slot) = slots[idx].lock() {
                            *slot = Some(res);
                        }
                    }
                });
            }
        });
    };
    if tokio::runtime::Handle::try_current()
        .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
    {
        tokio::task::block_in_place(run_workers);
    } else {
        run_workers();
    }

    if let Some(err) = worker_error.lock().ok().and_then(|mut e| e.take()) {
        return Err(err);
    }
    let mut out = Vec::with_capacity(table_count);
    for (idx, slot) in slots.into_iter().enumerate() {
        let res = slot.into_inner().map_err(|_| {
            LakeDiffError::External(format!("suite worker panicked while running table #{idx}"))
        })?;
        out.push(res);
    }
    Ok(out)
}

/// Fail closed (exit 2) before scanning anything when a contract needs `--as-of` but none was
/// given. Contracts that fail to load are left to the per-table run (reported as table errors).
fn prevalidate_as_of_requirements(config: &SuiteConfig, config_path: &Path) -> Result<()> {
    for table in &config.tables {
        let Some(contract_ref) = &table.contract else {
            continue;
        };
        let object = table
            .contract_object
            .as_deref()
            .or(config.defaults.contract_object.as_deref());
        let resolved = resolve_contract_path(config_path, contract_ref);
        if let Ok((contract, _)) = Contract::from_file_with_object(&resolved, object)
            && contract.needs_as_of()
        {
            return Err(LakeDiffError::InvalidContract(format!(
                "[{}] contract `{}` uses relative freshness rules (max_age_days / forbid_future) and requires --as-of <RFC3339>; wall-clock time is never used",
                resolve_table_name(table),
                resolved.display()
            )));
        }
    }
    Ok(())
}

/// Per-table export paths, planned once for the whole suite so no two tables share a file.
#[derive(Clone, Default)]
struct TableOutputPaths {
    diff: Option<PathBuf>,
    dirty_keys: Option<PathBuf>,
}

impl TableOutputPaths {
    fn files(&self) -> impl Iterator<Item = &PathBuf> {
        self.diff.iter().chain(&self.dirty_keys)
    }
}

/// Refuse any planned output that would overwrite or land inside an input of ANY table, then
/// remove every planned output, so files on disk only ever come from this run.
fn reset_outputs(
    config: &SuiteConfig,
    left_root: &str,
    right_root: &str,
    opts: &SuiteRunOptions,
    output_paths: &[TableOutputPaths],
) -> Result<()> {
    let mut inputs = vec![opts.config_path.clone()];
    for table in &config.tables {
        if let Some(left) = resolve_left_input(left_root, table) {
            inputs.extend(left.local_paths());
        }
        inputs.extend(resolve_right_input(right_root, table).local_paths());
    }
    let dirs = [&opts.write_diff_dir, &opts.write_dirty_keys_dir];
    let planned = || output_paths.iter().flat_map(TableOutputPaths::files);
    for path in dirs.into_iter().flatten().chain(planned()) {
        lakediff_core::output::ensure_output_outside_inputs(path, &inputs)?;
    }
    // Only now touch the filesystem: create the output directories, drop stale outputs.
    for dir in dirs.into_iter().flatten() {
        std::fs::create_dir_all(dir)?;
    }
    for path in planned() {
        remove_stale_file(path)?;
    }
    Ok(())
}

fn plan_output_paths(config: &SuiteConfig, opts: &SuiteRunOptions) -> Vec<TableOutputPaths> {
    let diff = plan_unique_paths(config, opts.write_diff_dir.as_deref(), "parquet", |table| {
        !table.meta_only
    });
    plan_dirty_key_paths(config, opts)
        .into_iter()
        .zip(diff)
        .map(|(dirty_keys, diff)| TableOutputPaths { diff, dirty_keys })
        .collect()
}

/// Dirty-key export paths; `None` when the table cannot produce keys.
fn plan_dirty_key_paths(config: &SuiteConfig, opts: &SuiteRunOptions) -> Vec<Option<PathBuf>> {
    let ext = match opts.dirty_keys_format {
        DirtyKeysFormat::Parquet => "dirty_keys.parquet",
        DirtyKeysFormat::Ndjson => "dirty_keys.ndjson",
    };
    plan_unique_paths(config, opts.write_dirty_keys_dir.as_deref(), ext, |table| {
        let keyless = table.keyless.or(config.defaults.keyless).unwrap_or(false);
        let enabled = table
            .write_dirty_keys
            .or(config.defaults.write_dirty_keys)
            .unwrap_or(true);
        enabled && !keyless && !table.meta_only && !is_right_only(table) && !table.key.is_empty()
    })
}

/// Deterministic, collision-free paths `<dir>/<slug>.<ext>` (then `<slug>-2.<ext>`, ...) in
/// declaration order for the tables `writes` accepts; `None` for the rest or without a `dir`.
fn plan_unique_paths(
    config: &SuiteConfig,
    dir: Option<&Path>,
    ext: &str,
    writes: impl Fn(&SuiteTableConfig) -> bool,
) -> Vec<Option<PathBuf>> {
    let Some(dir) = dir else {
        return vec![None; config.tables.len()];
    };
    // Case-insensitive uniqueness (macOS/Windows filesystems) over the FINAL names, so generated
    // `-N` suffixes can never collide with another table's slug either.
    let mut used: std::collections::HashSet<String> = std::collections::HashSet::new();
    config
        .tables
        .iter()
        .map(|table| {
            if !writes(table) {
                return None;
            }
            let slug = sanitize_table_filename(&resolve_table_name(table));
            let mut n = 1usize;
            let file = loop {
                let candidate = if n == 1 {
                    format!("{slug}.{ext}")
                } else {
                    format!("{slug}-{n}.{ext}")
                };
                if used.insert(candidate.to_ascii_lowercase()) {
                    break candidate;
                }
                n += 1;
            };
            Some(dir.join(file))
        })
        .collect()
}

/// Concise per-failure summary (Error-severity findings of one non-clean table).
fn summarize_failures(table_name: &str, findings: &[Finding]) -> Vec<SuiteFailure> {
    let prefix = format!("[{table_name}] ");
    let mut out: Vec<SuiteFailure> = findings
        .iter()
        .filter(|f| f.severity == Severity::Error)
        .map(|f| SuiteFailure {
            table: table_name.to_owned(),
            kind: failure_kind(&f.rule_id).to_owned(),
            rule_id: f.rule_id.clone(),
            message: f
                .message
                .strip_prefix(&prefix)
                .unwrap_or(&f.message)
                .to_owned(),
        })
        .collect();
    if out.is_empty()
        && let Some(f) = findings.first()
    {
        out.push(SuiteFailure {
            table: table_name.to_owned(),
            kind: failure_kind(&f.rule_id).to_owned(),
            rule_id: f.rule_id.clone(),
            message: f
                .message
                .strip_prefix(&prefix)
                .unwrap_or(&f.message)
                .to_owned(),
        });
    }
    out
}

fn failure_kind(rule_id: &str) -> &'static str {
    if rule_id == "suite.table_error" {
        "error"
    } else if rule_id.starts_with("suite.missing") {
        "missing"
    } else if rule_id.starts_with("contract.") || rule_id.starts_with("odcs") {
        "contract"
    } else if rule_id.contains("drift") {
        "drift"
    } else if rule_id.starts_with("expect.") {
        "expect"
    } else {
        "diff"
    }
}

struct SingleTableOutcome {
    report: SuiteTableReport,
    findings: Vec<Finding>,
}

/// Resolved input for one side of a suite table.
enum SideInput {
    /// A directory / file / object URI (directories are globbed for `*.parquet`).
    Uri(String),
    /// An explicit, manifest-pinned list of files.
    Files { display: String, files: Vec<String> },
    /// An `LKDFSNAP` baseline (left side only).
    Snapshot(String),
}

impl SideInput {
    fn display(&self) -> String {
        match self {
            Self::Uri(u) | Self::Snapshot(u) => u.clone(),
            Self::Files { display, .. } => display.clone(),
        }
    }

    /// `true` when the side is entirely absent (missing local path / every listed file missing).
    fn is_missing(&self) -> bool {
        match self {
            Self::Uri(u) | Self::Snapshot(u) => is_missing_local_table(u),
            Self::Files { files, .. } => files.iter().all(|f| is_missing_local_table(f)),
        }
    }

    async fn open(&self) -> Result<Box<dyn LakeSource>> {
        match self {
            Self::Uri(u) => open_source(u).await,
            Self::Files { display, files } => open_source_files(display.clone(), files).await,
            Self::Snapshot(u) => Err(LakeDiffError::InvalidContract(format!(
                "snapshot `{u}` cannot be opened as a dataset"
            ))),
        }
    }

    /// Local files and directories this side reads (remote URIs contribute nothing).
    fn local_paths(&self) -> Vec<PathBuf> {
        let uris: Vec<&String> = match self {
            Self::Uri(u) | Self::Snapshot(u) => vec![u],
            Self::Files { files, .. } => files.iter().collect(),
        };
        uris.into_iter()
            .filter_map(|u| match SourceUri::parse(u) {
                Ok(SourceUri::LocalPath(p)) => Some(p),
                _ => None,
            })
            .collect()
    }
}

fn files_display(root: &str, files: &[String]) -> String {
    format!(
        "{}[{} files]",
        root.trim_end_matches(['/', '\\']),
        files.len()
    )
}

fn resolve_left_input(root: &str, table: &SuiteTableConfig) -> Option<SideInput> {
    if let Some(snap) = table.left_snapshot.as_deref() {
        return Some(SideInput::Snapshot(join_root_or_abs(root, snap)));
    }
    if let Some(files) = &table.left_files {
        let resolved: Vec<String> = files.iter().map(|f| join_root_or_abs(root, f)).collect();
        return Some(SideInput::Files {
            display: files_display(root, &resolved),
            files: resolved,
        });
    }
    if let Some(p) = table.left_path.as_deref() {
        return Some(SideInput::Uri(join_root_and_path(root, p)));
    }
    if !table.path.trim().is_empty() {
        return Some(SideInput::Uri(join_root_and_path(root, &table.path)));
    }
    None
}

fn resolve_right_input(root: &str, table: &SuiteTableConfig) -> SideInput {
    if let Some(files) = &table.right_files {
        let resolved: Vec<String> = files.iter().map(|f| join_root_or_abs(root, f)).collect();
        return SideInput::Files {
            display: files_display(root, &resolved),
            files: resolved,
        };
    }
    let rel = table.right_path.as_deref().unwrap_or(&table.path);
    SideInput::Uri(join_root_and_path(root, rel))
}

/// Absolute local paths / URIs are kept as-is; relative entries are joined onto `root`.
fn join_root_or_abs(root: &str, entry: &str) -> String {
    let trimmed = entry.trim();
    if trimmed.contains("://") || Path::new(trimmed).is_absolute() {
        trimmed.to_owned()
    } else {
        join_root_and_path(root, trimmed)
    }
}

fn status_for(outcome: ExitOutcome) -> SuiteTableStatus {
    match outcome {
        ExitOutcome::Clean => SuiteTableStatus::Clean,
        ExitOutcome::Finding => SuiteTableStatus::Finding,
        ExitOutcome::Error => SuiteTableStatus::Error,
    }
}

fn empty_table_report(
    name: String,
    left_uri: String,
    right_uri: String,
    status: SuiteTableStatus,
    outcome: ExitOutcome,
) -> SuiteTableReport {
    SuiteTableReport {
        name,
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
    }
}

/// Build reusable duplicate counts when the keyed diff provably saw every right row on exactly
/// the contract's duplicate key (no content/page/DuckLake pruning, no key renames).
fn precomputed_from_diff(
    diff: &DiffReport,
    contract: &Contract,
    renames: &BTreeMap<String, String>,
) -> Option<PrecomputedDuplicates> {
    let stats = diff.right_duplicate_stats.as_ref()?;
    if diff.keyless
        || diff.pruned_rows > 0
        || diff.pruned_files > 0
        || diff.pruned_row_groups > 0
        || diff.page_skip.as_ref().is_some_and(|p| p.rows_skipped > 0)
    {
        return None;
    }
    let key_set: std::collections::BTreeSet<&str> =
        diff.key_columns.iter().map(String::as_str).collect();
    if renames
        .iter()
        .any(|(r, l)| key_set.contains(r.as_str()) || key_set.contains(l.as_str()))
    {
        return None;
    }
    let same_set = |cols: &[String]| {
        cols.len() == key_set.len()
            && cols
                .iter()
                .map(String::as_str)
                .collect::<std::collections::BTreeSet<_>>()
                == key_set
    };
    let targets_match = (!contract.table.primary_key.is_empty()
        && same_set(&contract.table.primary_key))
        || contract.table.composite_unique.iter().any(|g| same_set(g));
    if !targets_match {
        return None;
    }
    Some(PrecomputedDuplicates {
        key_columns: diff.key_columns.clone(),
        total_rows: diff.right_rows,
        duplicate_pk_rows: diff.right_duplicate_pk_count,
        participating_rows: stats.participating_rows,
        distinct_duplicate_keys: stats.distinct_duplicate_keys,
        samples: diff.right_duplicate_pk_samples.clone(),
    })
}

/// Canonical (diff-side) names of `redact_samples` columns: contract columns are right-side
/// names, while diff reports use canonical (left) names for renamed columns.
fn redacted_canonical_columns(
    contract: &Contract,
    renames: &BTreeMap<String, String>,
) -> Vec<String> {
    let mut out = Vec::new();
    for col in contract.redacted_columns() {
        if let Some(left) = renames.get(&col)
            && !out.contains(left)
        {
            out.push(left.clone());
        }
        if !out.contains(&col) {
            out.push(col);
        }
    }
    out
}

/// Drop every cell-value echo from a diff report (used when the table's contract could not be
/// loaded, so `redact_samples` columns are unknown — fail closed on disclosure).
fn strip_diff_cell_values(diff: &mut DiffReport) {
    diff.samples.clear();
    diff.transition_matrix.clear();
    diff.segment_attribution.clear();
    diff.left_duplicate_pk_samples.clear();
    diff.right_duplicate_pk_samples.clear();
    for d in &mut diff.column_attribution_details {
        d.mean_delta = None;
        d.max_abs_delta = None;
    }
}

/// Mask cell values of `redact_samples` columns everywhere a diff report could echo them.
fn redact_diff_report(diff: &mut DiffReport, columns: &[String]) {
    if columns.is_empty() {
        return;
    }
    for d in &mut diff.column_attribution_details {
        if columns.iter().any(|c| c == &d.column) {
            d.mean_delta = None;
            d.max_abs_delta = None;
        }
    }
    const MASK: &str = "<redacted>";
    let is_redacted = |c: &str| columns.iter().any(|r| r == c);
    let key_redacted = diff.key_columns.iter().any(|k| is_redacted(k));
    for sample in &mut diff.samples {
        for (col, val) in &mut sample.values {
            if is_redacted(col) {
                MASK.clone_into(val);
            }
        }
        for (col, (from, to)) in &mut sample.changed_columns {
            if is_redacted(col) {
                MASK.clone_into(from);
                MASK.clone_into(to);
            }
        }
        if key_redacted {
            MASK.clone_into(&mut sample.key);
        }
    }
    for summary in &mut diff.transition_matrix {
        if is_redacted(&summary.column) {
            for pair in &mut summary.pairs {
                MASK.clone_into(&mut pair.from_val);
                MASK.clone_into(&mut pair.to_val);
            }
        }
    }
    for seg in &mut diff.segment_attribution {
        if is_redacted(&seg.column) {
            MASK.clone_into(&mut seg.value);
        }
    }
    for samples in [
        &mut diff.left_duplicate_pk_samples,
        &mut diff.right_duplicate_pk_samples,
    ] {
        for s in samples.iter_mut() {
            for (col, val) in &mut s.key.0 {
                if is_redacted(col) {
                    *val = serde_json::Value::String(MASK.to_owned());
                }
            }
        }
    }
    diff.shapley_attributions
        .retain(|d| !is_redacted(&d.dimension));
}

#[allow(clippy::too_many_lines)]
async fn run_single_table(
    left_root: &str,
    right_root: &str,
    config: &SuiteConfig,
    table: &SuiteTableConfig,
    opts: &SuiteRunOptions,
    budget: &Arc<MemoryBudget>,
    output_paths: &TableOutputPaths,
) -> SingleTableOutcome {
    let table_name = resolve_table_name(table);
    let left_input = resolve_left_input(left_root, table);
    let right_input = resolve_right_input(right_root, table);
    let left_uri = left_input
        .as_ref()
        .map(SideInput::display)
        .unwrap_or_default();
    let right_uri = right_input.display();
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
            return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
        }
    };
    let resolved_contract = table
        .contract
        .as_ref()
        .map(|c| resolve_contract_path(&opts.config_path, c));
    let check_opts_for = |baseline: Option<BaselineInput>,
                          precomputed: Option<PrecomputedDuplicates>|
     -> Option<CheckOptions> {
        resolved_contract.as_ref().map(|path| CheckOptions {
            contract_path: Some(path.clone()),
            contract_object: contract_object.clone(),
            baseline,
            save_profile: None,
            budget: Arc::clone(budget),
            vector_columns: parsed_vector_columns.clone(),
            as_of: opts.as_of.clone(),
            precomputed_duplicates: precomputed,
        })
    };

    // Right-only (genesis) tables: contract check only.
    let Some(left_input) = left_input else {
        if right_input.is_missing() {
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
        let Some(check_opts) = check_opts_for(None, None) else {
            return error_table_outcome(
                table_name,
                left_uri,
                right_uri,
                "right-only table requires `contract`".to_owned(),
                None,
            );
        };
        return contract_only_outcome(
            table_name,
            left_uri,
            right_uri,
            &right_input,
            &check_opts,
            None,
        )
        .await;
    };

    let left_missing = left_input.is_missing();
    let right_missing = right_input.is_missing();
    if left_missing {
        if !right_missing
            && table.allow_missing
            && let Some(check_opts) = check_opts_for(None, None)
        {
            return contract_only_outcome(
                table_name,
                left_uri,
                right_uri,
                &right_input,
                &check_opts,
                Some(SuiteTableStatus::MissingLeft),
            )
            .await;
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

    // Identical-input fast skip (no Parquet is read).
    let skip_enabled = table
        .skip_if_same_inputs
        .or(config.defaults.skip_if_same_inputs)
        .unwrap_or(false);
    if skip_enabled && inputs_identical(table, &left_input, &right_input) {
        let check_skipped = table
            .check_skipped
            .or(config.defaults.check_skipped)
            .unwrap_or(false);
        if check_skipped && let Some(check_opts) = check_opts_for(None, None) {
            return contract_only_outcome(
                table_name,
                left_uri,
                right_uri,
                &right_input,
                &check_opts,
                Some(SuiteTableStatus::SkippedIdentical),
            )
            .await;
        }
        return SingleTableOutcome {
            report: empty_table_report(
                table_name,
                left_uri,
                right_uri,
                SuiteTableStatus::SkippedIdentical,
                ExitOutcome::Clean,
            ),
            findings: Vec::new(),
        };
    }

    // Load the contract up front (duplicate-sample limit, redaction, reuse); load errors are
    // reported after the diff exactly as in v0.6.
    let contract_load: Option<Result<Contract>> = resolved_contract.as_ref().map(|path| {
        Contract::from_file_with_object(path, contract_object.as_deref()).map(|(c, _)| c)
    });
    let loaded_contract = contract_load.as_ref().and_then(|r| r.as_ref().ok());

    let snapshot_path = match &left_input {
        SideInput::Snapshot(p) => Some(PathBuf::from(p)),
        _ => None,
    };
    let (left_src, right_src): (Option<Box<dyn LakeSource>>, Box<dyn LakeSource>) = if snapshot_path
        .is_some()
    {
        match right_input.open().await {
            Ok(r) => (None, r),
            Err(err) => {
                return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
            }
        }
    } else {
        let (left_res, right_res) = tokio::join!(left_input.open(), right_input.open());
        match (left_res, right_res) {
            (Ok(l), Ok(r)) => (Some(l), r),
            (Err(err), _) | (_, Err(err)) => {
                return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
            }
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
    let mut diff_report: Option<Box<DiffReport>> = None;

    let diff_outcome = if table.meta_only {
        let Some(left_ref) = left_src.as_deref() else {
            return error_table_outcome(
                table_name,
                left_uri,
                right_uri,
                "meta_only requires a left dataset (not left_snapshot)".to_owned(),
                None,
            );
        };
        let meta_opts = MetaDiffOptions {
            schema_mode,
            ignore_columns: table.ignore_columns.clone(),
            select_columns: select_columns.clone(),
            renames: table.rename.clone(),
            coerce_naive_utc: false,
        };
        match meta_diff(left_ref, right_src.as_ref(), &meta_opts).await {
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
        diff_opts.write_diff.clone_from(&output_paths.diff);
        diff_opts
            .write_dirty_keys
            .clone_from(&output_paths.dirty_keys);
        diff_opts.on_dup = on_dup;
        diff_opts.sample_limit = sample_limit;
        diff_opts.attribution_samples = attribution_samples;
        diff_opts.keyless = keyless;
        diff_opts.vector_columns = parsed_vector_columns.clone();
        diff_opts.min_cosine = min_cosine;
        diff_opts.norm_tol = norm_tol;
        diff_opts.against_snap.clone_from(&snapshot_path);
        if let Some(c) = loaded_contract {
            diff_opts.duplicate_sample_limit = c
                .table
                .duplicate_key_sample_limit
                .unwrap_or(lakediff_core::contract::DEFAULT_DUPLICATE_KEY_SAMPLE_LIMIT);
        }

        match tier2_diff(left_src.as_deref(), right_src.as_ref(), &diff_opts).await {
            Ok(mut rep) => {
                match contract_load.as_ref() {
                    Some(Ok(c)) => {
                        redact_diff_report(&mut rep, &redacted_canonical_columns(c, &table.rename));
                    }
                    Some(Err(_)) => strip_diff_cell_values(&mut rep),
                    None => {}
                }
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

    if let Some(load) = contract_load {
        let loaded_contract = match load {
            Ok(c) => c,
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
            match left_src {
                Some(src) => Some(BaselineInput::Source(src)),
                None => {
                    return error_table_outcome(
                        table_name,
                        left_uri,
                        right_uri,
                        "contract requires a full left baseline (schema_mode / drift / vector rules), which a `left_snapshot` cannot provide".to_owned(),
                        diff_report,
                    );
                }
            }
        } else if needs_row_count_baseline {
            let left_rows = match diff_report.as_ref() {
                Some(d) => d.left_rows,
                None => match left_src.as_deref() {
                    Some(src) => match src.snapshot_meta().await {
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
                    None => 0,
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

        let precomputed = diff_report
            .as_deref()
            .and_then(|d| precomputed_from_diff(d, &loaded_contract, &table.rename));
        let Some(check_opts) = check_opts_for(baseline, precomputed) else {
            return error_table_outcome(
                table_name,
                left_uri,
                right_uri,
                "contract path unavailable".to_owned(),
                diff_report,
            );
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
                let mut report = table_report_from_diff(
                    table_name,
                    left_uri,
                    right_uri,
                    SuiteTableStatus::Error,
                    ExitOutcome::Error,
                    diff_report,
                );
                report.contract_passed = Some(false);
                report.error = Some(msg);
                return SingleTableOutcome {
                    report,
                    findings: suite_findings,
                };
            }
        }
    }

    let mut report = table_report_from_diff(
        table_name,
        left_uri,
        right_uri,
        status_for(table_outcome),
        table_outcome,
        diff_report,
    );
    report.contract_passed = contract_passed;
    report.check_report = check_report;
    SingleTableOutcome {
        report,
        findings: suite_findings,
    }
}

fn remove_stale_file(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(LakeDiffError::Io(err)),
    }
}

fn table_report_from_diff(
    name: String,
    left_uri: String,
    right_uri: String,
    status: SuiteTableStatus,
    outcome: ExitOutcome,
    diff_report: Option<Box<DiffReport>>,
) -> SuiteTableReport {
    let mut report = empty_table_report(name, left_uri, right_uri, status, outcome);
    if let Some(rep) = diff_report.as_deref() {
        report.added = rep.added;
        report.removed = rep.removed;
        report.modified = rep.modified;
        report.within_tolerance_rows = rep.within_tolerance_rows;
        report.pruned_files = rep.pruned_files;
        report.pruned_row_groups = rep.pruned_row_groups;
        report.top_changed_columns = compute_top_changed_columns(&rep.column_attribution);
        report.dirty_keys_path.clone_from(&rep.dirty_keys_path);
        report.dirty_key_count = rep.dirty_key_count;
    }
    report.diff_report = diff_report;
    report
}

/// `skip_if_same_inputs`: identical caller-supplied hashes, or identical canonical local file sets.
fn inputs_identical(table: &SuiteTableConfig, left: &SideInput, right: &SideInput) -> bool {
    if let (Some(l), Some(r)) = (&table.left_sha256, &table.right_sha256) {
        return l.trim().eq_ignore_ascii_case(r.trim());
    }
    // Only like-for-like specs can be the same dataset: a directory adds Hive partition columns
    // that the same files listed explicitly do not have.
    let canonical = |side: &SideInput| -> Option<Vec<PathBuf>> {
        let local = side.local_paths();
        let expected = match side {
            SideInput::Uri(_) => 1,
            SideInput::Files { files, .. } => files.len(),
            SideInput::Snapshot(_) => return None,
        };
        if local.len() != expected {
            return None;
        }
        let mut canon = local
            .iter()
            .map(std::fs::canonicalize)
            .collect::<std::io::Result<Vec<_>>>()
            .ok()?;
        canon.sort();
        // A repeated file is a config error; leave it to the normal open path to report.
        if canon.is_empty() || canon.windows(2).any(|w| w[0] == w[1]) {
            return None;
        }
        Some(canon)
    };
    std::mem::discriminant(left) == std::mem::discriminant(right)
        && matches!((canonical(left), canonical(right)), (Some(l), Some(r)) if l == r)
}

/// Contract-only evaluation of the right side (right-only, missing-left, or skipped tables).
async fn contract_only_outcome(
    table_name: String,
    left_uri: String,
    right_uri: String,
    right_input: &SideInput,
    check_opts: &CheckOptions,
    clean_status: Option<SuiteTableStatus>,
) -> SingleTableOutcome {
    let right_src = match right_input.open().await {
        Ok(src) => src,
        Err(err) => {
            return error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None);
        }
    };
    match check(right_src.as_ref(), check_opts).await {
        Ok(rep) => {
            let outcome = rep.outcome;
            let status = match (outcome, clean_status) {
                (ExitOutcome::Clean, Some(s)) => s,
                (o, _) => status_for(o),
            };
            let mut suite_findings = Vec::new();
            extend_tagged_findings(&mut suite_findings, &table_name, &right_uri, &rep.findings);
            let mut report = empty_table_report(table_name, left_uri, right_uri, status, outcome);
            report.contract_passed = Some(outcome == ExitOutcome::Clean);
            report.check_report = Some(Box::new(rep));
            SingleTableOutcome {
                report,
                findings: suite_findings,
            }
        }
        Err(err) => error_table_outcome(table_name, left_uri, right_uri, err.to_string(), None),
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
        && table.left_files.is_none()
        && table.left_snapshot.is_none()
        && (table
            .right_path
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || table.right_files.is_some())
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
            write_dirty_keys_dir: None,
            dirty_keys_format: crate::dirty_keys::DirtyKeysFormat::Parquet,
            jobs: 1,
            per_table_memory_limit: None,
            as_of: None,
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
            write_dirty_keys_dir: None,
            dirty_keys_format: crate::dirty_keys::DirtyKeysFormat::Parquet,
            jobs: 1,
            per_table_memory_limit: None,
            as_of: None,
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
            write_dirty_keys_dir: None,
            dirty_keys_format: crate::dirty_keys::DirtyKeysFormat::Parquet,
            jobs: 1,
            per_table_memory_limit: None,
            as_of: None,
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
            write_dirty_keys_dir: None,
            dirty_keys_format: crate::dirty_keys::DirtyKeysFormat::Parquet,
            jobs: 1,
            per_table_memory_limit: None,
            as_of: None,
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
                write_dirty_keys_dir: None,
                dirty_keys_format: crate::dirty_keys::DirtyKeysFormat::Parquet,
                jobs: 1,
                per_table_memory_limit: None,
                as_of: None,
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
            write_dirty_keys_dir: None,
            dirty_keys_format: crate::dirty_keys::DirtyKeysFormat::Parquet,
            jobs: 1,
            per_table_memory_limit: None,
            as_of: None,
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
            write_dirty_keys_dir: None,
            dirty_keys_format: crate::dirty_keys::DirtyKeysFormat::Parquet,
            jobs: 1,
            per_table_memory_limit: None,
            as_of: None,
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
            write_dirty_keys_dir: None,
            dirty_keys_format: crate::dirty_keys::DirtyKeysFormat::Parquet,
            jobs: 1,
            per_table_memory_limit: None,
            as_of: None,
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
            write_dirty_keys_dir: None,
            dirty_keys_format: crate::dirty_keys::DirtyKeysFormat::Parquet,
            jobs: 1,
            per_table_memory_limit: None,
            as_of: None,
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
            write_dirty_keys_dir: None,
            dirty_keys_format: crate::dirty_keys::DirtyKeysFormat::Parquet,
            jobs: 1,
            per_table_memory_limit: None,
            as_of: None,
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

    #[test]
    fn dirty_key_paths_are_collision_free_case_insensitively() {
        let mut cfg = String::new();
        for name in ["Orders", "orders", "a", "a", "a-2", "a/2"] {
            cfg.push_str(&format!(
                "[[tables]]\nname = \"{name}\"\npath = \"p\"\nkey = [\"id\"]\n\n"
            ));
        }
        cfg.push_str("[[tables]]\nname = \"kl\"\npath = \"p\"\nkeyless = true\n");
        let config = SuiteConfig::from_toml_str(&cfg).unwrap();
        let mut opts = SuiteRunOptions::new(
            PathBuf::from("suite.toml"),
            Arc::new(MemoryBudget::new(64 * 1024 * 1024)),
        );
        opts.write_dirty_keys_dir = Some(PathBuf::from("out"));
        let names: Vec<Option<String>> = plan_dirty_key_paths(&config, &opts)
            .into_iter()
            .map(|p| p.map(|p| p.file_name().unwrap().to_string_lossy().into_owned()))
            .collect();
        assert_eq!(
            names,
            vec![
                Some("Orders.dirty_keys.parquet".to_owned()),
                Some("orders-2.dirty_keys.parquet".to_owned()),
                Some("a.dirty_keys.parquet".to_owned()),
                Some("a-2.dirty_keys.parquet".to_owned()),
                Some("a-2-2.dirty_keys.parquet".to_owned()),
                Some("a_2.dirty_keys.parquet".to_owned()),
                None,
            ]
        );
    }

    #[tokio::test]
    async fn diff_dir_outputs_never_collide_case_insensitively() {
        let tmp = tempfile::tempdir().unwrap();
        let left_root = tmp.path().join("left");
        let right_root = tmp.path().join("right");
        let diff_dir = tmp.path().join("diffs");
        // `Orders` adds id 3; `orders` adds ids 10 and 11. Same slug modulo case.
        write_parquet_table(&left_root.join("t1"), "p.parquet", &[1, 2], &["a", "b"]);
        write_parquet_table(
            &right_root.join("t1"),
            "p.parquet",
            &[1, 2, 3],
            &["a", "b", "c"],
        );
        write_parquet_table(&left_root.join("t2"), "p.parquet", &[1], &["a"]);
        write_parquet_table(
            &right_root.join("t2"),
            "p.parquet",
            &[1, 10, 11],
            &["a", "x", "y"],
        );
        let config = SuiteConfig::from_toml_str(
            "[[tables]]\nname = \"Orders\"\npath = \"t1\"\nkey = [\"id\"]\n\n\
             [[tables]]\nname = \"orders\"\npath = \"t2\"\nkey = [\"id\"]\n",
        )
        .unwrap();
        let mut opts = SuiteRunOptions::new(
            tmp.path().join("suite.toml"),
            Arc::new(MemoryBudget::new(64 * 1024 * 1024)),
        );
        opts.write_diff_dir = Some(diff_dir.clone());
        let report = run_suite(
            left_root.to_str().unwrap(),
            right_root.to_str().unwrap(),
            &config,
            &opts,
        )
        .await
        .unwrap();
        assert_eq!(report.tables_with_findings, 2);

        let read_ids = |name: &str| -> Vec<i64> {
            let file = File::open(diff_dir.join(name)).unwrap();
            let reader =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                    .unwrap()
                    .build()
                    .unwrap();
            let mut ids = Vec::new();
            for batch in reader {
                let batch = batch.unwrap();
                let col = batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                ids.extend(col.iter().flatten());
            }
            ids.sort_unstable();
            ids
        };
        let mut files: Vec<String> = std::fs::read_dir(&diff_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        files.sort();
        assert_eq!(files, vec!["Orders.parquet", "orders-2.parquet"]);
        assert_eq!(read_ids("Orders.parquet"), vec![3]);
        assert_eq!(read_ids("orders-2.parquet"), vec![10, 11]);
    }
}
