use std::collections::BTreeMap;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use lakediff_core::schema::SchemaMode;
use lakediff_core::{LakeDiffError, Result};
use lakediff_engine::report::OnDupPolicy;

#[derive(Parser, Debug)]
#[command(
    name = "lakediff",
    version,
    about = "Pure-Rust lakehouse diff, contract, and drift engine"
)]
pub(crate) struct Cli {
    #[arg(long, global = true, env = "LAKEDIFF_TMPDIR", value_name = "DIR")]
    pub(crate) spill_dir: Option<PathBuf>,
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum OutputFormat {
    Term,
    Json,
    Markdown,
    Sarif,
    AgentBrief,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliSchemaMode {
    Evolve,
    Intersect,
    Strict,
}

impl From<CliSchemaMode> for SchemaMode {
    fn from(mode: CliSchemaMode) -> Self {
        match mode {
            CliSchemaMode::Evolve => Self::Evolve,
            CliSchemaMode::Intersect => Self::Intersect,
            CliSchemaMode::Strict => Self::Strict,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliOnDupPolicy {
    Error,
    Warn,
    Match,
}

impl From<CliOnDupPolicy> for OnDupPolicy {
    fn from(policy: CliOnDupPolicy) -> Self {
        match policy {
            CliOnDupPolicy::Error => Self::Error,
            CliOnDupPolicy::Warn => Self::Warn,
            CliOnDupPolicy::Match => Self::Match,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliDirtyKeysFormat {
    Parquet,
    Ndjson,
}

impl From<CliDirtyKeysFormat> for lakediff_engine::dirty_keys::DirtyKeysFormat {
    fn from(f: CliDirtyKeysFormat) -> Self {
        match f {
            CliDirtyKeysFormat::Parquet => Self::Parquet,
            CliDirtyKeysFormat::Ndjson => Self::Ndjson,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliAttributionMode {
    Sampled,
    Exact,
}

#[derive(Subcommand, Debug)]
pub(crate) enum Command {
    /// Inspect Parquet metadata, statistics trustworthiness, and index coverage.
    Inspect {
        uri: String,
        #[arg(long, value_enum, default_value_t = OutputFormat::Term)]
        format: OutputFormat,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Compare two datasets (Tier 0 metadata diff or Tier 2 row-level diff).
    Diff(Box<DiffCliArgs>),
    /// Write a pre-bucketed 24 B/row LKDFSNAP baseline snapshot.
    Snapshot {
        uri: String,
        #[arg(long, value_delimiter = ',')]
        key: Vec<String>,
        #[arg(short = 'o', long = "output")]
        output: PathBuf,
        #[arg(long, value_delimiter = ',')]
        ignore_columns: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        select: Vec<String>,
        #[arg(long, default_value = "256MiB")]
        memory_limit: String,
        #[arg(long, value_enum, default_value_t = OutputFormat::Term)]
        format: OutputFormat,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Validate a dataset against a data contract and/or baseline drift profile.
    Check {
        /// Dataset URI, or `@list.txt` naming an explicit file list (omit when using `--file`).
        uri: Option<String>,
        /// Explicit dataset file (repeatable); scans exactly these files, no directory globbing.
        #[arg(long = "file", value_name = "PATH")]
        files: Vec<String>,
        /// Deterministic evaluation instant (RFC 3339, e.g. 2026-12-06T00:00:00Z) for
        /// `max_age_days` / `forbid_future`; required by those rules (never wall-clock).
        #[arg(long, value_name = "RFC3339")]
        as_of: Option<String>,
        #[arg(long)]
        contract: Option<PathBuf>,
        #[arg(long)]
        object: Option<String>,
        #[arg(long)]
        baseline: Option<String>,
        #[arg(long)]
        save_profile: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
        #[arg(long, default_value = "256MiB")]
        memory_limit: String,
        #[arg(long = "vector-col", value_delimiter = ',')]
        vector_columns: Vec<String>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Term)]
        format: OutputFormat,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Run a multi-table diff and contract suite from a TOML config file.
    Suite {
        left_dir: String,
        right_dir: String,
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        memory_limit: Option<String>,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        fail_fast: bool,
        #[arg(long)]
        write_diff_dir: Option<PathBuf>,
        /// Write one dirty-key export per keyed table into DIR (deterministic slugified names).
        #[arg(long, value_name = "DIR")]
        write_dirty_keys_dir: Option<PathBuf>,
        /// Encoding for `--write-dirty-keys-dir` files.
        #[arg(long, value_enum, default_value_t = CliDirtyKeysFormat::Parquet)]
        dirty_keys_format: CliDirtyKeysFormat,
        /// Concurrent table workers: an integer >= 1 or `auto` (default 1 = sequential).
        #[arg(long, default_value = "1", value_name = "N|auto")]
        jobs: String,
        /// Fixed per-table memory budget; `jobs x this` must fit in `--memory-limit`.
        #[arg(long, value_name = "SIZE")]
        per_table_memory_limit: Option<String>,
        /// Deterministic evaluation instant (RFC 3339) for contract freshness rules.
        #[arg(long, value_name = "RFC3339")]
        as_of: Option<String>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Term)]
        format: OutputFormat,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Canonical order-independent, duplicate-preserving multiset digest of a dataset.
    Hash {
        /// Dataset URI, or `@list.txt` naming an explicit file list (omit when using `--file`).
        uri: Option<String>,
        /// Explicit dataset file (repeatable).
        #[arg(long = "file", value_name = "PATH")]
        files: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        ignore_columns: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        select: Vec<String>,
        #[arg(long, default_value = "256MiB")]
        memory_limit: String,
        #[arg(long, value_enum, default_value_t = OutputFormat::Term)]
        format: OutputFormat,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Discover tables under a target URI and scaffold suite.toml / contract.toml files.
    Init {
        target_uri: String,
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
        #[arg(long)]
        contracts_dir: Option<PathBuf>,
        #[arg(long, default_value = "256MiB")]
        memory_limit: String,
        #[arg(long, value_enum, default_value_t = OutputFormat::Term)]
        format: OutputFormat,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Import an ODCS v3.2 YAML contract and output normalized LakeDiff TOML.
    ImportOdcs {
        input: PathBuf,
        #[arg(long)]
        object: Option<String>,
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
    },
    /// Run a read-only stdio MCP (JSON-RPC 2.0) server.
    Mcp {
        /// Directory the server may read under (repeatable). Defaults to the current directory;
        /// every local path, suite file and table entry must resolve inside one of them.
        #[arg(long)]
        allow_root: Vec<PathBuf>,
        #[arg(long)]
        allow_remote: bool,
        #[arg(long, default_value = "256MiB")]
        memory_limit: String,
    },
}

#[derive(clap::Args, Debug)]
pub(crate) struct DiffCliArgs {
    /// Left dataset URI (or `@list.txt`); in `--against` mode this is the target dataset.
    pub(crate) left_uri: Option<String>,
    /// Right dataset URI (or `@list.txt`, or `@<snapshot>` shorthand for DuckLake/Delta).
    pub(crate) right_uri: Option<String>,
    /// Explicit left file (repeatable); replaces the positional left URI.
    #[arg(long = "left-file", value_name = "PATH")]
    pub(crate) left_files: Vec<String>,
    /// Explicit right file (repeatable); replaces the positional right URI.
    #[arg(long = "right-file", value_name = "PATH")]
    pub(crate) right_files: Vec<String>,
    #[arg(long)]
    pub(crate) against: Option<PathBuf>,
    #[arg(long, value_delimiter = ',')]
    pub(crate) key: Vec<String>,
    #[arg(long)]
    pub(crate) meta_only: bool,
    #[arg(long, value_enum, default_value_t = CliSchemaMode::Evolve)]
    pub(crate) schema_mode: CliSchemaMode,
    #[arg(long, value_delimiter = ',')]
    pub(crate) ignore_columns: Vec<String>,
    #[arg(long, value_delimiter = ',')]
    pub(crate) select: Vec<String>,
    #[arg(long = "rename")]
    pub(crate) renames: Vec<String>,
    #[arg(long)]
    pub(crate) coerce_naive_utc: bool,
    #[arg(long)]
    pub(crate) strict: bool,
    #[arg(long, default_value = "256MiB")]
    pub(crate) memory_limit: String,
    #[arg(long, hide = true)]
    pub(crate) no_content_prune: bool,
    #[arg(long)]
    pub(crate) max_diff: Option<String>,
    #[arg(long)]
    pub(crate) expect: Option<PathBuf>,
    #[arg(long)]
    pub(crate) shapley: bool,
    #[arg(long, value_enum, default_value_t = CliOnDupPolicy::Error)]
    pub(crate) on_dup: CliOnDupPolicy,
    #[arg(long, default_value_t = 20)]
    pub(crate) sample: usize,
    #[arg(long, default_value_t = 4096)]
    pub(crate) attribution_samples: usize,
    #[arg(long, value_enum)]
    pub(crate) attribution: Option<CliAttributionMode>,
    #[arg(long, allow_negative_numbers = true)]
    pub(crate) float_tol: Option<f64>,
    #[arg(long, allow_negative_numbers = true)]
    pub(crate) rel_tol: Option<f64>,
    #[arg(long)]
    pub(crate) write_diff: Option<PathBuf>,
    /// Stream every dirty primary key (added/removed/modified) to `.parquet` or `.ndjson`.
    #[arg(long, value_name = "PATH")]
    pub(crate) write_dirty_keys: Option<PathBuf>,
    /// Maximum distinct colliding key tuples reported per side (`--on-dup warn|match`).
    #[arg(long, default_value_t = lakediff_engine::tier2_diff::DEFAULT_DUPLICATE_SAMPLE_LIMIT)]
    pub(crate) duplicate_sample_limit: usize,
    #[arg(long)]
    pub(crate) keyless: bool,
    #[arg(long = "vector-col", value_delimiter = ',')]
    pub(crate) vector_columns: Vec<String>,
    #[arg(long, allow_negative_numbers = true)]
    pub(crate) min_cosine: Option<f64>,
    #[arg(long, allow_negative_numbers = true)]
    pub(crate) norm_tol: Option<f64>,
    #[arg(long)]
    pub(crate) write_triage_pack: Option<PathBuf>,
    #[arg(long, default_value_t = lakediff_engine::DEFAULT_TRIAGE_LIMIT)]
    pub(crate) triage_limit: usize,
    #[arg(long, value_enum, default_value_t = OutputFormat::Term)]
    pub(crate) format: OutputFormat,
    #[arg(long)]
    pub(crate) report: Option<PathBuf>,
}

/// Parse `--rename right=left` pairs into a `BTreeMap<right_col, left_col>`.
pub(crate) fn parse_renames(raw: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for entry in raw {
        let Some((right, left)) = entry.split_once('=') else {
            return Err(LakeDiffError::InvalidContract(format!(
                "invalid --rename `{entry}`; expected `right=left`"
            )));
        };
        let right = right.trim();
        let left = left.trim();
        if right.is_empty() || left.is_empty() {
            return Err(LakeDiffError::InvalidContract(format!(
                "invalid --rename `{entry}`; column names must be non-empty"
            )));
        }
        map.insert(right.to_owned(), left.to_owned());
    }
    Ok(map)
}

/// Normalize `--key` column names, rejecting empty segments such as `--key ""` or `--key "id,"`.
pub(crate) fn normalize_keys(raw: Vec<String>) -> Result<Vec<String>> {
    let mut keys = Vec::with_capacity(raw.len());
    for entry in raw {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return Err(LakeDiffError::InvalidContract(
                "invalid --key: key column name cannot be empty".to_owned(),
            ));
        }
        keys.push(trimmed.to_owned());
    }
    Ok(keys)
}

/// Returns `true` when `--baseline` looks like a local `.json` profile file path.
pub(crate) fn is_local_json_profile(baseline: &str) -> bool {
    baseline.ends_with(".json") && !baseline.contains("://")
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;

    #[test]
    fn parses_inspect_subcommand() {
        let cli = Cli::try_parse_from([
            "lakediff",
            "inspect",
            "s3://bucket/table.parquet",
            "--format",
            "json",
            "--report",
            "out.json",
        ])
        .unwrap();

        match cli.command {
            Command::Inspect {
                uri,
                format,
                report,
            } => {
                assert_eq!(uri, "s3://bucket/table.parquet");
                assert_eq!(format, OutputFormat::Json);
                assert_eq!(report, Some(PathBuf::from("out.json")));
            }
            _ => panic!("expected Inspect"),
        }
    }

    #[test]
    fn parses_diff_meta_only_with_renames_and_ignore_columns() {
        let cli = Cli::try_parse_from([
            "lakediff",
            "diff",
            "left.parquet",
            "right.parquet",
            "--meta-only",
            "--schema-mode",
            "strict",
            "--ignore-columns",
            "col_a,col_b",
            "--rename",
            "amt=amount",
            "--rename",
            "uid=user_id",
            "--coerce-naive-utc",
            "--strict",
            "--format",
            "sarif",
        ])
        .unwrap();

        match cli.command {
            Command::Diff(args) => {
                assert_eq!(args.left_uri.as_deref(), Some("left.parquet"));
                assert_eq!(args.right_uri.as_deref(), Some("right.parquet"));
                assert!(args.meta_only);
                assert_eq!(args.schema_mode, CliSchemaMode::Strict);
                assert_eq!(args.ignore_columns, vec!["col_a", "col_b"]);
                assert!(args.coerce_naive_utc);
                assert!(args.strict);
                assert_eq!(args.format, OutputFormat::Sarif);

                let parsed = parse_renames(&args.renames).unwrap();
                assert_eq!(parsed.get("amt").map(String::as_str), Some("amount"));
                assert_eq!(parsed.get("uid").map(String::as_str), Some("user_id"));
            }
            _ => panic!("expected Diff"),
        }
    }

    #[test]
    fn parses_check_with_contract_baseline_and_save_profile() {
        let cli = Cli::try_parse_from([
            "lakediff",
            "check",
            "./data",
            "--contract",
            "contract.toml",
            "--baseline",
            "baseline.json",
            "--save-profile",
            "next.json",
            "--memory-limit",
            "64MiB",
            "--format",
            "markdown",
        ])
        .unwrap();

        match cli.command {
            Command::Check {
                uri,
                contract,
                baseline,
                save_profile,
                memory_limit,
                format,
                ..
            } => {
                assert_eq!(uri.as_deref(), Some("./data"));
                assert_eq!(contract, Some(PathBuf::from("contract.toml")));
                assert_eq!(baseline.as_deref(), Some("baseline.json"));
                assert_eq!(save_profile, Some(PathBuf::from("next.json")));
                assert_eq!(memory_limit, "64MiB");
                assert_eq!(format, OutputFormat::Markdown);
                assert!(is_local_json_profile(baseline.as_deref().unwrap()));
                assert!(!is_local_json_profile("s3://bucket/baseline.json"));
            }
            _ => panic!("expected Check"),
        }
    }

    #[test]
    fn rejects_malformed_renames() {
        assert!(parse_renames(&["missing_equals".to_owned()]).is_err());
        assert!(parse_renames(&["=left".to_owned()]).is_err());
        assert!(parse_renames(&["right=".to_owned()]).is_err());
    }

    #[test]
    fn parses_diff_tier2_flags_and_composite_keys() {
        let cli = Cli::try_parse_from([
            "lakediff",
            "diff",
            "right.parquet",
            "--against",
            "base.snap",
            "--key",
            "k1,k2",
            "--max-diff",
            "2.5%",
            "--on-dup",
            "warn",
            "--sample",
            "5",
            "--attribution-samples",
            "1024",
            "--attribution",
            "exact",
            "--memory-limit",
            "64MiB",
        ])
        .unwrap();

        match cli.command {
            Command::Diff(args) => {
                assert_eq!(args.left_uri.as_deref(), Some("right.parquet"));
                assert!(args.right_uri.is_none());
                assert_eq!(args.against, Some(PathBuf::from("base.snap")));
                assert_eq!(normalize_keys(args.key).unwrap(), vec!["k1", "k2"]);
                assert!(!args.meta_only);
                assert_eq!(args.max_diff.as_deref(), Some("2.5%"));
                assert_eq!(args.on_dup, CliOnDupPolicy::Warn);
                assert_eq!(args.sample, 5);
                assert_eq!(args.attribution_samples, 1024);
                assert_eq!(args.attribution, Some(CliAttributionMode::Exact));
                assert_eq!(args.memory_limit, "64MiB");
            }
            _ => panic!("expected Diff"),
        }
    }

    #[test]
    fn parses_diff_repeatable_key_and_omitted_key_defaults() {
        let cli_repeat = Cli::try_parse_from([
            "lakediff",
            "diff",
            "a.parquet",
            "b.parquet",
            "--key",
            "tenant_id",
            "--key",
            "id",
        ])
        .unwrap();

        match cli_repeat.command {
            Command::Diff(args) => {
                assert_eq!(normalize_keys(args.key).unwrap(), vec!["tenant_id", "id"]);
                assert_eq!(args.on_dup, CliOnDupPolicy::Error);
                assert_eq!(args.sample, 20);
                assert_eq!(args.attribution_samples, 4096);
                assert_eq!(args.attribution, None);
            }
            _ => panic!("expected Diff"),
        }

        let cli_omitted = Cli::try_parse_from([
            "lakediff",
            "diff",
            "ducklake:lake.sqlite@1",
            "ducklake:lake.sqlite@2",
        ])
        .unwrap();

        match cli_omitted.command {
            Command::Diff(args) => {
                assert!(normalize_keys(args.key).unwrap().is_empty());
            }
            _ => panic!("expected Diff"),
        }
    }

    #[test]
    fn parses_snapshot_subcommand_with_and_without_key() {
        let cli = Cli::try_parse_from([
            "lakediff",
            "snapshot",
            "data.parquet",
            "--key",
            "k1,k2",
            "-o",
            "base.snap",
            "--ignore-columns",
            "updated_at,notes",
            "--memory-limit",
            "32MiB",
            "--format",
            "json",
            "--report",
            "snap.json",
        ])
        .unwrap();

        match cli.command {
            Command::Snapshot {
                uri,
                key,
                output,
                ignore_columns,
                memory_limit,
                format,
                report,
                ..
            } => {
                assert_eq!(uri, "data.parquet");
                assert_eq!(normalize_keys(key).unwrap(), vec!["k1", "k2"]);
                assert_eq!(output, PathBuf::from("base.snap"));
                assert_eq!(ignore_columns, vec!["updated_at", "notes"]);
                assert_eq!(memory_limit, "32MiB");
                assert_eq!(format, OutputFormat::Json);
                assert_eq!(report, Some(PathBuf::from("snap.json")));
            }
            _ => panic!("expected Snapshot"),
        }

        let cli_keyless = Cli::try_parse_from([
            "lakediff",
            "snapshot",
            "ducklake:lake.sqlite@3",
            "--output",
            "dl.snap",
        ])
        .unwrap();
        match cli_keyless.command {
            Command::Snapshot { key, format, .. } => {
                assert!(key.is_empty());
                assert_eq!(format, OutputFormat::Term);
            }
            _ => panic!("expected Snapshot"),
        }
    }

    #[test]
    fn normalize_keys_rejects_empty_segments() {
        assert!(matches!(
            normalize_keys(vec![String::new()]),
            Err(LakeDiffError::InvalidContract(_))
        ));
        assert!(matches!(
            normalize_keys(vec!["id".to_owned(), " ".to_owned()]),
            Err(LakeDiffError::InvalidContract(_))
        ));
        assert_eq!(
            normalize_keys(vec![" id ".to_owned(), "k2".to_owned()]).unwrap(),
            vec!["id", "k2"]
        );
    }

    #[test]
    fn preserves_256mib_defaults_and_hidden_no_content_prune_flag() {
        use clap::CommandFactory;

        let diff_default =
            Cli::try_parse_from(["lakediff", "diff", "a.parquet", "b.parquet"]).unwrap();
        match diff_default.command {
            Command::Diff(args) => {
                assert_eq!(args.memory_limit, "256MiB");
                assert!(!args.no_content_prune);
            }
            _ => panic!("expected Diff"),
        }

        let diff_no_prune = Cli::try_parse_from([
            "lakediff",
            "diff",
            "a.parquet",
            "b.parquet",
            "--no-content-prune",
            "--memory-limit",
            "auto",
        ])
        .unwrap();
        match diff_no_prune.command {
            Command::Diff(args) => {
                assert_eq!(args.memory_limit, "auto");
                assert!(args.no_content_prune);
            }
            _ => panic!("expected Diff"),
        }

        let snap_default =
            Cli::try_parse_from(["lakediff", "snapshot", "a.parquet", "-o", "a.snap"]).unwrap();
        match snap_default.command {
            Command::Snapshot { memory_limit, .. } => assert_eq!(memory_limit, "256MiB"),
            _ => panic!("expected Snapshot"),
        }

        let check_default = Cli::try_parse_from(["lakediff", "check", "a.parquet"]).unwrap();
        match check_default.command {
            Command::Check { memory_limit, .. } => assert_eq!(memory_limit, "256MiB"),
            _ => panic!("expected Check"),
        }

        let mut cmd = Cli::command();
        let diff_sub = cmd.find_subcommand_mut("diff").unwrap();
        let help_text = diff_sub.render_help().to_string();
        assert!(!help_text.contains("no-content-prune"));
    }

    #[test]
    fn parses_diff_float_tolerance_and_write_diff_flags() {
        let cli_default =
            Cli::try_parse_from(["lakediff", "diff", "a.parquet", "b.parquet"]).unwrap();
        match cli_default.command {
            Command::Diff(args) => {
                assert_eq!(args.float_tol, None);
                assert_eq!(args.rel_tol, None);
                assert_eq!(args.write_diff, None);
            }
            _ => panic!("expected Diff"),
        }

        let cli_set = Cli::try_parse_from([
            "lakediff",
            "diff",
            "a.parquet",
            "b.parquet",
            "--float-tol",
            "1e-6",
            "--rel-tol",
            "0.001",
            "--write-diff",
            "out/diff.parquet",
        ])
        .unwrap();
        match cli_set.command {
            Command::Diff(args) => {
                assert_eq!(args.float_tol, Some(1e-6));
                assert_eq!(args.rel_tol, Some(0.001));
                assert_eq!(args.write_diff, Some(PathBuf::from("out/diff.parquet")));
            }
            _ => panic!("expected Diff"),
        }

        let cli_neg = Cli::try_parse_from([
            "lakediff",
            "diff",
            "a.parquet",
            "b.parquet",
            "--float-tol",
            "-0.5",
        ])
        .unwrap();
        match cli_neg.command {
            Command::Diff(args) => {
                assert_eq!(args.float_tol, Some(-0.5));
            }
            _ => panic!("expected Diff"),
        }
    }

    #[test]
    fn parses_suite_subcommand_with_defaults_and_overrides() {
        let cli_default = Cli::try_parse_from([
            "lakediff",
            "suite",
            "./left_dir",
            "./right_dir",
            "--config",
            "suite.toml",
        ])
        .unwrap();
        match cli_default.command {
            Command::Suite {
                left_dir,
                right_dir,
                config,
                memory_limit,
                strict,
                fail_fast,
                write_diff_dir,
                format,
                report,
                ..
            } => {
                assert_eq!(left_dir, "./left_dir");
                assert_eq!(right_dir, "./right_dir");
                assert_eq!(config, PathBuf::from("suite.toml"));
                assert_eq!(memory_limit, None);
                assert!(!strict);
                assert!(!fail_fast);
                assert_eq!(write_diff_dir, None);
                assert_eq!(format, OutputFormat::Term);
                assert_eq!(report, None);
            }
            _ => panic!("expected Suite"),
        }

        let cli_full = Cli::try_parse_from([
            "lakediff",
            "suite",
            "s3://left",
            "s3://right",
            "--config",
            "lakediff.toml",
            "--memory-limit",
            "256MiB",
            "--strict",
            "--fail-fast",
            "--write-diff-dir",
            "diffs",
            "--format",
            "json",
            "--report",
            "suite_report.json",
        ])
        .unwrap();
        match cli_full.command {
            Command::Suite {
                left_dir,
                right_dir,
                config,
                memory_limit,
                strict,
                fail_fast,
                write_diff_dir,
                format,
                report,
                ..
            } => {
                assert_eq!(left_dir, "s3://left");
                assert_eq!(right_dir, "s3://right");
                assert_eq!(config, PathBuf::from("lakediff.toml"));
                assert_eq!(memory_limit.as_deref(), Some("256MiB"));
                assert!(strict);
                assert!(fail_fast);
                assert_eq!(write_diff_dir, Some(PathBuf::from("diffs")));
                assert_eq!(format, OutputFormat::Json);
                assert_eq!(report, Some(PathBuf::from("suite_report.json")));
            }
            _ => panic!("expected Suite"),
        }
    }

    #[test]
    fn parses_v04_flags_and_subcommands() {
        let diff_cli = Cli::try_parse_from([
            "lakediff",
            "diff",
            "a.parquet",
            "b.parquet",
            "--select",
            "id,amount",
            "--expect",
            "expect.toml",
            "--shapley",
            "--format",
            "agent-brief",
        ])
        .unwrap();
        match diff_cli.command {
            Command::Diff(args) => {
                assert_eq!(args.select, vec!["id", "amount"]);
                assert_eq!(args.expect, Some(PathBuf::from("expect.toml")));
                assert!(args.shapley);
                assert_eq!(args.format, OutputFormat::AgentBrief);
            }
            _ => panic!("expected Diff"),
        }

        let snap_cli = Cli::try_parse_from([
            "lakediff",
            "snapshot",
            "a.parquet",
            "-o",
            "a.snap",
            "--select",
            "id,region",
        ])
        .unwrap();
        match snap_cli.command {
            Command::Snapshot { select, .. } => assert_eq!(select, vec!["id", "region"]),
            _ => panic!("expected Snapshot"),
        }

        let check_cli = Cli::try_parse_from([
            "lakediff",
            "check",
            "a.parquet",
            "--contract",
            "odcs.yaml",
            "--object",
            "orders",
        ])
        .unwrap();
        match check_cli.command {
            Command::Check { object, .. } => assert_eq!(object.as_deref(), Some("orders")),
            _ => panic!("expected Check"),
        }

        let init_cli = Cli::try_parse_from([
            "lakediff",
            "init",
            "./data",
            "-o",
            "lakediff.toml",
            "--contracts-dir",
            "contracts",
            "--format",
            "agent-brief",
        ])
        .unwrap();
        match init_cli.command {
            Command::Init {
                target_uri,
                output,
                contracts_dir,
                memory_limit,
                format,
                ..
            } => {
                assert_eq!(target_uri, "./data");
                assert_eq!(output, Some(PathBuf::from("lakediff.toml")));
                assert_eq!(contracts_dir, Some(PathBuf::from("contracts")));
                assert_eq!(memory_limit, "256MiB");
                assert_eq!(format, OutputFormat::AgentBrief);
            }
            _ => panic!("expected Init"),
        }

        let odcs_cli = Cli::try_parse_from([
            "lakediff",
            "import-odcs",
            "contract.yaml",
            "--object",
            "users",
            "-o",
            "contract.toml",
        ])
        .unwrap();
        match odcs_cli.command {
            Command::ImportOdcs {
                input,
                object,
                output,
            } => {
                assert_eq!(input, PathBuf::from("contract.yaml"));
                assert_eq!(object.as_deref(), Some("users"));
                assert_eq!(output, Some(PathBuf::from("contract.toml")));
            }
            _ => panic!("expected ImportOdcs"),
        }

        let mcp_cli = Cli::try_parse_from([
            "lakediff",
            "mcp",
            "--allow-root",
            "/tmp/lake",
            "--allow-remote",
            "--memory-limit",
            "512MiB",
        ])
        .unwrap();
        match mcp_cli.command {
            Command::Mcp {
                allow_root,
                allow_remote,
                memory_limit,
            } => {
                assert_eq!(allow_root, vec![PathBuf::from("/tmp/lake")]);
                assert!(allow_remote);
                assert_eq!(memory_limit, "512MiB");
            }
            _ => panic!("expected Mcp"),
        }
    }

    #[test]
    fn parses_v05_diff_and_check_flags() {
        let diff_cli = Cli::try_parse_from([
            "lakediff",
            "diff",
            "a.parquet",
            "b.parquet",
            "--keyless",
            "--vector-col",
            "emb:f32le,vec2",
            "--min-cosine",
            "0.95",
            "--norm-tol",
            "0.1",
            "--write-triage-pack",
            "triage.parquet",
            "--triage-limit",
            "50",
        ])
        .unwrap();
        match diff_cli.command {
            Command::Diff(args) => {
                assert!(args.key.is_empty());
                assert!(args.keyless);
                assert_eq!(args.vector_columns, vec!["emb:f32le", "vec2"]);
                assert_eq!(args.min_cosine, Some(0.95));
                assert_eq!(args.norm_tol, Some(0.1));
                assert_eq!(
                    args.write_triage_pack,
                    Some(PathBuf::from("triage.parquet"))
                );
                assert_eq!(args.triage_limit, 50);
            }
            _ => panic!("expected Diff"),
        }

        let neg_cli = Cli::try_parse_from([
            "lakediff",
            "diff",
            "a.parquet",
            "b.parquet",
            "--key",
            "id",
            "--min-cosine",
            "-0.5",
            "--norm-tol",
            "-0.1",
        ])
        .unwrap();
        match neg_cli.command {
            Command::Diff(args) => {
                assert_eq!(args.min_cosine, Some(-0.5));
                assert_eq!(args.norm_tol, Some(-0.1));
                assert_eq!(args.triage_limit, lakediff_engine::DEFAULT_TRIAGE_LIMIT);
            }
            _ => panic!("expected Diff"),
        }

        let check_cli = Cli::try_parse_from([
            "lakediff",
            "check",
            "a.parquet",
            "--baseline",
            "base.parquet",
            "--vector-col",
            "emb:f16le,vec2",
        ])
        .unwrap();
        match check_cli.command {
            Command::Check { vector_columns, .. } => {
                assert_eq!(vector_columns, vec!["emb:f16le", "vec2"]);
            }
            _ => panic!("expected Check"),
        }
    }

    #[test]
    fn parses_global_spill_dir_flag() {
        let cli = Cli::try_parse_from([
            "lakediff",
            "--spill-dir",
            "/tmp/lakediff-spill",
            "inspect",
            "a.parquet",
        ])
        .unwrap();
        assert_eq!(cli.spill_dir, Some(PathBuf::from("/tmp/lakediff-spill")));

        let after_sub = Cli::try_parse_from([
            "lakediff",
            "diff",
            "a.parquet",
            "b.parquet",
            "--key",
            "id",
            "--spill-dir",
            "/tmp/sub-spill",
        ])
        .unwrap();
        assert_eq!(after_sub.spill_dir, Some(PathBuf::from("/tmp/sub-spill")));
    }

    #[test]
    fn parses_v07_flags_and_hash_subcommand() {
        let diff = Cli::try_parse_from([
            "lakediff",
            "diff",
            "--left-file",
            "a.parquet",
            "--left-file",
            "b.parquet",
            "--right-file",
            "c.parquet",
            "--key",
            "id",
            "--write-dirty-keys",
            "dk.ndjson",
            "--duplicate-sample-limit",
            "3",
        ])
        .unwrap();
        match diff.command {
            Command::Diff(args) => {
                assert!(args.left_uri.is_none() && args.right_uri.is_none());
                assert_eq!(args.left_files, vec!["a.parquet", "b.parquet"]);
                assert_eq!(args.right_files, vec!["c.parquet"]);
                assert_eq!(args.write_dirty_keys, Some(PathBuf::from("dk.ndjson")));
                assert_eq!(args.duplicate_sample_limit, 3);
            }
            _ => panic!("expected Diff"),
        }
        let default_diff = Cli::try_parse_from(["lakediff", "diff", "a", "b"]).unwrap();
        match default_diff.command {
            Command::Diff(args) => {
                assert_eq!(args.duplicate_sample_limit, 10);
                assert!(args.write_dirty_keys.is_none());
            }
            _ => panic!("expected Diff"),
        }

        let check = Cli::try_parse_from([
            "lakediff",
            "check",
            "--file",
            "a.parquet",
            "--as-of",
            "2026-12-06T00:00:00Z",
        ])
        .unwrap();
        match check.command {
            Command::Check {
                uri, files, as_of, ..
            } => {
                assert!(uri.is_none());
                assert_eq!(files, vec!["a.parquet"]);
                assert_eq!(as_of.as_deref(), Some("2026-12-06T00:00:00Z"));
            }
            _ => panic!("expected Check"),
        }

        let suite = Cli::try_parse_from([
            "lakediff",
            "suite",
            "l",
            "r",
            "--config",
            "s.toml",
            "--jobs",
            "auto",
            "--per-table-memory-limit",
            "64MiB",
            "--write-dirty-keys-dir",
            "dk",
            "--dirty-keys-format",
            "ndjson",
            "--as-of",
            "2026-12-06T00:00:00Z",
        ])
        .unwrap();
        match suite.command {
            Command::Suite {
                jobs,
                per_table_memory_limit,
                write_dirty_keys_dir,
                dirty_keys_format,
                as_of,
                ..
            } => {
                assert_eq!(jobs, "auto");
                assert_eq!(per_table_memory_limit.as_deref(), Some("64MiB"));
                assert_eq!(write_dirty_keys_dir, Some(PathBuf::from("dk")));
                assert_eq!(dirty_keys_format, CliDirtyKeysFormat::Ndjson);
                assert!(as_of.is_some());
            }
            _ => panic!("expected Suite"),
        }
        let suite_default =
            Cli::try_parse_from(["lakediff", "suite", "l", "r", "--config", "s.toml"]).unwrap();
        match suite_default.command {
            Command::Suite {
                jobs,
                dirty_keys_format,
                ..
            } => {
                assert_eq!(jobs, "1");
                assert_eq!(dirty_keys_format, CliDirtyKeysFormat::Parquet);
            }
            _ => panic!("expected Suite"),
        }

        let hash = Cli::try_parse_from([
            "lakediff",
            "hash",
            "@files.txt",
            "--ignore-columns",
            "a,b",
            "--select",
            "c",
            "--format",
            "json",
        ])
        .unwrap();
        match hash.command {
            Command::Hash {
                uri,
                ignore_columns,
                select,
                memory_limit,
                format,
                ..
            } => {
                assert_eq!(uri.as_deref(), Some("@files.txt"));
                assert_eq!(ignore_columns, vec!["a", "b"]);
                assert_eq!(select, vec!["c"]);
                assert_eq!(memory_limit, "256MiB");
                assert_eq!(format, OutputFormat::Json);
            }
            _ => panic!("expected Hash"),
        }
    }
}
