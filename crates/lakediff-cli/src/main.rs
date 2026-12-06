#![allow(clippy::print_stdout)]

mod cli;
mod mcp;
mod report;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use lakediff_core::contract::Contract;
use lakediff_core::drift::DriftStatus;
use lakediff_core::expect::DiffExpectation;
use lakediff_core::schema::SchemaCompat;
use lakediff_core::temporal::AsOf;
use lakediff_core::vector_drift::VectorSpec;
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_engine::report::{CheckReport, DiffReport, ExitOutcome, MaxDiffThreshold};
use lakediff_engine::{
    BaselineInput, CheckOptions, DiffOptions, InitOptions, MetaDiffOptions, SnapshotOptions,
    SuiteConfig, SuiteRunOptions, run_suite,
};
use lakediff_source::{
    LakeSource, SourceUri, StatsStatus, open_source, open_source_files, open_source_spec,
    parse_delta_uri, resolve_snapshot_shorthand,
};

use crate::cli::{
    Cli, CliAttributionMode, CliOnDupPolicy, CliSchemaMode, Command, DiffCliArgs, OutputFormat,
    is_local_json_profile, normalize_keys, parse_renames,
};
use crate::report::ReportPayload;

fn main() -> ExitCode {
    let cli = Cli::parse();
    lakediff_core::spill::set_global_spill_dir(cli.spill_dir.clone());
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("error: failed to initialize async runtime: {err}");
            return ExitCode::from(2);
        }
    };
    match runtime.block_on(run(cli)) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(2)
        }
    }
}

/// Local files and directories a command reads (`@list` files and their entries included).
fn command_inputs(cmd: &Command) -> Vec<PathBuf> {
    let (uris, mut paths): (Vec<&String>, Vec<PathBuf>) = match cmd {
        Command::Inspect { uri, .. }
        | Command::Snapshot { uri, .. }
        | Command::Init {
            target_uri: uri, ..
        } => (vec![uri], Vec::new()),
        Command::Diff(a) => (
            a.left_uri
                .iter()
                .chain(&a.right_uri)
                .chain(&a.left_files)
                .chain(&a.right_files)
                .collect(),
            a.against.iter().cloned().collect(),
        ),
        Command::Check {
            uri,
            files,
            baseline,
            contract,
            ..
        } => (
            uri.iter().chain(files).chain(baseline).collect(),
            contract.iter().cloned().collect(),
        ),
        Command::Hash { uri, files, .. } => (uri.iter().chain(files).collect(), Vec::new()),
        Command::Suite {
            left_dir,
            right_dir,
            config,
            ..
        } => (vec![left_dir, right_dir], vec![config.clone()]),
        Command::ImportOdcs { input, .. } => (Vec::new(), vec![input.clone()]),
        Command::Mcp { .. } => (Vec::new(), Vec::new()),
    };
    for uri in uris {
        let uri = uri.trim();
        if let Some(list) = uri.strip_prefix('@') {
            let list = PathBuf::from(list);
            if let Ok(entries) = lakediff_source::read_file_list(&list) {
                paths.extend(entries.iter().map(PathBuf::from));
            }
            paths.push(list);
        } else if let Ok(SourceUri::LocalPath(p)) = SourceUri::parse(uri) {
            paths.push(p);
        }
    }
    paths
}

/// Report-style files a command writes itself (dataset exports are checked by the engine).
fn command_text_outputs(cmd: &Command) -> Vec<&std::path::Path> {
    let (report, extra) = match cmd {
        Command::Inspect { report, .. }
        | Command::Snapshot { report, .. }
        | Command::Check { report, .. }
        | Command::Suite { report, .. }
        | Command::Hash { report, .. } => (report.as_deref(), None),
        Command::Diff(a) => (a.report.as_deref(), None),
        Command::Init { report, output, .. } => (report.as_deref(), output.as_deref()),
        Command::ImportOdcs { output, .. } => (None, output.as_deref()),
        Command::Mcp { .. } => (None, None),
    };
    report.into_iter().chain(extra).collect()
}

async fn run(cli: Cli) -> Result<u8> {
    let inputs = command_inputs(&cli.command);
    for out in command_text_outputs(&cli.command) {
        lakediff_core::output::ensure_not_an_input_file(out, &inputs)?;
    }
    let (payload, strict, format, report_path) = match cli.command {
        Command::Inspect {
            uri,
            format,
            report,
        } => {
            let source = open_source(&uri).await?;
            let inspect_report = lakediff_engine::inspect(source.as_ref()).await?;
            (
                ReportPayload::Inspect(inspect_report),
                false,
                format,
                report,
            )
        }
        Command::Diff(args) => {
            let DiffCliArgs {
                left_uri,
                right_uri,
                left_files,
                right_files,
                write_dirty_keys,
                duplicate_sample_limit,
                against,
                key,
                meta_only,
                schema_mode,
                ignore_columns,
                select,
                renames,
                coerce_naive_utc,
                strict,
                memory_limit,
                no_content_prune,
                max_diff,
                expect,
                shapley,
                on_dup,
                sample,
                attribution_samples,
                attribution,
                float_tol,
                rel_tol,
                write_diff,
                keyless,
                vector_columns,
                min_cosine,
                norm_tol,
                write_triage_pack,
                triage_limit,
                format,
                report,
            } = *args;
            let payload = run_diff(DiffArgs {
                left_uri,
                right_uri,
                left_files,
                right_files,
                write_dirty_keys,
                duplicate_sample_limit,
                against,
                key,
                meta_only,
                schema_mode,
                ignore_columns,
                select,
                renames,
                coerce_naive_utc,
                strict,
                memory_limit,
                no_content_prune,
                max_diff,
                expect,
                shapley: shapley || format == OutputFormat::AgentBrief,
                on_dup,
                sample,
                attribution_samples,
                attribution,
                float_tol,
                rel_tol,
                write_diff,
                keyless,
                vector_columns,
                min_cosine,
                norm_tol,
                write_triage_pack,
                triage_limit,
            })
            .await?;
            (payload, strict, format, report)
        }
        Command::Snapshot {
            uri,
            key,
            output,
            ignore_columns,
            select,
            memory_limit,
            format,
            report,
        } => {
            let resolved = MemoryBudget::resolve_memory_limit_with_source(&memory_limit)?;
            let budget = Arc::new(MemoryBudget::new(resolved.bytes));
            let key = normalize_keys(key)?;
            let source = open_source_spec(&uri).await?;
            let effective_ignore = if select.is_empty() {
                ignore_columns
            } else {
                let meta = source.snapshot_meta().await?;
                let all_columns: Vec<String> = meta
                    .schema_fields
                    .iter()
                    .map(|(name, _)| name.clone())
                    .collect();
                lakediff_engine::tier0_meta::resolve_effective_ignore_columns(
                    &all_columns,
                    &select,
                    &ignore_columns,
                    &key,
                    &std::collections::BTreeMap::new(),
                )?
            };
            let mut opts = SnapshotOptions::new(output, budget);
            opts.key_columns = key;
            opts.ignore_columns = effective_ignore;
            let mut snap_report = lakediff_engine::write_snapshot(source.as_ref(), &opts).await?;
            snap_report.memory_limit_resolved_bytes = resolved.bytes;
            snap_report.memory_limit_source = resolved.source.as_str().to_owned();
            (ReportPayload::Snapshot(snap_report), false, format, report)
        }
        Command::Check {
            uri,
            files,
            as_of,
            contract,
            object,
            baseline,
            save_profile,
            strict,
            memory_limit,
            vector_columns,
            format,
            report,
        } => {
            let resolved = MemoryBudget::resolve_memory_limit_with_source(&memory_limit)?;
            let budget = Arc::new(MemoryBudget::new(resolved.bytes));
            let vector_columns = parse_vector_columns(&vector_columns)?;
            let as_of = as_of.as_deref().map(AsOf::parse).transpose()?;
            let source = open_dataset(uri.as_deref(), &files, "check", "<URI>", "--file").await?;
            let baseline_input = match baseline {
                Some(b) if is_local_json_profile(&b) => {
                    Some(BaselineInput::ProfileFile(PathBuf::from(b)))
                }
                Some(b) => Some(BaselineInput::Source(open_source(&b).await?)),
                None => None,
            };
            let opts = CheckOptions {
                as_of,
                precomputed_duplicates: None,
                contract_path: contract,
                contract_object: object,
                baseline: baseline_input,
                save_profile,
                budget,
                vector_columns,
            };
            let mut check_report = lakediff_engine::check(source.as_ref(), &opts).await?;
            check_report.memory_limit_resolved_bytes = resolved.bytes;
            check_report.memory_limit_source = resolved.source.as_str().to_owned();
            (ReportPayload::Check(check_report), strict, format, report)
        }
        Command::Suite {
            left_dir,
            right_dir,
            config,
            memory_limit,
            strict,
            fail_fast,
            write_diff_dir,
            write_dirty_keys_dir,
            dirty_keys_format,
            jobs,
            per_table_memory_limit,
            as_of,
            format,
            report,
        } => {
            let suite_config = SuiteConfig::from_file(&config)?;
            let jobs = parse_jobs(&jobs)?;
            let per_table_memory_limit = per_table_memory_limit
                .as_deref()
                .map(|raw| MemoryBudget::resolve_memory_limit_with_source(raw).map(|r| r.bytes))
                .transpose()?;
            let as_of = as_of.as_deref().map(AsOf::parse).transpose()?;
            let effective_limit = memory_limit
                .as_deref()
                .or(suite_config.defaults.memory_limit.as_deref())
                .unwrap_or("256MiB");
            let resolved = MemoryBudget::resolve_memory_limit_with_source(effective_limit)?;
            let budget = Arc::new(MemoryBudget::new(resolved.bytes));
            let suite_opts = SuiteRunOptions {
                config_path: config,
                memory_limit_override: memory_limit,
                strict_override: strict,
                fail_fast,
                write_diff_dir,
                budget,
                resolved_limit_bytes: resolved.bytes,
                resolved_limit_source: resolved.source.as_str().to_owned(),
                write_dirty_keys_dir,
                dirty_keys_format: dirty_keys_format.into(),
                jobs,
                per_table_memory_limit,
                as_of,
            };
            let effective_strict = strict || suite_config.defaults.strict.unwrap_or(false);
            let suite_report = run_suite(&left_dir, &right_dir, &suite_config, &suite_opts).await?;
            (
                ReportPayload::Suite(Box::new(suite_report)),
                effective_strict,
                format,
                report,
            )
        }
        Command::Hash {
            uri,
            files,
            ignore_columns,
            select,
            memory_limit,
            format,
            report,
        } => {
            let resolved = MemoryBudget::resolve_memory_limit_with_source(&memory_limit)?;
            let budget = Arc::new(MemoryBudget::new(resolved.bytes));
            let source = open_dataset(uri.as_deref(), &files, "hash", "<URI>", "--file").await?;
            let opts = lakediff_engine::multiset_hash::HashOptions {
                budget,
                ignore_columns,
                select_columns: select,
            };
            let mut hash_report =
                lakediff_engine::multiset_hash::hash_dataset(source.as_ref(), &opts).await?;
            hash_report.memory_limit_resolved_bytes = resolved.bytes;
            hash_report.memory_limit_source = resolved.source.as_str().to_owned();
            (
                ReportPayload::Hash(Box::new(hash_report)),
                false,
                format,
                report,
            )
        }
        Command::Init {
            target_uri,
            output,
            contracts_dir,
            memory_limit,
            format,
            report,
        } => {
            let resolved = MemoryBudget::resolve_memory_limit_with_source(&memory_limit)?;
            let budget = Arc::new(MemoryBudget::new(resolved.bytes));
            let opts = InitOptions {
                output_path: output,
                contracts_dir,
                budget,
            };
            let init_report = lakediff_engine::init(&target_uri, &opts).await?;
            (
                ReportPayload::Init(Box::new(init_report)),
                false,
                format,
                report,
            )
        }
        Command::ImportOdcs {
            input,
            object,
            output,
        } => {
            let (contract, diagnostics) =
                Contract::from_file_with_object(&input, object.as_deref())?;
            for diag in &diagnostics {
                eprintln!("warning: [{}] {}", diag.path, diag.message);
            }
            let rendered = toml::to_string_pretty(&contract).map_err(|err| {
                LakeDiffError::External(format!("failed to serialize TOML contract: {err}"))
            })?;
            if let Some(out_path) = output {
                std::fs::write(out_path, rendered)?;
            } else {
                println!("{rendered}");
            }
            return Ok(0);
        }
        Command::Mcp {
            allow_root,
            allow_remote,
            memory_limit,
        } => {
            // Containment is never off: without --allow-root the server is confined to the
            // directory it was started in.
            let allow_roots = if allow_root.is_empty() {
                vec![std::env::current_dir()?]
            } else {
                allow_root
            };
            return mcp::run_stdio(&mcp::McpServerConfig {
                allow_roots,
                allow_remote,
                memory_limit,
            });
        }
    };

    emit_report(&payload, format, report_path.as_deref())?;
    Ok(determine_exit_code(&payload, strict))
}

struct DiffArgs {
    left_uri: Option<String>,
    right_uri: Option<String>,
    left_files: Vec<String>,
    right_files: Vec<String>,
    write_dirty_keys: Option<PathBuf>,
    duplicate_sample_limit: usize,
    against: Option<PathBuf>,
    key: Vec<String>,
    meta_only: bool,
    schema_mode: CliSchemaMode,
    ignore_columns: Vec<String>,
    select: Vec<String>,
    renames: Vec<String>,
    coerce_naive_utc: bool,
    strict: bool,
    memory_limit: String,
    no_content_prune: bool,
    max_diff: Option<String>,
    expect: Option<PathBuf>,
    shapley: bool,
    on_dup: CliOnDupPolicy,
    sample: usize,
    attribution_samples: usize,
    attribution: Option<CliAttributionMode>,
    float_tol: Option<f64>,
    rel_tol: Option<f64>,
    write_diff: Option<PathBuf>,
    keyless: bool,
    vector_columns: Vec<String>,
    min_cosine: Option<f64>,
    norm_tol: Option<f64>,
    write_triage_pack: Option<PathBuf>,
    triage_limit: usize,
}

/// Parse `--jobs <N|auto>` (`auto` = available CPU parallelism).
fn parse_jobs(raw: &str) -> Result<usize> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get));
    }
    match trimmed.parse::<usize>() {
        Ok(n) if n >= 1 => Ok(n),
        _ => Err(LakeDiffError::InvalidContract(format!(
            "invalid --jobs `{raw}`: expected an integer >= 1 or `auto`"
        ))),
    }
}

/// Open one dataset from either a positional URI (`@list.txt` = explicit file list) or a
/// repeated explicit-file flag; exactly one of the two must be given.
async fn open_dataset(
    uri: Option<&str>,
    files: &[String],
    command: &str,
    positional: &str,
    flag: &str,
) -> Result<Box<dyn LakeSource>> {
    match (uri, files.is_empty()) {
        (Some(u), true) => open_source_spec(u).await,
        (None, false) => open_source_files(format!("{} files", files.len()), files).await,
        (Some(_), false) => Err(LakeDiffError::InvalidContract(format!(
            "{command}: pass either {positional} or {flag}, not both"
        ))),
        (None, true) => Err(LakeDiffError::InvalidContract(format!(
            "{command} requires {positional} or {flag} <PATH>"
        ))),
    }
}

/// `@x` as a right URI is DuckLake/Delta snapshot shorthand when the left side is versioned,
/// otherwise an explicit file list.
fn resolve_right_spec(left: &str, right: &str) -> Result<String> {
    let trimmed = right.trim();
    if trimmed.starts_with('@') {
        let versioned = parse_delta_uri(left).ok().flatten().is_some()
            || matches!(SourceUri::parse(left), Ok(SourceUri::DuckLake { .. }));
        if !versioned {
            return Ok(trimmed.to_owned());
        }
    }
    resolve_snapshot_shorthand(left, trimmed)
}

fn parse_vector_columns(raw: &[String]) -> Result<Vec<VectorSpec>> {
    raw.iter().map(|entry| VectorSpec::parse(entry)).collect()
}

async fn run_diff(args: DiffArgs) -> Result<ReportPayload> {
    let resolved = MemoryBudget::resolve_memory_limit_with_source(&args.memory_limit)?;
    let budget = Arc::new(MemoryBudget::new(resolved.bytes));
    let key = normalize_keys(args.key.clone())?;
    let renames = parse_renames(&args.renames)?;
    let vector_columns = parse_vector_columns(&args.vector_columns)?;
    let max_diff = args
        .max_diff
        .as_deref()
        .map(MaxDiffThreshold::parse)
        .transpose()?;

    if args.write_dirty_keys.is_some() && (args.keyless || args.meta_only) {
        return Err(LakeDiffError::InvalidContract(format!(
            "--write-dirty-keys requires a keyed row-level diff and cannot be combined with {}",
            if args.keyless {
                "--keyless"
            } else {
                "--meta-only"
            }
        )));
    }

    if args.meta_only {
        if args.expect.is_some() {
            return Err(LakeDiffError::Unsupported(
                "--expect is not supported with --meta-only".to_owned(),
            ));
        }
        if args.against.is_some() {
            return Err(LakeDiffError::Unsupported(
                "--against snapshot comparison is not supported with --meta-only; pass <right_uri>"
                    .to_owned(),
            ));
        }
        let (left_src, right_src) = open_diff_pair(&args).await?;
        let opts = MetaDiffOptions {
            schema_mode: args.schema_mode.into(),
            ignore_columns: args.ignore_columns,
            select_columns: args.select,
            renames,
            coerce_naive_utc: args.coerce_naive_utc,
        };
        let diff_report =
            lakediff_engine::meta_diff(left_src.as_ref(), right_src.as_ref(), &opts).await?;
        return Ok(ReportPayload::MetaDiff(diff_report));
    }

    let expect = args
        .expect
        .as_deref()
        .map(DiffExpectation::from_file)
        .transpose()?;

    let mut opts = DiffOptions::with_budget(budget);
    opts.key_columns = key;
    opts.schema_mode = args.schema_mode.into();
    opts.ignore_columns = args.ignore_columns.clone();
    opts.select_columns = args.select.clone();
    opts.renames = renames;
    opts.coerce_naive_utc = args.coerce_naive_utc;
    opts.strict = args.strict;
    opts.max_diff = max_diff;
    opts.expect = expect;
    opts.shapley = args.shapley;
    opts.on_dup = args.on_dup.into();
    opts.sample_limit = args.sample;
    opts.attribution_samples = args.attribution_samples;
    opts.attribution_exact = matches!(args.attribution, Some(CliAttributionMode::Exact));
    opts.float_abs_tol = args.float_tol;
    opts.float_rel_tol = args.rel_tol;
    opts.write_diff = args.write_diff.clone();
    opts.write_dirty_keys = args.write_dirty_keys.clone();
    opts.duplicate_sample_limit = args.duplicate_sample_limit;
    opts.disable_content_pruning = args.no_content_prune;
    opts.keyless = args.keyless;
    opts.vector_columns = vector_columns;
    opts.min_cosine = args.min_cosine;
    opts.norm_tol = args.norm_tol;
    opts.write_triage_pack = args.write_triage_pack.clone();
    opts.triage_limit = args.triage_limit;

    let mut diff_report = if let Some(snap_path) = args.against.clone() {
        if args.right_uri.is_some() {
            return Err(LakeDiffError::InvalidContract(
                "cannot specify both <right_uri> and --against".to_owned(),
            ));
        }
        if !args.left_files.is_empty() {
            return Err(LakeDiffError::InvalidContract(
                "--left-file is not used with --against; pass the target dataset as <left_uri> or --right-file".to_owned(),
            ));
        }
        // In `--against` mode, positional <left_uri> (or --right-file) is the target dataset.
        let right_src = open_dataset(
            args.left_uri.as_deref(),
            &args.right_files,
            "diff --against",
            "<left_uri>",
            "--right-file",
        )
        .await?;
        opts.against_snap = Some(snap_path);
        lakediff_engine::tier2_diff(None, right_src.as_ref(), &opts).await?
    } else {
        let (left_src, right_src) = open_diff_pair(&args).await?;
        lakediff_engine::tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &opts).await?
    };
    diff_report.memory_limit_resolved_bytes = resolved.bytes;
    diff_report.memory_limit_source = resolved.source.as_str().to_owned();
    Ok(ReportPayload::Diff(Box::new(diff_report)))
}

/// Open the left/right datasets of a two-sided diff from URIs, `@lists`, or explicit files.
async fn open_diff_pair(args: &DiffArgs) -> Result<(Box<dyn LakeSource>, Box<dyn LakeSource>)> {
    let right_spec = match (&args.left_uri, &args.right_uri) {
        (Some(l), Some(r)) => Some(resolve_right_spec(l, r)?),
        (None, Some(r)) => Some(r.trim().to_owned()),
        (_, None) => None,
    };
    if args.left_uri.is_none() && args.left_files.is_empty() {
        return Err(LakeDiffError::InvalidContract(
            "diff requires <left_uri> or --left-file <PATH>".to_owned(),
        ));
    }
    if right_spec.is_none() && args.right_files.is_empty() {
        return Err(LakeDiffError::InvalidContract(
            "diff requires <right_uri> or --against <file.snap>".to_owned(),
        ));
    }
    let (left_res, right_res) = tokio::join!(
        open_dataset(
            args.left_uri.as_deref(),
            &args.left_files,
            "diff",
            "<left_uri>",
            "--left-file"
        ),
        open_dataset(
            right_spec.as_deref(),
            &args.right_files,
            "diff",
            "<right_uri>",
            "--right-file"
        ),
    );
    Ok((left_res?, right_res?))
}

fn emit_report(
    payload: &ReportPayload,
    format: OutputFormat,
    report_path: Option<&std::path::Path>,
) -> Result<()> {
    let rendered = report::render(payload, format)?;
    if let Some(path) = report_path {
        let (staged, mut file) = lakediff_core::output::StagedFile::create(path)?;
        std::io::Write::write_all(&mut file, rendered.as_bytes())?;
        drop(file);
        staged.commit()?;
    } else {
        println!("{rendered}");
    }
    Ok(())
}

pub(crate) fn determine_exit_code(payload: &ReportPayload, strict: bool) -> u8 {
    if payload.outcome() == ExitOutcome::Error {
        return 2;
    }

    if strict && has_strict_uncertainty(payload) {
        return 2;
    }

    match payload.outcome() {
        ExitOutcome::Clean => 0,
        ExitOutcome::Finding => 1,
        ExitOutcome::Error => 2,
    }
}

fn has_strict_uncertainty(payload: &ReportPayload) -> bool {
    let finding_triggered = payload.findings().iter().any(|f| {
        let id = f.rule_id.to_ascii_lowercase();
        id.contains("unknown")
            || id.contains("lossy_numeric")
            || id.contains("nan_contaminated")
            || id.contains("timezone_mismatch")
            || id == "odcs_unsupported"
    });
    if finding_triggered {
        return true;
    }

    match payload {
        ReportPayload::Inspect(r) => r.columns.iter().any(|c| {
            matches!(
                c.stats_status,
                StatsStatus::Unknown | StatsStatus::NanContaminated
            )
        }),
        ReportPayload::MetaDiff(r) => {
            r.schema_diff.changed.iter().any(|c| {
                matches!(
                    c.compat,
                    SchemaCompat::LossyNumeric | SchemaCompat::TimezoneMismatch
                )
            }) || r.column_stats.iter().any(|c| {
                matches!(
                    c.left_status,
                    StatsStatus::Unknown | StatsStatus::NanContaminated
                ) || matches!(
                    c.right_status,
                    StatsStatus::Unknown | StatsStatus::NanContaminated
                )
            })
        }
        ReportPayload::Diff(r) => diff_has_strict_uncertainty(r),
        ReportPayload::Check(r) => check_has_strict_uncertainty(r),
        ReportPayload::Snapshot(_) | ReportPayload::Init(_) | ReportPayload::Hash(_) => false,
        ReportPayload::Suite(r) => r.tables.iter().any(|t| {
            t.diff_report
                .as_deref()
                .is_some_and(diff_has_strict_uncertainty)
                || t.check_report
                    .as_deref()
                    .is_some_and(check_has_strict_uncertainty)
        }),
    }
}

fn diff_has_strict_uncertainty(r: &DiffReport) -> bool {
    r.schema_diff.changed.iter().any(|c| {
        matches!(
            c.compat,
            SchemaCompat::LossyNumeric | SchemaCompat::TimezoneMismatch
        )
    })
}

fn check_has_strict_uncertainty(r: &CheckReport) -> bool {
    r.findings.iter().any(|f| f.rule_id == "odcs_unsupported")
        || r.drift.values().any(|d| {
            d.status == DriftStatus::Unknown
                || d.numeric
                    .as_ref()
                    .is_some_and(|n| n.status == DriftStatus::Unknown)
        })
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::collections::BTreeMap;

    use lakediff_core::schema::{SchemaDiff, SchemaMode};
    use lakediff_engine::report::{
        AttributionMode, CheckReport, ColumnDriftReport, ColumnStatsDiff, DiffReport,
        InspectReport, MetaDiffReport, SnapshotReport,
    };

    use super::*;

    fn empty_inspect(outcome: ExitOutcome) -> InspectReport {
        InspectReport {
            uri: "test.parquet".to_owned(),
            total_files: 1,
            total_rows: 10,
            total_bytes: 100,
            total_row_groups: 1,
            max_estimated_page_bytes: 0,
            max_estimated_page_column: None,
            file_kv_metadata: BTreeMap::new(),
            columns: vec![],
            findings: vec![],
            outcome,
        }
    }

    #[test]
    fn exit_codes_map_clean_finding_and_error() {
        assert_eq!(
            determine_exit_code(
                &ReportPayload::Inspect(empty_inspect(ExitOutcome::Clean)),
                false
            ),
            0
        );
        assert_eq!(
            determine_exit_code(
                &ReportPayload::Inspect(empty_inspect(ExitOutcome::Finding)),
                false
            ),
            1
        );
        assert_eq!(
            determine_exit_code(
                &ReportPayload::Inspect(empty_inspect(ExitOutcome::Error)),
                false
            ),
            2
        );
    }

    #[test]
    fn strict_mode_promotes_unknown_nan_and_lossy_numeric_to_exit_2() {
        let meta_lossy = MetaDiffReport {
            left_uri: "a.parquet".to_owned(),
            right_uri: "b.parquet".to_owned(),
            schema_mode: lakediff_core::schema::SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 10,
            right_rows: 10,
            left_bytes: 100,
            right_bytes: 100,
            schema_diff: SchemaDiff {
                added: vec![],
                removed: vec![],
                changed: vec![lakediff_core::schema::ColumnTypeChange {
                    name: "amount".to_owned(),
                    left_type: "Decimal128(18, 2)".to_owned(),
                    right_type: "Float64".to_owned(),
                    compat: SchemaCompat::LossyNumeric,
                }],
                shared_columns: vec!["amount".to_owned()],
            },
            metadata_diff: Vec::new(),
            column_stats: vec![ColumnStatsDiff {
                name: "amount".to_owned(),
                left_status: StatsStatus::Exact,
                right_status: StatsStatus::NanContaminated,
                left_min: Some("1".to_owned()),
                left_max: Some("10".to_owned()),
                right_min: None,
                right_max: None,
                left_null_count: Some(0),
                right_null_count: Some(0),
                bounds_disjoint: None,
            }],
            findings: vec![],
            outcome: ExitOutcome::Finding,
        };
        let payload = ReportPayload::MetaDiff(meta_lossy);
        assert_eq!(determine_exit_code(&payload, false), 1);
        assert_eq!(determine_exit_code(&payload, true), 2);

        let mut drift = BTreeMap::new();
        drift.insert(
            "x".to_owned(),
            ColumnDriftReport {
                column: "x".to_owned(),
                status: DriftStatus::Unknown,
                numeric: None,
                baseline_ndv: None,
                current_ndv: None,
                ndv_change_pct: None,
                reason: Some("insufficient samples".to_owned()),
            },
        );
        let check_unknown = CheckReport {
            uri: "x.parquet".to_owned(),
            baseline_uri: None,
            contract_path: None,
            total_rows: 5,
            total_files: 1,
            unique_spill_triggered: false,
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            rules: vec![],
            drift,
            vector_drift: vec![],
            stitching_drift: vec![],
            findings: vec![],
            outcome: ExitOutcome::Clean,
        };
        let check_payload = ReportPayload::Check(check_unknown);
        assert_eq!(determine_exit_code(&check_payload, false), 0);
        assert_eq!(determine_exit_code(&check_payload, true), 2);
    }

    #[test]
    fn strict_mode_promotes_timezone_mismatch_for_meta_diff_and_diff_and_snapshot_is_0() {
        let tz_change = lakediff_core::schema::ColumnTypeChange {
            name: "ts".to_owned(),
            left_type: "Timestamp(Microsecond, None)".to_owned(),
            right_type: "Timestamp(Microsecond, Some(\"UTC\"))".to_owned(),
            compat: SchemaCompat::TimezoneMismatch,
        };

        let meta_tz = MetaDiffReport {
            left_uri: "a.parquet".to_owned(),
            right_uri: "b.parquet".to_owned(),
            schema_mode: SchemaMode::Evolve,
            left_files: 1,
            right_files: 1,
            left_rows: 10,
            right_rows: 10,
            left_bytes: 100,
            right_bytes: 100,
            schema_diff: SchemaDiff {
                added: vec![],
                removed: vec![],
                changed: vec![tz_change.clone()],
                shared_columns: vec!["ts".to_owned()],
            },
            metadata_diff: Vec::new(),
            column_stats: vec![],
            findings: vec![],
            outcome: ExitOutcome::Finding,
        };
        let meta_payload = ReportPayload::MetaDiff(meta_tz);
        assert_eq!(determine_exit_code(&meta_payload, false), 1);
        assert_eq!(determine_exit_code(&meta_payload, true), 2);

        let diff_tz = DiffReport {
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
            schema_diff: SchemaDiff {
                added: vec![],
                removed: vec![],
                changed: vec![tz_change],
                shared_columns: vec!["id".to_owned(), "ts".to_owned()],
            },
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
        let diff_payload = ReportPayload::Diff(Box::new(diff_tz));
        assert_eq!(determine_exit_code(&diff_payload, false), 0);
        assert_eq!(determine_exit_code(&diff_payload, true), 2);

        let snap = SnapshotReport {
            output_path: "base.snap".to_owned(),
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
        let snap_payload = ReportPayload::Snapshot(snap);
        assert_eq!(determine_exit_code(&snap_payload, false), 0);
        assert_eq!(determine_exit_code(&snap_payload, true), 0);
    }

    #[tokio::test]
    async fn run_diff_validates_against_and_key_contracts() {
        let both_cli = Cli::try_parse_from([
            "lakediff",
            "diff",
            "left.parquet",
            "right.parquet",
            "--against",
            "base.snap",
        ])
        .unwrap();
        assert!(matches!(
            run(both_cli).await,
            Err(LakeDiffError::InvalidContract(_))
        ));

        let neither_cli = Cli::try_parse_from(["lakediff", "diff", "left.parquet"]).unwrap();
        assert!(matches!(
            run(neither_cli).await,
            Err(LakeDiffError::InvalidContract(_))
        ));

        let meta_against_cli = Cli::try_parse_from([
            "lakediff",
            "diff",
            "left.parquet",
            "--meta-only",
            "--against",
            "base.snap",
        ])
        .unwrap();
        assert!(matches!(
            run(meta_against_cli).await,
            Err(LakeDiffError::Unsupported(_))
        ));

        let empty_key_cli = Cli::try_parse_from([
            "lakediff",
            "diff",
            "left.parquet",
            "right.parquet",
            "--key",
            "",
        ])
        .unwrap();
        assert!(matches!(
            run(empty_key_cli).await,
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[tokio::test]
    async fn run_diff_tolerance_write_diff_and_suite_respect_memory_defaults() {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../lakediff-engine/tests/fixtures/golden_v1_input.parquet");
        let unique = format!(
            "lakediff_cli_wave_c_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let tmp_dir = std::env::temp_dir().join(unique);
        let left_dir = tmp_dir.join("left");
        let right_dir = tmp_dir.join("right");
        let diff_dir = tmp_dir.join("diffs");
        std::fs::create_dir_all(&left_dir).unwrap();
        std::fs::create_dir_all(&right_dir).unwrap();
        std::fs::copy(&fixture, left_dir.join("tbl.parquet")).unwrap();
        std::fs::copy(&fixture, right_dir.join("tbl.parquet")).unwrap();

        let single_diff_out = tmp_dir.join("single_diff.parquet");
        let single_report_out = tmp_dir.join("single_report.json");
        let diff_cli = Cli::try_parse_from([
            "lakediff",
            "diff",
            left_dir.join("tbl.parquet").to_str().unwrap(),
            right_dir.join("tbl.parquet").to_str().unwrap(),
            "--key",
            "id",
            "--float-tol",
            "1e-6",
            "--rel-tol",
            "1e-3",
            "--write-diff",
            single_diff_out.to_str().unwrap(),
            "--format",
            "json",
            "--report",
            single_report_out.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(run(diff_cli).await.unwrap(), 0);
        assert!(single_diff_out.exists());
        let diff_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&single_report_out).unwrap()).unwrap();
        assert_eq!(diff_json["exported_diff_rows"], 0);
        assert_eq!(
            diff_json["exported_diff_path"].as_str(),
            Some(single_diff_out.to_string_lossy().as_ref())
        );

        let neg_tol_cli = Cli::try_parse_from([
            "lakediff",
            "diff",
            left_dir.join("tbl.parquet").to_str().unwrap(),
            right_dir.join("tbl.parquet").to_str().unwrap(),
            "--key",
            "id",
            "--float-tol",
            "-0.1",
        ])
        .unwrap();
        assert!(matches!(
            run(neg_tol_cli).await,
            Err(LakeDiffError::InvalidContract(_))
        ));

        let suite_cfg_path = tmp_dir.join("suite.toml");
        std::fs::write(
            &suite_cfg_path,
            r#"
[defaults]
memory_limit = "32MiB"

[[tables]]
name = "tbl"
path = "tbl.parquet"
key = ["id"]
"#,
        )
        .unwrap();
        let suite_report_out = tmp_dir.join("suite_report.json");
        let suite_cli = Cli::try_parse_from([
            "lakediff",
            "suite",
            left_dir.to_str().unwrap(),
            right_dir.to_str().unwrap(),
            "--config",
            suite_cfg_path.to_str().unwrap(),
            "--write-diff-dir",
            diff_dir.to_str().unwrap(),
            "--format",
            "json",
            "--report",
            suite_report_out.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(run(suite_cli).await.unwrap(), 0);
        let suite_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&suite_report_out).unwrap()).unwrap();
        assert_eq!(suite_json["memory_limit_resolved_bytes"], 32 * 1024 * 1024);
        assert_eq!(suite_json["tables_clean"], 1);
        assert!(diff_dir.join("tbl.parquet").exists());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn strict_mode_escalates_odcs_unsupported_but_not_page_rss_hazard() {
        let mut check_odcs = CheckReport {
            uri: "x.parquet".to_owned(),
            baseline_uri: None,
            contract_path: Some("odcs.yaml".to_owned()),
            total_rows: 10,
            total_files: 1,
            unique_spill_triggered: false,
            canonicalized_float_count: 0,
            memory_limit_resolved_bytes: 0,
            memory_limit_source: String::new(),
            rules: vec![],
            drift: BTreeMap::new(),
            vector_drift: vec![],
            stitching_drift: vec![],
            findings: vec![lakediff_engine::report::Finding {
                rule_id: "odcs_unsupported".to_owned(),
                severity: lakediff_engine::report::Severity::Warning,
                column: None,
                message: "unsupported ODCS quality rule".to_owned(),
                location: None,
            }],
            outcome: ExitOutcome::Finding,
        };
        let odcs_payload = ReportPayload::Check(check_odcs.clone());
        assert_eq!(determine_exit_code(&odcs_payload, false), 1);
        assert_eq!(determine_exit_code(&odcs_payload, true), 2);

        check_odcs.findings = vec![lakediff_engine::report::Finding {
            rule_id: "page_rss_hazard".to_owned(),
            severity: lakediff_engine::report::Severity::Warning,
            column: Some("blob".to_owned()),
            message: "estimated page size exceeds scan budget".to_owned(),
            location: None,
        }];
        let hazard_payload = ReportPayload::Check(check_odcs);
        assert_eq!(determine_exit_code(&hazard_payload, false), 1);
        assert_eq!(determine_exit_code(&hazard_payload, true), 1);
    }

    #[tokio::test]
    async fn run_diff_requires_key_unless_keyless_is_set() {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../lakediff-engine/tests/fixtures/golden_v1_input.parquet");
        let fixture_str = fixture.to_str().unwrap();

        let missing_key_cli =
            Cli::try_parse_from(["lakediff", "diff", fixture_str, fixture_str]).unwrap();
        let err = run(missing_key_cli).await.unwrap_err();
        assert!(
            err.to_string().contains("--key"),
            "expected loud --key error, got: {err}"
        );

        let keyless_cli =
            Cli::try_parse_from(["lakediff", "diff", fixture_str, fixture_str, "--keyless"])
                .unwrap();
        assert_eq!(run(keyless_cli).await.unwrap(), 0);
    }
}
