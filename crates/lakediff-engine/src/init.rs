use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::types::{
    Date32Type, Date64Type, Int8Type, Int16Type, Int32Type, Int64Type, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, FixedSizeBinaryArray, LargeBinaryArray,
    LargeStringArray, PrimitiveArray, StringArray, StringViewArray,
};
use arrow_schema::{DataType, SchemaRef};
use lakediff_core::contract::{ColumnContract, Contract, TableContract};
use lakediff_core::drift::CategoricalColumnProfiler;
use lakediff_core::hasher::ColumnarHasher;
use lakediff_core::{LakeDiffError, MemoryBudget, Result, StateBudgetGuard};
use lakediff_source::{LakeSource, ScanOptions, SourceUri, open_source};
use serde::{Deserialize, Serialize};

use crate::report::{ExitOutcome, Finding, Severity};
use crate::tier1_check::{CheckOptions, check};

/// Options controlling `lakediff init` auto-scaffolding.
#[derive(Debug, Clone)]
pub struct InitOptions {
    pub output_path: Option<PathBuf>,
    pub contracts_dir: Option<PathBuf>,
    pub budget: Arc<MemoryBudget>,
}

/// Inferred configuration and metadata for a single discovered table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitTableSuggestion {
    pub name: String,
    pub path: String,
    pub row_count: u64,
    pub key_columns: Vec<String>,
    pub keyless: bool,
    pub vector_columns: Vec<String>,
    pub suspected_binary_vector_columns: Vec<String>,
    pub contract_path: Option<String>,
}

/// Report returned by `lakediff init`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitReport {
    pub target_uri: String,
    pub suite_toml: String,
    pub tables: Vec<InitTableSuggestion>,
    pub contracts_written: Vec<String>,
    pub outcome: ExitOutcome,
    pub findings: Vec<Finding>,
}

#[derive(Debug, Clone)]
struct ColumnProfileStats {
    name: String,
    data_type: DataType,
    null_count: u64,
    cpc_ndv: f64,
}

#[derive(Debug, Clone)]
struct ColumnAccumulator {
    name: String,
    data_type: DataType,
    categorical: CategoricalColumnProfiler,
}

impl ColumnAccumulator {
    fn new(name: String, data_type: DataType) -> Self {
        Self {
            name,
            data_type,
            categorical: CategoricalColumnProfiler::new(),
        }
    }

    fn finish(self) -> ColumnProfileStats {
        let null_count = self.categorical.null_count();
        let cpc_ndv = self.categorical.estimate();
        ColumnProfileStats {
            name: self.name,
            data_type: self.data_type,
            null_count,
            cpc_ndv,
        }
    }
}

/// Discover tables under `target_uri`, profile columns, infer primary keys & vector columns,
/// and optionally write `suite.toml` and starter `contract.toml` files.
pub async fn init(target_uri: &str, opts: &InitOptions) -> Result<InitReport> {
    let targets = discover_targets(target_uri)?;
    let write_files = opts.output_path.is_some();

    let mut tables = Vec::with_capacity(targets.len());
    let mut contracts_written = Vec::new();
    let mut findings = Vec::new();
    let mut outcome = ExitOutcome::Clean;

    for (table_name, table_uri, suite_rel_path) in targets {
        let source = open_source(&table_uri).await?;
        let meta = source.snapshot_meta().await?;

        let check_opts = CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: None,
            contract_object: None,
            baseline: None,
            save_profile: None,
            budget: Arc::clone(&opts.budget),
            vector_columns: Vec::new(),
        };
        let check_report = check(source.as_ref(), &check_opts).await?;
        outcome = ExitOutcome::max(outcome, check_report.outcome);
        findings.extend(check_report.findings);

        let (scanned_rows, col_stats) = profile_table_columns(
            source.as_ref(),
            meta.arrow_schema.as_ref(),
            Arc::clone(&opts.budget),
        )
        .await?;
        let row_count = if meta.total_rows > 0 {
            meta.total_rows
        } else {
            scanned_rows
        };

        let (vector_columns, suspected_binary_vector_columns) = detect_vector_columns(&col_stats);
        let (key_columns, keyless) = infer_primary_key_exact(
            source.as_ref(),
            &col_stats,
            row_count,
            &vector_columns,
            &suspected_binary_vector_columns,
            Arc::clone(&opts.budget),
        )
        .await?;

        if keyless {
            findings.push(Finding {
                rule_id: "init.keyless_table".to_owned(),
                severity: Severity::Info,
                column: None,
                message: format!(
                    "table `{table_name}` had no unique or composite key inferred; marked keyless"
                ),
                location: Some(table_uri.clone()),
            });
        }

        if !suspected_binary_vector_columns.is_empty() {
            findings.push(Finding {
                rule_id: "init.suspected_binary_vector".to_owned(),
                severity: Severity::Info,
                column: suspected_binary_vector_columns.first().cloned(),
                message: format!(
                    "table `{table_name}` has binary column(s) {:?} whose name suggests vector embeddings; verify f16le vs f32le",
                    suspected_binary_vector_columns
                ),
                location: Some(table_uri.clone()),
            });
        }

        let contract_path = if write_files {
            if let Some(contracts_dir) = &opts.contracts_dir {
                std::fs::create_dir_all(contracts_dir)?;
                let contract = build_starter_contract(row_count, &key_columns, &col_stats);
                let contract_toml = toml::to_string_pretty(&contract).map_err(|err| {
                    LakeDiffError::External(format!("failed to serialize starter contract: {err}"))
                })?;
                let file_path = contracts_dir.join(format!("{table_name}.contract.toml"));
                std::fs::write(&file_path, contract_toml)?;
                let written_str = file_path.display().to_string();
                contracts_written.push(written_str.clone());
                let rel_to_suite = opts
                    .output_path
                    .as_deref()
                    .and_then(Path::parent)
                    .filter(|p| !p.as_os_str().is_empty())
                    .and_then(|parent| file_path.strip_prefix(parent).ok())
                    .map(|rel| rel.display().to_string())
                    .unwrap_or(written_str);
                Some(rel_to_suite)
            } else {
                None
            }
        } else {
            None
        };

        let suggestion = InitTableSuggestion {
            name: table_name,
            path: suite_rel_path,
            row_count,
            key_columns,
            keyless,
            vector_columns,
            suspected_binary_vector_columns,
            contract_path,
        };
        tables.push(suggestion);
    }

    let suite_toml = render_suite_toml(&tables);

    if let Some(output_path) = &opts.output_path {
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(output_path, &suite_toml)?;
    }

    Ok(InitReport {
        target_uri: target_uri.to_owned(),
        suite_toml,
        tables,
        contracts_written,
        outcome,
        findings,
    })
}

fn discover_targets(target_uri: &str) -> Result<Vec<(String, String, String)>> {
    let parsed = SourceUri::parse(target_uri)?;
    if let SourceUri::LocalPath(path) = &parsed
        && path.is_dir()
    {
        let mut parquet_files: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let entry_path = entry.path();
            if entry_path.is_file()
                && entry_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("parquet"))
            {
                parquet_files.push(entry_path);
            }
        }
        parquet_files.sort();
        if parquet_files.is_empty() {
            return Err(LakeDiffError::InvalidUri {
                uri: target_uri.to_owned(),
                reason: "directory contains no top-level `.parquet` files".to_owned(),
            });
        }
        let mut used_names = HashSet::new();
        let mut targets = Vec::with_capacity(parquet_files.len());
        for file_path in parquet_files {
            let base_name = derive_table_name_from_path(&file_path);
            let name = uniquify_name(base_name, &mut used_names);
            let rel_path = file_path
                .strip_prefix(path)
                .ok()
                .and_then(|p| p.to_str())
                .map(str::to_owned)
                .unwrap_or_else(|| file_path.display().to_string());
            targets.push((name, file_path.display().to_string(), rel_path));
        }
        return Ok(targets);
    }

    let (name, rel_path) = match &parsed {
        SourceUri::LocalPath(path) => (
            derive_table_name_from_path(path),
            path.file_name()
                .and_then(|s| s.to_str())
                .map_or_else(|| target_uri.to_owned(), str::to_owned),
        ),
        SourceUri::DuckLake {
            table: Some(tbl), ..
        } if !tbl.trim().is_empty() => (tbl.clone(), target_uri.to_owned()),
        _ => (
            derive_table_name_from_uri(target_uri),
            target_uri.to_owned(),
        ),
    };
    Ok(vec![(name, target_uri.to_owned(), rel_path)])
}

fn derive_table_name_from_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| "table".to_owned(), ToOwned::to_owned)
}

fn derive_table_name_from_uri(uri: &str) -> String {
    let trimmed = uri.trim_end_matches('/');
    let last_seg = trimmed.rsplit('/').next().unwrap_or("table");
    let stem = last_seg
        .strip_suffix(".parquet")
        .or_else(|| last_seg.strip_suffix(".PARQUET"))
        .unwrap_or(last_seg);
    if stem.is_empty() {
        "table".to_owned()
    } else {
        stem.to_owned()
    }
}

fn uniquify_name(base: String, used: &mut HashSet<String>) -> String {
    if used.insert(base.clone()) {
        return base;
    }
    let mut idx = 2usize;
    loop {
        let candidate = format!("{base}_{idx}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        idx += 1;
    }
}

async fn profile_table_columns(
    source: &dyn LakeSource,
    arrow_schema: Option<&SchemaRef>,
    budget: Arc<MemoryBudget>,
) -> Result<(u64, Vec<ColumnProfileStats>)> {
    let mut accumulators: Vec<ColumnAccumulator> = Vec::new();
    let mut index_by_name: BTreeMap<String, usize> = BTreeMap::new();

    if let Some(schema) = arrow_schema {
        for field in schema.fields() {
            let idx = accumulators.len();
            index_by_name.insert(field.name().clone(), idx);
            accumulators.push(ColumnAccumulator::new(
                field.name().clone(),
                field.data_type().clone(),
            ));
        }
    }

    let mut rx = source.open_scan(ScanOptions::with_budget(budget))?;
    let mut row_count: u64 = 0;

    while let Some(batch_res) = rx.recv().await {
        let batch = batch_res?;
        row_count += batch.num_rows() as u64;
        let schema = batch.schema();
        for (col_idx, field) in schema.fields().iter().enumerate() {
            let acc_idx = if let Some(&existing) = index_by_name.get(field.name()) {
                existing
            } else {
                let idx = accumulators.len();
                index_by_name.insert(field.name().clone(), idx);
                accumulators.push(ColumnAccumulator::new(
                    field.name().clone(),
                    field.data_type().clone(),
                ));
                idx
            };
            update_categorical_cpc(
                batch.column(col_idx).as_ref(),
                &mut accumulators[acc_idx].categorical,
            );
        }
    }

    let stats = accumulators
        .into_iter()
        .map(ColumnAccumulator::finish)
        .collect();
    Ok((row_count, stats))
}

fn detect_vector_columns(stats: &[ColumnProfileStats]) -> (Vec<String>, Vec<String>) {
    let mut vector_columns = Vec::new();
    let mut suspected_binary = Vec::new();

    for col in stats {
        if crate::tier0_meta::is_auto_vector_list_type(&col.data_type) {
            vector_columns.push(col.name.clone());
        } else if is_binary_type(&col.data_type) {
            let lower = col.name.to_ascii_lowercase();
            if lower.contains("vector") || lower.contains("embedding") {
                suspected_binary.push(col.name.clone());
            }
        }
    }

    (vector_columns, suspected_binary)
}

fn is_binary_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
    )
}

fn is_single_pk_candidate_type(dt: &DataType) -> bool {
    is_composite_id_type(dt) || is_binary_type(dt)
}

fn is_composite_id_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
    )
}

fn single_pk_name_priority(name: &str) -> u8 {
    let lower = name.to_ascii_lowercase();
    if lower == "id" || lower.ends_with("_id") {
        3
    } else if lower == "key"
        || lower.ends_with("_key")
        || lower.ends_with("sha256")
        || lower.ends_with("uuid")
    {
        2
    } else {
        1
    }
}

fn has_id_or_key_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "id"
        || lower.ends_with("_id")
        || lower.starts_with("id_")
        || lower == "key"
        || lower.ends_with("_key")
        || lower.starts_with("key_")
}

async fn verify_key_columns_unique(
    source: &dyn LakeSource,
    key_cols: &[String],
    budget: Arc<MemoryBudget>,
) -> Result<bool> {
    let mut scan_opts = ScanOptions::with_budget(Arc::clone(&budget));
    scan_opts.projected_columns = Some(key_cols.to_vec());
    let mut rx = source.open_scan(scan_opts)?;
    let mut hasher = ColumnarHasher::new();
    let mut seen: HashSet<u128> = HashSet::new();
    let mut guard = StateBudgetGuard::new(budget);
    let mut col_indices: Option<Vec<usize>> = None;
    let col_names: Vec<&str> = key_cols.iter().map(String::as_str).collect();

    while let Some(item) = rx.recv().await {
        let batch = item?;
        let indices = match &col_indices {
            Some(idx) => idx.clone(),
            None => {
                let mut idx = Vec::with_capacity(key_cols.len());
                for name in key_cols {
                    let Ok(pos) = batch.schema().index_of(name) else {
                        return Ok(false);
                    };
                    idx.push(pos);
                }
                col_indices = Some(idx.clone());
                idx
            }
        };
        let hashes = hasher.hash_columns(&batch, &indices, &col_names)?;
        if !guard.try_reserve(hashes.len() * 24) {
            return Ok(false);
        }
        for &h in hashes {
            if !seen.insert(h) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

async fn infer_primary_key_exact(
    source: &dyn LakeSource,
    stats: &[ColumnProfileStats],
    row_count: u64,
    vector_columns: &[String],
    suspected_binary_vectors: &[String],
    budget: Arc<MemoryBudget>,
) -> Result<(Vec<String>, bool)> {
    let excluded: HashSet<&str> = vector_columns
        .iter()
        .chain(suspected_binary_vectors.iter())
        .map(String::as_str)
        .collect();

    if row_count > 0 {
        let threshold = (row_count as f64) * 0.95;
        let mut single_candidates: Vec<(u8, f64, usize, String)> = Vec::new();

        for (idx, col) in stats.iter().enumerate() {
            if excluded.contains(col.name.as_str()) {
                continue;
            }
            if col.null_count == 0
                && is_single_pk_candidate_type(&col.data_type)
                && col.cpc_ndv >= threshold
            {
                let priority = single_pk_name_priority(&col.name);
                single_candidates.push((priority, col.cpc_ndv, idx, col.name.clone()));
            }
        }
        single_candidates.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        for (_, _, _, col_name) in single_candidates {
            let candidate = vec![col_name];
            if verify_key_columns_unique(source, &candidate, Arc::clone(&budget)).await? {
                return Ok((candidate, false));
            }
        }
    }

    let known_tuple = ["host_authority", "canonical_id", "subpath"];
    let non_null_names: HashSet<&str> = stats
        .iter()
        .filter(|c| c.null_count == 0 && !excluded.contains(c.name.as_str()))
        .map(|c| c.name.as_str())
        .collect();
    if known_tuple.iter().all(|k| non_null_names.contains(k)) {
        let candidate: Vec<String> = known_tuple.iter().map(|s| (*s).to_owned()).collect();
        if verify_key_columns_unique(source, &candidate, Arc::clone(&budget)).await? {
            return Ok((candidate, false));
        }
    }

    let composite_candidates: Vec<String> = stats
        .iter()
        .filter(|c| {
            c.null_count == 0
                && !excluded.contains(c.name.as_str())
                && is_composite_id_type(&c.data_type)
                && has_id_or_key_name(&c.name)
        })
        .take(3)
        .map(|c| c.name.clone())
        .collect();

    if composite_candidates.len() >= 2
        && verify_key_columns_unique(source, &composite_candidates, Arc::clone(&budget)).await?
    {
        return Ok((composite_candidates, false));
    }

    Ok((Vec::new(), true))
}

fn build_starter_contract(
    row_count: u64,
    key_columns: &[String],
    col_stats: &[ColumnProfileStats],
) -> Contract {
    let mut table = TableContract {
        row_count_min: Some(row_count),
        ..TableContract::default()
    };
    if key_columns.len() > 1 {
        table.composite_unique = vec![key_columns.to_vec()];
    }

    let mut columns = BTreeMap::new();
    for col in col_stats {
        let not_null = row_count > 0 && col.null_count == 0;
        let unique = key_columns.len() == 1 && key_columns[0] == col.name;
        if not_null || unique {
            let cc = ColumnContract {
                not_null,
                unique,
                ..ColumnContract::default()
            };
            columns.insert(col.name.clone(), cc);
        }
    }

    Contract {
        table,
        columns,
        ..Contract::default()
    }
}

fn format_toml_string(s: &str) -> String {
    toml::Value::String(s.to_owned()).to_string()
}

fn format_toml_string_array(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|s| format_toml_string(s)).collect();
    format!("[{}]", inner.join(", "))
}

fn render_suite_toml(tables: &[InitTableSuggestion]) -> String {
    let mut out = String::new();
    out.push_str("# Generated by `lakediff init`\n\n");
    out.push_str("[defaults]\n");
    out.push_str("schema_mode = \"strict\"\n");
    out.push_str("on_dup = \"error\"\n");

    for t in tables {
        out.push('\n');
        out.push_str("[[tables]]\n");
        let _ = writeln!(out, "name = {}", format_toml_string(&t.name));
        let _ = writeln!(out, "path = {}", format_toml_string(&t.path));
        if t.keyless {
            out.push_str("keyless = true\n");
        } else {
            let _ = writeln!(out, "key = {}", format_toml_string_array(&t.key_columns));
        }
        if let Some(contract) = &t.contract_path {
            let _ = writeln!(out, "contract = {}", format_toml_string(contract));
        }
        if !t.vector_columns.is_empty() {
            let _ = writeln!(
                out,
                "vector_columns = {}",
                format_toml_string_array(&t.vector_columns)
            );
        }
        if !t.suspected_binary_vector_columns.is_empty() {
            let annotated: Vec<String> = t
                .suspected_binary_vector_columns
                .iter()
                .map(|c| format!("{c}:f16le"))
                .collect();
            let _ = writeln!(
                out,
                "# vector_columns = {} # verify f16le vs f32le",
                format_toml_string_array(&annotated)
            );
        }
    }

    out
}

fn update_categorical_cpc(array: &dyn Array, prof: &mut CategoricalColumnProfiler) {
    match array.data_type() {
        DataType::Int8 => update_prim_cpc::<Int8Type, 1>(array, prof, |v| v.to_le_bytes()),
        DataType::Int16 => update_prim_cpc::<Int16Type, 2>(array, prof, |v| v.to_le_bytes()),
        DataType::Int32 => update_prim_cpc::<Int32Type, 4>(array, prof, |v| v.to_le_bytes()),
        DataType::Int64 => update_prim_cpc::<Int64Type, 8>(array, prof, |v| v.to_le_bytes()),
        DataType::UInt8 => update_prim_cpc::<UInt8Type, 1>(array, prof, |v| v.to_le_bytes()),
        DataType::UInt16 => update_prim_cpc::<UInt16Type, 2>(array, prof, |v| v.to_le_bytes()),
        DataType::UInt32 => update_prim_cpc::<UInt32Type, 4>(array, prof, |v| v.to_le_bytes()),
        DataType::UInt64 => update_prim_cpc::<UInt64Type, 8>(array, prof, |v| v.to_le_bytes()),
        DataType::Date32 => update_prim_cpc::<Date32Type, 4>(array, prof, |v| v.to_le_bytes()),
        DataType::Date64 => update_prim_cpc::<Date64Type, 8>(array, prof, |v| v.to_le_bytes()),
        DataType::Timestamp(arrow_schema::TimeUnit::Second, _) => {
            update_prim_cpc::<TimestampSecondType, 8>(array, prof, |v| v.to_le_bytes());
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, _) => {
            update_prim_cpc::<TimestampMillisecondType, 8>(array, prof, |v| v.to_le_bytes());
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, _) => {
            update_prim_cpc::<TimestampMicrosecondType, 8>(array, prof, |v| v.to_le_bytes());
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, _) => {
            update_prim_cpc::<TimestampNanosecondType, 8>(array, prof, |v| v.to_le_bytes());
        }
        DataType::Boolean => {
            if let Some(arr) = array.as_any().downcast_ref::<BooleanArray>() {
                for i in 0..arr.len() {
                    if arr.is_null(i) {
                        prof.inc_null();
                    } else {
                        prof.update_bytes(&[u8::from(arr.value(i))]);
                    }
                }
            }
        }
        DataType::Utf8 => update_str_cpc::<StringArray>(array, prof, |a, i| a.value(i)),
        DataType::LargeUtf8 => update_str_cpc::<LargeStringArray>(array, prof, |a, i| a.value(i)),
        DataType::Utf8View => update_str_cpc::<StringViewArray>(array, prof, |a, i| a.value(i)),
        DataType::Binary => update_bytes_cpc::<BinaryArray>(array, prof, |a, i| a.value(i)),
        DataType::LargeBinary => {
            update_bytes_cpc::<LargeBinaryArray>(array, prof, |a, i| a.value(i));
        }
        DataType::BinaryView => update_bytes_cpc::<BinaryViewArray>(array, prof, |a, i| a.value(i)),
        DataType::FixedSizeBinary(_) => {
            update_bytes_cpc::<FixedSizeBinaryArray>(array, prof, |a, i| a.value(i));
        }
        _ => {
            for i in 0..array.len() {
                if array.is_null(i) {
                    prof.inc_null();
                } else {
                    prof.update_str("__non_null__");
                }
            }
        }
    }
}

fn update_str_cpc<A: Array + 'static>(
    array: &dyn Array,
    prof: &mut CategoricalColumnProfiler,
    get: impl Fn(&A, usize) -> &str,
) {
    if let Some(arr) = array.as_any().downcast_ref::<A>() {
        for i in 0..arr.len() {
            if arr.is_null(i) {
                prof.inc_null();
            } else {
                prof.update_str(get(arr, i));
            }
        }
    }
}

fn update_bytes_cpc<A: Array + 'static>(
    array: &dyn Array,
    prof: &mut CategoricalColumnProfiler,
    get: impl Fn(&A, usize) -> &[u8],
) {
    if let Some(arr) = array.as_any().downcast_ref::<A>() {
        for i in 0..arr.len() {
            if arr.is_null(i) {
                prof.inc_null();
            } else {
                prof.update_bytes(get(arr, i));
            }
        }
    }
}

fn update_prim_cpc<T, const N: usize>(
    array: &dyn Array,
    prof: &mut CategoricalColumnProfiler,
    to_bytes: impl Fn(T::Native) -> [u8; N],
) where
    T: arrow_array::ArrowPrimitiveType,
{
    if let Some(arr) = array.as_any().downcast_ref::<PrimitiveArray<T>>() {
        for i in 0..arr.len() {
            if arr.is_null(i) {
                prof.inc_null();
            } else {
                prof.update_bytes(&to_bytes(arr.value(i)));
            }
        }
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::fs::File;

    use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
    use arrow_array::{BinaryArray, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{Field, Schema};
    use parquet::arrow::ArrowWriter;

    use crate::suite::SuiteConfig;

    use super::*;

    fn write_parquet(path: &Path, batch: &RecordBatch) {
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    #[tokio::test]
    async fn single_file_pk_inference_and_read_only_mode() {
        let dir = tempfile::tempdir().unwrap();
        let parquet_path = dir.path().join("users.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("user_id", DataType::Int64, false),
            Field::new("country", DataType::Utf8, true),
            Field::new("score", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from((1..=100).collect::<Vec<i64>>())),
                Arc::new(StringArray::from(
                    (0..100)
                        .map(|i| if i % 2 == 0 { Some("US") } else { None })
                        .collect::<Vec<_>>(),
                )),
                Arc::new(arrow_array::Float64Array::from(vec![1.5; 100])),
            ],
        )
        .unwrap();
        write_parquet(&parquet_path, &batch);

        let opts = InitOptions {
            output_path: None,
            contracts_dir: Some(dir.path().join("contracts_should_not_exist")),
            budget: Arc::new(MemoryBudget::new(64 * 1024 * 1024)),
        };

        let report = init(&parquet_path.display().to_string(), &opts)
            .await
            .unwrap();

        assert_eq!(report.tables.len(), 1);
        let t = &report.tables[0];
        assert_eq!(t.name, "users");
        assert_eq!(t.row_count, 100);
        assert_eq!(t.key_columns, vec!["user_id".to_owned()]);
        assert!(!t.keyless);
        assert!(t.contract_path.is_none());
        assert!(report.contracts_written.is_empty());
        assert!(!dir.path().join("contracts_should_not_exist").exists());

        let parsed = SuiteConfig::from_toml_str(&report.suite_toml).unwrap();
        assert_eq!(parsed.tables.len(), 1);
        assert_eq!(parsed.tables[0].key, vec!["user_id".to_owned()]);
    }

    #[tokio::test]
    async fn composite_pk_inference_and_contract_writing() {
        let dir = tempfile::tempdir().unwrap();
        let parquet_path = dir.path().join("pages.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("host_authority", DataType::Utf8, false),
            Field::new("canonical_id", DataType::Utf8, false),
            Field::new("subpath", DataType::Utf8, false),
            Field::new("status", DataType::Int64, false),
        ]));
        let hosts: Vec<&str> = (0..100)
            .map(|i| if i < 50 { "a.example" } else { "b.example" })
            .collect();
        let cids: Vec<&str> = (0..100)
            .map(|i| if i % 2 == 0 { "c1" } else { "c2" })
            .collect();
        let subpaths: Vec<String> = (0..100).map(|i| format!("/p{}", (i % 50) / 2)).collect();
        let subpath_refs: Vec<&str> = subpaths.iter().map(String::as_str).collect();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(hosts)),
                Arc::new(StringArray::from(cids)),
                Arc::new(StringArray::from(subpath_refs)),
                Arc::new(Int64Array::from(vec![200; 100])),
            ],
        )
        .unwrap();
        write_parquet(&parquet_path, &batch);

        let suite_out = dir.path().join("suite.toml");
        let contracts_dir = dir.path().join("contracts");
        let opts = InitOptions {
            output_path: Some(suite_out.clone()),
            contracts_dir: Some(contracts_dir.clone()),
            budget: Arc::new(MemoryBudget::new(64 * 1024 * 1024)),
        };

        let report = init(&parquet_path.display().to_string(), &opts)
            .await
            .unwrap();

        assert_eq!(report.tables.len(), 1);
        let t = &report.tables[0];
        assert_eq!(
            t.key_columns,
            vec![
                "host_authority".to_owned(),
                "canonical_id".to_owned(),
                "subpath".to_owned()
            ]
        );
        assert!(!t.keyless);
        assert_eq!(report.contracts_written.len(), 1);
        assert!(suite_out.exists());

        let parsed = SuiteConfig::from_toml_str(&report.suite_toml).unwrap();
        assert_eq!(
            parsed.tables[0].key,
            vec![
                "host_authority".to_owned(),
                "canonical_id".to_owned(),
                "subpath".to_owned()
            ]
        );

        let contract_path = PathBuf::from(&report.contracts_written[0]);
        let contract = Contract::from_file(&contract_path).unwrap();
        assert_eq!(contract.table.row_count_min, Some(100));
        assert_eq!(
            contract.table.composite_unique,
            vec![vec![
                "host_authority".to_owned(),
                "canonical_id".to_owned(),
                "subpath".to_owned()
            ]]
        );
        assert!(contract.columns["host_authority"].not_null);
    }

    #[tokio::test]
    async fn binary_and_float_vector_detection() {
        let dir = tempfile::tempdir().unwrap();
        let parquet_path = dir.path().join("vectors.parquet");

        let mut list_builder = FixedSizeListBuilder::new(Float32Builder::new(), 2);
        for i in 0..10 {
            list_builder.values().append_value(i as f32);
            list_builder.values().append_value((i as f32) + 0.5);
            list_builder.append(true);
        }
        let float_vec_arr = Arc::new(list_builder.finish());

        let bin_vecs: Vec<&[u8]> = vec![b"\x00\x3c\x00\x40"; 10];
        let bin_arr = Arc::new(BinaryArray::from(bin_vecs));
        let ids = Arc::new(Int64Array::from((1..=10).collect::<Vec<i64>>()));

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "dense_vec",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                false,
            ),
            Field::new("doc_embedding", DataType::Binary, false),
        ]));
        let batch = RecordBatch::try_new(schema, vec![ids, float_vec_arr, bin_arr]).unwrap();
        write_parquet(&parquet_path, &batch);

        let opts = InitOptions {
            output_path: None,
            contracts_dir: None,
            budget: Arc::new(MemoryBudget::new(64 * 1024 * 1024)),
        };

        let report = init(&parquet_path.display().to_string(), &opts)
            .await
            .unwrap();

        assert_eq!(report.tables.len(), 1);
        let t = &report.tables[0];
        assert_eq!(t.key_columns, vec!["id".to_owned()]);
        assert_eq!(t.vector_columns, vec!["dense_vec".to_owned()]);
        assert_eq!(
            t.suspected_binary_vector_columns,
            vec!["doc_embedding".to_owned()]
        );
        assert!(
            report
                .suite_toml
                .contains("# vector_columns = [\"doc_embedding:f16le\"] # verify f16le vs f32le")
        );
        assert!(
            report
                .suite_toml
                .contains("vector_columns = [\"dense_vec\"]")
        );
        assert!(
            !report
                .suite_toml
                .contains("# vector_columns = [\"dense_vec\"]")
        );

        assert_eq!(report.outcome, ExitOutcome::Clean);
        assert!(
            report.findings.iter().any(
                |f| f.rule_id == "init.suspected_binary_vector" && f.severity == Severity::Info
            )
        );
        let parsed = SuiteConfig::from_toml_str(&report.suite_toml).unwrap();
        assert_eq!(parsed.tables.len(), 1);
        assert_eq!(
            parsed.tables[0].vector_columns,
            vec!["dense_vec".to_owned()]
        );
    }

    #[tokio::test]
    async fn init_writes_relative_paths_and_rejects_duplicate_pk_candidates() {
        let dir = tempfile::tempdir().unwrap();
        let left_dir = dir.path().join("left");
        let right_dir = dir.path().join("right");
        std::fs::create_dir_all(&left_dir).unwrap();
        std::fs::create_dir_all(&right_dir).unwrap();

        let dup_ids = Arc::new(Int64Array::from(vec![
            1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        ]));
        let vals = Arc::new(Int64Array::from(vec![10; 22]));
        let schema = Arc::new(Schema::new(vec![
            Field::new("order_id", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
        ]));
        let dup_batch = RecordBatch::try_new(schema, vec![dup_ids, vals]).unwrap();
        write_parquet(&left_dir.join("orders.parquet"), &dup_batch);

        let opts = InitOptions {
            output_path: Some(dir.path().join("suite.toml")),
            contracts_dir: Some(dir.path().join("contracts")),
            budget: Arc::new(MemoryBudget::new(64 * 1024 * 1024)),
        };
        let report = init(&left_dir.display().to_string(), &opts).await.unwrap();
        assert_eq!(report.outcome, ExitOutcome::Clean);
        assert!(
            report
                .findings
                .iter()
                .any(|f| f.rule_id == "init.keyless_table" && f.severity == Severity::Info)
        );
        assert_eq!(report.tables[0].path, "orders.parquet");
        assert!(
            report.tables[0].keyless,
            "duplicate order_id must fall back to keyless"
        );
    }
}
