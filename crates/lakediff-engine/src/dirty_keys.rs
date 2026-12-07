//! Streaming dirty-key export (`--write-dirty-keys` / `suite --write-dirty-keys-dir`).
//!
//! Writes one row per dirty primary key — `added`, `removed`, or `modified` (after float
//! tolerance) — with the key column(s) in their native (widened) Arrow types, a `change_kind`
//! column, and for `modified` rows the sorted list of differing non-key columns.
//!
//! Output schema (Parquet, ZSTD):
//!
//! | column            | type                 | notes                                               |
//! |-------------------|----------------------|-----------------------------------------------------|
//! | `<key columns>`   | native key types     | exact (Int64 > 2^53, Decimal128(38, 18) preserved)  |
//! | `change_kind`     | `Utf8`               | `added` / `removed` / `modified`                    |
//! | `changed_columns` | `List<Utf8>` (null)  | modified rows only; `null` when unknown or N/A      |
//! | `pk_hash`         | `Utf8` (null)        | set only when key values are unavailable            |
//!
//! `pk_hash` is populated only for rows whose key values cannot be materialized: removed rows in
//! `--against` snapshot diffs (snapshots store 128-bit key hashes, not key values). In that mode
//! modified rows also carry `changed_columns = null` because the baseline cell values are not
//! stored in `.snap` files.
//!
//! NDJSON (`.ndjson` / `.jsonl`) emits the same fields per line, key columns first in key order;
//! integers are exact JSON integers, decimals/temporals exact strings, `pk_hash` omitted when null.
//!
//! Rows are hydrated in bounded chunks (`MemoryBudget::adaptive_hydration_chunk_size`) from the
//! diff's spillable location queues, so the full dirty-key set is never buffered in RAM. Rows come
//! `added`, then `removed`, then `modified`, each group in source row order (see
//! `docs/release-gates.md` section 1), so the same inputs and flags give the same file.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions, new_null_array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use lakediff_core::hasher::ColumnarHasher;
use lakediff_core::output::StagedFile;
use lakediff_core::schema::{ColumnAlignSource, SchemaAlignmentPlan};
use lakediff_core::spill::RowLoc;
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_source::{HydratedBatch, HydrationRequest, LakeSource};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use crate::arrow_fmt::arrow_cell_to_json;
use crate::diff_export::{
    ExportColPlan, ExportModifiedPair, ExportRemovedRow, build_hydration_requests,
    gather_from_batches, hash_col_across_batches, index_hydrated, resolve_key_plans,
    resolve_value_plans,
};
use crate::tier2_diff::{
    float_values_within_tolerance, is_float_data_type, unwrap_arrow_float_value,
};

const FLUSH_MAX_ROWS: usize = 8192;
const RESERVED_COLUMNS: [&str; 3] = ["change_kind", "changed_columns", "pk_hash"];

/// Output encoding selected from the target path's extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirtyKeysFormat {
    Parquet,
    Ndjson,
}

impl DirtyKeysFormat {
    /// `.ndjson` / `.jsonl` → NDJSON; `.parquet` or no extension → Parquet; anything else errors.
    pub fn from_path(path: &Path) -> Result<Self> {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            None | Some("parquet") => Ok(Self::Parquet),
            Some("ndjson" | "jsonl") => Ok(Self::Ndjson),
            Some(other) => Err(LakeDiffError::InvalidContract(format!(
                "--write-dirty-keys `{}`: unsupported extension `.{other}` (use .parquet or .ndjson)",
                path.display()
            ))),
        }
    }
}

enum Sink {
    Parquet {
        writer: Box<ArrowWriter<BufWriter<File>>>,
        schema: SchemaRef,
        buffered_rows: usize,
    },
    Ndjson(BufWriter<File>),
}

/// Streaming dirty-key writer (bounded memory; see module docs for the schema).
pub struct DirtyKeysWriter {
    sink: Sink,
    staged: StagedFile,
    keys: Vec<ExportColPlan>,
    values: Vec<ExportColPlan>,
    left_key_proj: Vec<String>,
    right_key_proj: Vec<String>,
    chunk_size: usize,
    tolerance: Option<(f64, f64)>,
    rows: u64,
}

impl DirtyKeysWriter {
    /// Create a writer at `path` (format inferred from the extension).
    pub fn try_new(
        path: &Path,
        left_schema: Option<&Schema>,
        right_schema: &Schema,
        plan: &SchemaAlignmentPlan,
        budget: &MemoryBudget,
        est_row_bytes: usize,
        tolerance: Option<(f64, f64)>,
    ) -> Result<Self> {
        let format = DirtyKeysFormat::from_path(path)?;
        if plan.key_columns.is_empty() {
            return Err(LakeDiffError::InvalidContract(
                "--write-dirty-keys requires a keyed diff (`--key`); keyless diffs have no primary keys"
                    .to_owned(),
            ));
        }
        let keys = resolve_key_plans(&plan.key_columns, left_schema, right_schema)?;
        let values = resolve_value_plans(&plan.value_columns, left_schema, right_schema)?;
        for k in &keys {
            if RESERVED_COLUMNS.contains(&k.canonical_name.as_str()) {
                return Err(LakeDiffError::InvalidContract(format!(
                    "--write-dirty-keys: key column `{}` collides with a reserved output column ({})",
                    k.canonical_name,
                    RESERVED_COLUMNS.join(", ")
                )));
            }
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let (staged, file) = StagedFile::create(path)?;
        let sink = match format {
            DirtyKeysFormat::Parquet => {
                let mut fields = Vec::with_capacity(keys.len() + 3);
                for k in &keys {
                    let dt = k.key_type.clone().unwrap_or(DataType::Null);
                    fields.push(Field::new(&k.canonical_name, dt, true));
                }
                fields.push(Field::new("change_kind", DataType::Utf8, false));
                fields.push(Field::new(
                    "changed_columns",
                    DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                    true,
                ));
                fields.push(Field::new("pk_hash", DataType::Utf8, true));
                let schema = Arc::new(Schema::new(fields));
                let props = WriterProperties::builder()
                    .set_compression(Compression::ZSTD(Default::default()))
                    .build();
                let writer =
                    ArrowWriter::try_new(BufWriter::new(file), Arc::clone(&schema), Some(props))
                        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                Sink::Parquet {
                    writer: Box::new(writer),
                    schema,
                    buffered_rows: 0,
                }
            }
            DirtyKeysFormat::Ndjson => Sink::Ndjson(BufWriter::new(file)),
        };
        let left_key_proj = side_field_names(&keys, true);
        let right_key_proj = side_field_names(&keys, false);
        let chunk_size = budget
            .adaptive_hydration_chunk_size(est_row_bytes.max(64), keys.len().max(1))
            .max(1);
        Ok(Self {
            sink,
            staged,
            keys,
            values,
            left_key_proj,
            right_key_proj,
            chunk_size,
            tolerance,
            rows: 0,
        })
    }

    /// Rows hydrated per request.
    #[must_use]
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Stream `added` keys hydrated from `right`.
    pub async fn write_added_chunk(
        &mut self,
        right: &dyn LakeSource,
        locs: &[RowLoc],
        budget: &MemoryBudget,
    ) -> Result<()> {
        for chunk in locs.chunks(self.chunk_size) {
            let loc_opts: Vec<Option<RowLoc>> = chunk.iter().copied().map(Some).collect();
            let keys = self
                .hydrate_keys(right, false, chunk, &loc_opts, budget)
                .await?;
            let n = chunk.len();
            self.emit("added", keys, &vec![None; n], &vec![None; n])?;
        }
        Ok(())
    }

    /// Stream `removed` keys hydrated from `left` (hash-only rows get `pk_hash`).
    pub async fn write_removed_chunk(
        &mut self,
        left: Option<&dyn LakeSource>,
        rows: &[ExportRemovedRow],
        budget: &MemoryBudget,
    ) -> Result<()> {
        for chunk in rows.chunks(self.chunk_size) {
            let loc_opts: Vec<Option<RowLoc>> = chunk.iter().map(|r| r.loc).collect();
            let locs: Vec<RowLoc> = chunk.iter().filter_map(|r| r.loc).collect();
            let keys = if locs.is_empty() {
                self.null_keys(chunk.len())
            } else {
                let src = left.ok_or_else(|| {
                    LakeDiffError::InvalidContract(
                        "cannot hydrate removed dirty keys without the left source".to_owned(),
                    )
                })?;
                self.hydrate_keys(src, true, &locs, &loc_opts, budget)
                    .await?
            };
            let pk_hashes: Vec<Option<String>> = chunk
                .iter()
                .map(|r| r.loc.is_none().then(|| format!("0x{:032x}", r.pk_hash)))
                .collect();
            self.emit("removed", keys, &vec![None; chunk.len()], &pk_hashes)?;
        }
        Ok(())
    }

    /// Stream `modified` keys (keys from `right`) with exact per-column change lists.
    pub async fn write_modified_chunk(
        &mut self,
        left: &dyn LakeSource,
        right: &dyn LakeSource,
        pairs: &[ExportModifiedPair],
        budget: &MemoryBudget,
    ) -> Result<()> {
        for chunk in pairs.chunks(self.chunk_size) {
            let n = chunk.len();
            let l_locs: Vec<RowLoc> = chunk.iter().map(|p| p.left).collect();
            let r_locs: Vec<RowLoc> = chunk.iter().map(|p| p.right).collect();
            let l_opts: Vec<Option<RowLoc>> = l_locs.iter().copied().map(Some).collect();
            let r_opts: Vec<Option<RowLoc>> = r_locs.iter().copied().map(Some).collect();
            let keys = self
                .hydrate_keys(right, false, &r_locs, &r_opts, budget)
                .await?;
            let l_reqs = build_hydration_requests(&l_locs);
            let r_reqs = build_hydration_requests(&r_locs);
            let mut hasher = ColumnarHasher::new();
            let mut changed: Vec<Vec<&str>> = vec![Vec::new(); n];
            for v in &self.values {
                let l_side = side_values(
                    left,
                    &l_reqs,
                    v,
                    true,
                    &l_opts,
                    budget,
                    &mut hasher,
                    self.tolerance,
                )
                .await?;
                let r_side = side_values(
                    right,
                    &r_reqs,
                    v,
                    false,
                    &r_opts,
                    budget,
                    &mut hasher,
                    self.tolerance,
                )
                .await?;
                for (row, cols) in changed.iter_mut().enumerate() {
                    let differs = match (&l_side.floats, &r_side.floats) {
                        (Some(lf), Some(rf)) => {
                            let (abs, rel) = self.tolerance.unwrap_or((0.0, 0.0));
                            !float_values_within_tolerance(lf[row], rf[row], abs, rel)
                        }
                        _ => l_side.hashes[row] != r_side.hashes[row],
                    };
                    if differs {
                        cols.push(v.canonical_name.as_str());
                    }
                }
            }
            let changed_cols: Vec<Option<Vec<String>>> = changed
                .into_iter()
                .map(|mut cols| {
                    cols.sort_unstable();
                    Some(cols.into_iter().map(str::to_owned).collect())
                })
                .collect();
            self.emit("modified", keys, &changed_cols, &vec![None; n])?;
        }
        Ok(())
    }

    /// Stream `modified` keys whose baseline values are unknown (`--against` snapshots):
    /// keys come from `right`, `changed_columns` is `null`.
    pub async fn write_modified_right_only_chunk(
        &mut self,
        right: &dyn LakeSource,
        locs: &[RowLoc],
        budget: &MemoryBudget,
    ) -> Result<()> {
        for chunk in locs.chunks(self.chunk_size) {
            let loc_opts: Vec<Option<RowLoc>> = chunk.iter().copied().map(Some).collect();
            let keys = self
                .hydrate_keys(right, false, chunk, &loc_opts, budget)
                .await?;
            let n = chunk.len();
            self.emit("modified", keys, &vec![None; n], &vec![None; n])?;
        }
        Ok(())
    }

    /// Flush and close the output, returning the number of dirty-key rows written.
    pub fn finish(self) -> Result<u64> {
        match self.sink {
            Sink::Parquet { writer, .. } => {
                writer
                    .close()
                    .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            }
            Sink::Ndjson(mut w) => {
                w.flush()?;
                w.into_inner()
                    .map_err(|e| LakeDiffError::Io(e.into_error()))?
                    .sync_all()?;
            }
        }
        self.staged.commit()?;
        Ok(self.rows)
    }

    fn null_keys(&self, n: usize) -> Vec<ArrayRef> {
        self.keys
            .iter()
            .map(|k| new_null_array(k.key_type.as_ref().unwrap_or(&DataType::Null), n))
            .collect()
    }

    async fn hydrate_keys(
        &self,
        source: &dyn LakeSource,
        use_left: bool,
        locs: &[RowLoc],
        loc_opts: &[Option<RowLoc>],
        budget: &MemoryBudget,
    ) -> Result<Vec<ArrayRef>> {
        let reqs = build_hydration_requests(locs);
        let proj = if use_left {
            &self.left_key_proj
        } else {
            &self.right_key_proj
        };
        let batches = source.hydrate_rows_with_budget(&reqs, proj, budget).await?;
        let idx = index_hydrated(&batches);
        let mut out = Vec::with_capacity(self.keys.len());
        for k in &self.keys {
            let dt = k.key_type.as_ref().unwrap_or(&DataType::Null);
            let src = if use_left { &k.left } else { &k.right };
            out.push(gather_from_batches(&batches, &idx, src, loc_opts, dt)?);
        }
        Ok(out)
    }

    fn emit(
        &mut self,
        kind: &str,
        keys: Vec<ArrayRef>,
        changed: &[Option<Vec<String>>],
        pk_hashes: &[Option<String>],
    ) -> Result<()> {
        let n = changed.len();
        if n == 0 {
            return Ok(());
        }
        match &mut self.sink {
            Sink::Parquet {
                writer,
                schema,
                buffered_rows,
            } => {
                let mut kind_b = StringBuilder::with_capacity(n, n * kind.len());
                let mut changed_b = ListBuilder::new(StringBuilder::new());
                let mut hash_b = StringBuilder::with_capacity(n, n * 34);
                for i in 0..n {
                    kind_b.append_value(kind);
                    match &changed[i] {
                        Some(cols) => {
                            for c in cols {
                                changed_b.values().append_value(c);
                            }
                            changed_b.append(true);
                        }
                        None => changed_b.append(false),
                    }
                    match &pk_hashes[i] {
                        Some(h) => hash_b.append_value(h),
                        None => hash_b.append_null(),
                    }
                }
                let mut cols = keys;
                cols.push(Arc::new(kind_b.finish()) as ArrayRef);
                cols.push(Arc::new(changed_b.finish()) as ArrayRef);
                cols.push(Arc::new(hash_b.finish()) as ArrayRef);
                let batch = RecordBatch::try_new_with_options(
                    Arc::clone(schema),
                    cols,
                    &RecordBatchOptions::new().with_row_count(Some(n)),
                )
                .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                writer
                    .write(&batch)
                    .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                *buffered_rows += n;
                if *buffered_rows >= FLUSH_MAX_ROWS {
                    writer
                        .flush()
                        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                    *buffered_rows = 0;
                }
            }
            Sink::Ndjson(w) => {
                let mut line = String::with_capacity(128);
                for i in 0..n {
                    line.clear();
                    line.push('{');
                    for (k, arr) in self.keys.iter().zip(&keys) {
                        push_json_key(&mut line, &k.canonical_name);
                        line.push_str(&arrow_cell_to_json(arr.as_ref(), i).to_string());
                        line.push(',');
                    }
                    push_json_key(&mut line, "change_kind");
                    line.push_str(&serde_json::Value::from(kind).to_string());
                    line.push(',');
                    push_json_key(&mut line, "changed_columns");
                    match &changed[i] {
                        Some(cols) => {
                            line.push_str(&serde_json::Value::from(cols.clone()).to_string())
                        }
                        None => line.push_str("null"),
                    }
                    if let Some(h) = &pk_hashes[i] {
                        line.push(',');
                        push_json_key(&mut line, "pk_hash");
                        line.push_str(&serde_json::Value::from(h.as_str()).to_string());
                    }
                    line.push_str("}\n");
                    w.write_all(line.as_bytes())?;
                }
            }
        }
        self.rows = self.rows.saturating_add(n as u64);
        Ok(())
    }
}

fn push_json_key(line: &mut String, name: &str) {
    line.push_str(&serde_json::Value::from(name).to_string());
    line.push(':');
}

fn side_field_names(cols: &[ExportColPlan], use_left: bool) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(cols.len());
    for c in cols {
        let src = if use_left { &c.left } else { &c.right };
        if let ColumnAlignSource::Present { field_name, .. } = src
            && !out.contains(field_name)
        {
            out.push(field_name.clone());
        }
    }
    out
}

struct SideValues {
    hashes: Vec<u128>,
    floats: Option<Vec<Option<f64>>>,
}

#[allow(clippy::too_many_arguments)]
async fn side_values(
    source: &dyn LakeSource,
    reqs: &[HydrationRequest],
    col: &ExportColPlan,
    use_left: bool,
    loc_opts: &[Option<RowLoc>],
    budget: &MemoryBudget,
    hasher: &mut ColumnarHasher,
    tolerance: Option<(f64, f64)>,
) -> Result<SideValues> {
    let src = if use_left { &col.left } else { &col.right };
    let side_type = if use_left {
        &col.left_type
    } else {
        &col.right_type
    };
    let batches: Vec<HydratedBatch> = match src {
        ColumnAlignSource::Present { field_name, .. } => {
            source
                .hydrate_columns_cached(reqs, std::slice::from_ref(field_name), budget)
                .await?
        }
        ColumnAlignSource::Default(_) => Vec::new(),
    };
    let idx: HashMap<(u32, u32), (usize, usize)> = index_hydrated(&batches);
    let hashes =
        hash_col_across_batches(&batches, &idx, &col.canonical_name, src, loc_opts, hasher)?;
    let float_tol_applies = tolerance.is_some()
        && is_float_data_type(&col.left_type)
        && is_float_data_type(&col.right_type);
    let floats = if float_tol_applies {
        let arr = gather_from_batches(&batches, &idx, src, loc_opts, side_type)?;
        Some(
            (0..loc_opts.len())
                .map(|row| unwrap_arrow_float_value(arr.as_ref(), row))
                .collect(),
        )
    } else {
        None
    };
    Ok(SideValues { hashes, floats })
}
