use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::{
    BinaryBuilder, BooleanBuilder, Decimal32Builder, Decimal64Builder, Decimal128Builder,
    Decimal256Builder, FixedSizeBinaryBuilder, LargeBinaryBuilder, LargeStringBuilder,
    PrimitiveBuilder, StringBuilder,
};
use arrow_array::types::{
    ArrowDictionaryKeyType, ArrowPrimitiveType, Date32Type, Date64Type, DurationMicrosecondType,
    DurationMillisecondType, DurationNanosecondType, DurationSecondType, Float16Type, Float32Type,
    Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, IntervalDayTimeType,
    IntervalMonthDayNanoType, IntervalYearMonthType, RunEndIndexType, Time32MillisecondType,
    Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array,
    Decimal32Array, Decimal64Array, Decimal128Array, Decimal256Array, DictionaryArray,
    FixedSizeBinaryArray, FixedSizeListArray, Float16Array, Float32Array, Float64Array,
    GenericListArray, GenericListViewArray, Int8Array, Int16Array, Int32Array, Int64Array,
    LargeBinaryArray, LargeListArray, LargeStringArray, ListArray, MapArray, NullArray,
    OffsetSizeTrait, PrimitiveArray, RecordBatch, RecordBatchOptions, RunArray, StringArray,
    StringViewArray, StructArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    new_null_array,
};
use arrow_buffer::{ArrowNativeType, NullBufferBuilder, OffsetBuffer, ScalarBuffer, i256};
use arrow_schema::{DataType, Field, Fields, IntervalUnit, Schema, SchemaRef, TimeUnit};
use lakediff_core::canonical::TzKind;
use lakediff_core::hasher::{ColumnHashSpec, ColumnInput, ColumnarHasher, DefaultScalar};
use lakediff_core::output::StagedFile;
use lakediff_core::schema::{AlignedColumn, ColumnAlignSource, SchemaAlignmentPlan};
use lakediff_core::spill::RowLoc;
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_source::{HydratedBatch, HydrationRequest, LakeSource};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

const FLUSH_MAX_ROWS: usize = 8192;
const FLUSH_MAX_BYTES: usize = 8 * 1024 * 1024;

/// A removed row queued for Parquet diff export.
///
/// In live-vs-live diffs, `loc` is `Some(left_loc)`. In `--against` snapshot diffs,
/// `loc` is `None` and `pk_hash` identifies the baseline row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportRemovedRow {
    pub loc: Option<RowLoc>,
    pub pk_hash: u128,
}

/// A modified row pair queued for Parquet diff export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportModifiedPair {
    pub left: RowLoc,
    pub right: RowLoc,
}

#[derive(Clone)]
pub(crate) struct ExportColPlan {
    pub(crate) canonical_name: String,
    pub(crate) left: ColumnAlignSource,
    pub(crate) right: ColumnAlignSource,
    pub(crate) key_type: Option<DataType>,
    pub(crate) left_type: DataType,
    pub(crate) right_type: DataType,
}

/// Streaming Parquet diff writer outputting bounded chunks with ZSTD compression.
pub struct DiffParquetWriter {
    writer: ArrowWriter<BufWriter<File>>,
    staged: StagedFile,
    output_schema: SchemaRef,
    keys: Vec<ExportColPlan>,
    values: Vec<ExportColPlan>,
    left_proj: Vec<String>,
    right_proj: Vec<String>,
    est_row_bytes: usize,
    chunk_size: usize,
    use_one_col: bool,
    exported_rows: u64,
    buffered_rows: usize,
    buffered_est_bytes: usize,
}

impl DiffParquetWriter {
    /// Create a new streaming Parquet diff writer at `output_path`.
    pub fn try_new(
        output_path: &Path,
        left_schema: Option<&Schema>,
        right_schema: &Schema,
        plan: &SchemaAlignmentPlan,
        budget: &MemoryBudget,
        est_row_bytes: usize,
    ) -> Result<Self> {
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let keys = resolve_key_plans(&plan.key_columns, left_schema, right_schema)?;
        let values = resolve_value_plans(&plan.value_columns, left_schema, right_schema)?;

        let mut fields = Vec::with_capacity(3 + keys.len() + values.len() * 2);
        fields.push(Field::new("_diff_kind", DataType::Utf8, false));
        fields.push(Field::new("_changed_columns", DataType::Utf8, false));
        for k in &keys {
            let dt = k.key_type.clone().unwrap_or(DataType::Null);
            fields.push(Field::new(&k.canonical_name, dt, true));
        }
        fields.push(Field::new("_pk_hash", DataType::Utf8, true));
        for v in &values {
            fields.push(Field::new(
                format!("left__{}", v.canonical_name),
                v.left_type.clone(),
                true,
            ));
            fields.push(Field::new(
                format!("right__{}", v.canonical_name),
                v.right_type.clone(),
                true,
            ));
        }

        let output_schema = Arc::new(Schema::new(fields));
        let (staged, file) = StagedFile::create(output_path)?;
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .build();
        let writer = ArrowWriter::try_new(
            BufWriter::new(file),
            Arc::clone(&output_schema),
            Some(props),
        )
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;

        let left_proj = collect_projected_columns(plan, true);
        let right_proj = collect_projected_columns(plan, false);
        let projected_cols = keys.len() + values.len();
        let chunk_size = budget.adaptive_hydration_chunk_size(est_row_bytes, projected_cols);
        let use_one_col = est_row_bytes >= 4096
            || projected_cols >= 16
            || est_row_bytes.saturating_mul(chunk_size) > budget.scan_limit() / 4;

        Ok(Self {
            writer,
            staged,
            output_schema,
            keys,
            values,
            left_proj,
            right_proj,
            est_row_bytes,
            chunk_size,
            use_one_col,
            exported_rows: 0,
            buffered_rows: 0,
            buffered_est_bytes: 0,
        })
    }

    /// Rows hydrated per request.
    #[must_use]
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Return the resolved output Parquet Arrow schema.
    #[must_use]
    pub fn schema(&self) -> &SchemaRef {
        &self.output_schema
    }

    /// Stream and write a slice of `"added"` row locations from `right`.
    pub async fn write_added_chunk(
        &mut self,
        right: &dyn LakeSource,
        added: &[RowLoc],
        budget: &MemoryBudget,
    ) -> Result<()> {
        for chunk in added.chunks(self.chunk_size.max(1)) {
            let batch = self.build_added_batch(right, chunk, budget).await?;
            self.write_and_maybe_flush(&batch)?;
        }
        Ok(())
    }

    /// Stream and write a slice of `"removed"` rows (`Some(RowLoc)` from `left`, or hash-only).
    pub async fn write_removed_chunk(
        &mut self,
        left: Option<&dyn LakeSource>,
        removed: &[ExportRemovedRow],
        budget: &MemoryBudget,
    ) -> Result<()> {
        for chunk in removed.chunks(self.chunk_size.max(1)) {
            let batch = self.build_removed_batch(left, chunk, budget).await?;
            self.write_and_maybe_flush(&batch)?;
        }
        Ok(())
    }

    /// Stream and write a slice of `"modified"` row pairs from `left` and `right`.
    pub async fn write_modified_chunk(
        &mut self,
        left: Option<&dyn LakeSource>,
        right: &dyn LakeSource,
        modified: &[ExportModifiedPair],
        budget: &MemoryBudget,
    ) -> Result<()> {
        for chunk in modified.chunks(self.chunk_size.max(1)) {
            let batch = self
                .build_modified_batch(left, right, chunk, budget)
                .await?;
            self.write_and_maybe_flush(&batch)?;
        }
        Ok(())
    }

    /// Flush and close the Parquet writer, returning the total number of exported diff rows.
    pub fn finish(self) -> Result<u64> {
        let total = self.exported_rows;
        self.writer
            .close()
            .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        self.staged.commit()?;
        Ok(total)
    }

    fn write_and_maybe_flush(&mut self, batch: &RecordBatch) -> Result<()> {
        let rows = batch.num_rows();
        if rows == 0 {
            return Ok(());
        }
        self.writer
            .write(batch)
            .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
        self.exported_rows = self.exported_rows.saturating_add(rows as u64);
        self.buffered_rows = self.buffered_rows.saturating_add(rows);
        self.buffered_est_bytes = self
            .buffered_est_bytes
            .saturating_add(rows.saturating_mul(self.est_row_bytes.max(64)));
        if self.buffered_rows >= FLUSH_MAX_ROWS || self.buffered_est_bytes >= FLUSH_MAX_BYTES {
            self.writer
                .flush()
                .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            self.buffered_rows = 0;
            self.buffered_est_bytes = 0;
        }
        Ok(())
    }

    async fn build_added_batch(
        &self,
        right: &dyn LakeSource,
        locs: &[RowLoc],
        budget: &MemoryBudget,
    ) -> Result<RecordBatch> {
        let len = locs.len();
        let reqs = build_hydration_requests(locs);

        let (key_arrays, right_val_arrays) = if self.use_one_col {
            let mut key_arrays = Vec::with_capacity(self.keys.len());
            let loc_opts: Vec<Option<RowLoc>> = locs.iter().copied().map(Some).collect();
            for k in &self.keys {
                let dt = k.key_type.as_ref().unwrap_or(&DataType::Null);
                let arr = self
                    .hydrate_and_gather_one_col(right, &reqs, &k.right, &loc_opts, dt, budget)
                    .await?;
                key_arrays.push(arr);
            }
            let mut right_val_arrays = Vec::with_capacity(self.values.len());
            for v in &self.values {
                let arr = self
                    .hydrate_and_gather_one_col(
                        right,
                        &reqs,
                        &v.right,
                        &loc_opts,
                        &v.right_type,
                        budget,
                    )
                    .await?;
                right_val_arrays.push(arr);
            }
            (key_arrays, right_val_arrays)
        } else {
            let batches = right
                .hydrate_rows_with_budget(&reqs, &self.right_proj, budget)
                .await?;
            let idx = index_hydrated(&batches);
            let loc_opts: Vec<Option<RowLoc>> = locs.iter().copied().map(Some).collect();
            let mut key_arrays = Vec::with_capacity(self.keys.len());
            for k in &self.keys {
                let dt = k.key_type.as_ref().unwrap_or(&DataType::Null);
                key_arrays.push(gather_from_batches(
                    &batches, &idx, &k.right, &loc_opts, dt,
                )?);
            }
            let mut right_val_arrays = Vec::with_capacity(self.values.len());
            for v in &self.values {
                right_val_arrays.push(gather_from_batches(
                    &batches,
                    &idx,
                    &v.right,
                    &loc_opts,
                    &v.right_type,
                )?);
            }
            (key_arrays, right_val_arrays)
        };

        let left_val_arrays: Vec<ArrayRef> = self
            .values
            .iter()
            .map(|v| new_null_array(&v.left_type, len))
            .collect();
        let changed_cols = vec![String::new(); len];
        let pk_hashes = vec![None; len];

        self.assemble_batch(
            "added",
            &changed_cols,
            key_arrays,
            &pk_hashes,
            left_val_arrays,
            right_val_arrays,
            len,
        )
    }

    async fn build_removed_batch(
        &self,
        left: Option<&dyn LakeSource>,
        rows: &[ExportRemovedRow],
        budget: &MemoryBudget,
    ) -> Result<RecordBatch> {
        let len = rows.len();
        let loc_opts: Vec<Option<RowLoc>> = rows.iter().map(|r| r.loc).collect();
        let left_locs: Vec<RowLoc> = rows.iter().filter_map(|r| r.loc).collect();

        let (key_arrays, left_val_arrays) = if left_locs.is_empty() {
            let key_arrays = self
                .keys
                .iter()
                .map(|k| new_null_array(k.key_type.as_ref().unwrap_or(&DataType::Null), len))
                .collect();
            let left_val_arrays = self
                .values
                .iter()
                .map(|v| new_null_array(&v.left_type, len))
                .collect();
            (key_arrays, left_val_arrays)
        } else {
            let left_src = left.ok_or_else(|| {
                LakeDiffError::InvalidContract(
                    "cannot hydrate removed RowLoc without left LakeSource".to_owned(),
                )
            })?;
            let reqs = build_hydration_requests(&left_locs);
            if self.use_one_col {
                let mut key_arrays = Vec::with_capacity(self.keys.len());
                for k in &self.keys {
                    let dt = k.key_type.as_ref().unwrap_or(&DataType::Null);
                    key_arrays.push(
                        self.hydrate_and_gather_one_col(
                            left_src, &reqs, &k.left, &loc_opts, dt, budget,
                        )
                        .await?,
                    );
                }
                let mut left_val_arrays = Vec::with_capacity(self.values.len());
                for v in &self.values {
                    left_val_arrays.push(
                        self.hydrate_and_gather_one_col(
                            left_src,
                            &reqs,
                            &v.left,
                            &loc_opts,
                            &v.left_type,
                            budget,
                        )
                        .await?,
                    );
                }
                (key_arrays, left_val_arrays)
            } else {
                let batches = left_src
                    .hydrate_rows_with_budget(&reqs, &self.left_proj, budget)
                    .await?;
                let idx = index_hydrated(&batches);
                let mut key_arrays = Vec::with_capacity(self.keys.len());
                for k in &self.keys {
                    let dt = k.key_type.as_ref().unwrap_or(&DataType::Null);
                    key_arrays.push(gather_from_batches(&batches, &idx, &k.left, &loc_opts, dt)?);
                }
                let mut left_val_arrays = Vec::with_capacity(self.values.len());
                for v in &self.values {
                    left_val_arrays.push(gather_from_batches(
                        &batches,
                        &idx,
                        &v.left,
                        &loc_opts,
                        &v.left_type,
                    )?);
                }
                (key_arrays, left_val_arrays)
            }
        };

        let right_val_arrays: Vec<ArrayRef> = self
            .values
            .iter()
            .map(|v| new_null_array(&v.right_type, len))
            .collect();
        let changed_cols = vec![String::new(); len];
        let pk_hashes: Vec<Option<String>> = rows
            .iter()
            .map(|r| {
                if r.loc.is_none() {
                    Some(format!("0x{:032x}", r.pk_hash))
                } else {
                    None
                }
            })
            .collect();

        self.assemble_batch(
            "removed",
            &changed_cols,
            key_arrays,
            &pk_hashes,
            left_val_arrays,
            right_val_arrays,
            len,
        )
    }

    async fn build_modified_batch(
        &self,
        left: Option<&dyn LakeSource>,
        right: &dyn LakeSource,
        pairs: &[ExportModifiedPair],
        budget: &MemoryBudget,
    ) -> Result<RecordBatch> {
        let left_src = left.ok_or_else(|| {
            LakeDiffError::InvalidContract(
                "cannot hydrate modified pair without left LakeSource".to_owned(),
            )
        })?;
        let len = pairs.len();
        let l_locs: Vec<RowLoc> = pairs.iter().map(|p| p.left).collect();
        let r_locs: Vec<RowLoc> = pairs.iter().map(|p| p.right).collect();
        let l_loc_opts: Vec<Option<RowLoc>> = l_locs.iter().copied().map(Some).collect();
        let r_loc_opts: Vec<Option<RowLoc>> = r_locs.iter().copied().map(Some).collect();
        let l_reqs = build_hydration_requests(&l_locs);
        let r_reqs = build_hydration_requests(&r_locs);

        let mut hasher = ColumnarHasher::new();
        let mut changed_lists: Vec<Vec<&str>> = vec![Vec::new(); len];

        let (key_arrays, left_val_arrays, right_val_arrays) = if self.use_one_col {
            let mut key_arrays = Vec::with_capacity(self.keys.len());
            for k in &self.keys {
                let dt = k.key_type.as_ref().unwrap_or(&DataType::Null);
                key_arrays.push(
                    self.hydrate_and_gather_one_col(
                        right,
                        &r_reqs,
                        &k.right,
                        &r_loc_opts,
                        dt,
                        budget,
                    )
                    .await?,
                );
            }

            let mut left_val_arrays = Vec::with_capacity(self.values.len());
            let mut right_val_arrays = Vec::with_capacity(self.values.len());

            for v in &self.values {
                let (l_arr, l_hashes) = self
                    .hydrate_gather_and_hash_one_col(
                        left_src,
                        &l_reqs,
                        &v.canonical_name,
                        &v.left,
                        &l_loc_opts,
                        &v.left_type,
                        budget,
                        &mut hasher,
                    )
                    .await?;
                let (r_arr, r_hashes) = self
                    .hydrate_gather_and_hash_one_col(
                        right,
                        &r_reqs,
                        &v.canonical_name,
                        &v.right,
                        &r_loc_opts,
                        &v.right_type,
                        budget,
                        &mut hasher,
                    )
                    .await?;
                for row_i in 0..len {
                    if l_hashes[row_i] != r_hashes[row_i] {
                        changed_lists[row_i].push(v.canonical_name.as_str());
                    }
                }
                left_val_arrays.push(l_arr);
                right_val_arrays.push(r_arr);
            }

            (key_arrays, left_val_arrays, right_val_arrays)
        } else {
            // Hydrate left, extract left values + hashes, then drop left batches before right.
            let l_batches = left_src
                .hydrate_rows_with_budget(&l_reqs, &self.left_proj, budget)
                .await?;
            let l_idx = index_hydrated(&l_batches);

            let mut left_val_arrays = Vec::with_capacity(self.values.len());
            let mut left_hashes = Vec::with_capacity(self.values.len());
            for v in &self.values {
                left_val_arrays.push(gather_from_batches(
                    &l_batches,
                    &l_idx,
                    &v.left,
                    &l_loc_opts,
                    &v.left_type,
                )?);
                left_hashes.push(hash_col_across_batches(
                    &l_batches,
                    &l_idx,
                    &v.canonical_name,
                    &v.left,
                    &l_loc_opts,
                    &mut hasher,
                )?);
            }
            drop(l_idx);
            drop(l_batches);

            let r_batches = right
                .hydrate_rows_with_budget(&r_reqs, &self.right_proj, budget)
                .await?;
            let r_idx = index_hydrated(&r_batches);

            let mut key_arrays = Vec::with_capacity(self.keys.len());
            for k in &self.keys {
                let dt = k.key_type.as_ref().unwrap_or(&DataType::Null);
                key_arrays.push(gather_from_batches(
                    &r_batches,
                    &r_idx,
                    &k.right,
                    &r_loc_opts,
                    dt,
                )?);
            }

            let mut right_val_arrays = Vec::with_capacity(self.values.len());
            for (col_i, v) in self.values.iter().enumerate() {
                right_val_arrays.push(gather_from_batches(
                    &r_batches,
                    &r_idx,
                    &v.right,
                    &r_loc_opts,
                    &v.right_type,
                )?);
                let r_hashes = hash_col_across_batches(
                    &r_batches,
                    &r_idx,
                    &v.canonical_name,
                    &v.right,
                    &r_loc_opts,
                    &mut hasher,
                )?;
                for row_i in 0..len {
                    if left_hashes[col_i][row_i] != r_hashes[row_i] {
                        changed_lists[row_i].push(v.canonical_name.as_str());
                    }
                }
            }

            (key_arrays, left_val_arrays, right_val_arrays)
        };

        let changed_cols: Vec<String> = changed_lists
            .into_iter()
            .map(|mut cols| {
                cols.sort_unstable();
                cols.join(",")
            })
            .collect();
        let pk_hashes = vec![None; len];

        self.assemble_batch(
            "modified",
            &changed_cols,
            key_arrays,
            &pk_hashes,
            left_val_arrays,
            right_val_arrays,
            len,
        )
    }

    async fn hydrate_and_gather_one_col(
        &self,
        source: &dyn LakeSource,
        requests: &[HydrationRequest],
        col_src: &ColumnAlignSource,
        loc_opts: &[Option<RowLoc>],
        target_dt: &DataType,
        budget: &MemoryBudget,
    ) -> Result<ArrayRef> {
        match col_src {
            ColumnAlignSource::Present { field_name, .. } => {
                let batches = source
                    .hydrate_columns_cached(requests, std::slice::from_ref(field_name), budget)
                    .await?;
                let idx = index_hydrated(&batches);
                gather_from_batches(&batches, &idx, col_src, loc_opts, target_dt)
            }
            ColumnAlignSource::Default(scalar) => {
                let cells: Vec<CellSource<'_>> = loc_opts
                    .iter()
                    .map(|loc| {
                        if loc.is_some() {
                            CellSource::Scalar(scalar)
                        } else {
                            CellSource::Null
                        }
                    })
                    .collect();
                build_array_from_cells(&cells, target_dt)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn hydrate_gather_and_hash_one_col(
        &self,
        source: &dyn LakeSource,
        requests: &[HydrationRequest],
        canonical_name: &str,
        col_src: &ColumnAlignSource,
        loc_opts: &[Option<RowLoc>],
        target_dt: &DataType,
        budget: &MemoryBudget,
        hasher: &mut ColumnarHasher,
    ) -> Result<(ArrayRef, Vec<u128>)> {
        match col_src {
            ColumnAlignSource::Present { field_name, .. } => {
                let batches = source
                    .hydrate_columns_cached(requests, std::slice::from_ref(field_name), budget)
                    .await?;
                let idx = index_hydrated(&batches);
                let arr = gather_from_batches(&batches, &idx, col_src, loc_opts, target_dt)?;
                let hashes = hash_col_across_batches(
                    &batches,
                    &idx,
                    canonical_name,
                    col_src,
                    loc_opts,
                    hasher,
                )?;
                Ok((arr, hashes))
            }
            ColumnAlignSource::Default(scalar) => {
                let cells: Vec<CellSource<'_>> = loc_opts
                    .iter()
                    .map(|loc| {
                        if loc.is_some() {
                            CellSource::Scalar(scalar)
                        } else {
                            CellSource::Null
                        }
                    })
                    .collect();
                let arr = build_array_from_cells(&cells, target_dt)?;
                let h = hash_single_default_scalar(canonical_name, scalar, hasher)?;
                Ok((arr, vec![h; loc_opts.len()]))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_batch(
        &self,
        diff_kind: &str,
        changed_cols: &[String],
        key_arrays: Vec<ArrayRef>,
        pk_hashes: &[Option<String>],
        left_val_arrays: Vec<ArrayRef>,
        right_val_arrays: Vec<ArrayRef>,
        row_count: usize,
    ) -> Result<RecordBatch> {
        let mut columns = Vec::with_capacity(self.output_schema.fields().len());

        let mut kind_b = StringBuilder::with_capacity(row_count, row_count * diff_kind.len());
        let mut changed_b = StringBuilder::with_capacity(row_count, row_count * 16);
        let mut hash_b = StringBuilder::with_capacity(row_count, row_count * 34);
        for i in 0..row_count {
            kind_b.append_value(diff_kind);
            changed_b.append_value(&changed_cols[i]);
            match &pk_hashes[i] {
                Some(h) => hash_b.append_value(h),
                None => hash_b.append_null(),
            }
        }

        columns.push(Arc::new(kind_b.finish()) as ArrayRef);
        columns.push(Arc::new(changed_b.finish()) as ArrayRef);
        columns.extend(key_arrays);
        columns.push(Arc::new(hash_b.finish()) as ArrayRef);

        for (l_arr, r_arr) in left_val_arrays.into_iter().zip(right_val_arrays) {
            columns.push(l_arr);
            columns.push(r_arr);
        }

        RecordBatch::try_new_with_options(
            Arc::clone(&self.output_schema),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(row_count)),
        )
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))
    }
}

/// Stream added, removed, and modified diff rows into a ZSTD-compressed Parquet file at `output_path`.
///
/// Hydrates rows in bounded chunks sized by `budget.adaptive_hydration_chunk_size` so peak RSS stays
/// strictly bounded, and returns the total number of exported diff rows.
#[allow(clippy::too_many_arguments)]
pub async fn write_diff_parquet(
    output_path: &Path,
    left: Option<&dyn LakeSource>,
    right: &dyn LakeSource,
    left_schema: Option<&Schema>,
    right_schema: &Schema,
    plan: &SchemaAlignmentPlan,
    added: &[RowLoc],
    removed: &[ExportRemovedRow],
    modified: &[ExportModifiedPair],
    budget: &MemoryBudget,
    est_row_bytes: usize,
) -> Result<u64> {
    let mut writer = DiffParquetWriter::try_new(
        output_path,
        left_schema,
        right_schema,
        plan,
        budget,
        est_row_bytes,
    )?;
    writer.write_added_chunk(right, added, budget).await?;
    writer.write_removed_chunk(left, removed, budget).await?;
    writer
        .write_modified_chunk(left, right, modified, budget)
        .await?;
    writer.finish()
}

pub(crate) fn collect_projected_columns(plan: &SchemaAlignmentPlan, use_left: bool) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut cols = Vec::new();
    for col in plan.key_columns.iter().chain(plan.value_columns.iter()) {
        let src = if use_left { &col.left } else { &col.right };
        if let ColumnAlignSource::Present { field_name, .. } = src
            && seen.insert(field_name.clone())
        {
            cols.push(field_name.clone());
        }
    }
    cols
}

pub(crate) fn build_hydration_requests(locs: &[RowLoc]) -> Vec<HydrationRequest> {
    if locs.is_empty() {
        return Vec::new();
    }
    let mut by_file: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for loc in locs {
        by_file
            .entry(loc.file_idx)
            .or_default()
            .push(loc.row_offset);
    }
    by_file
        .into_iter()
        .map(|(file_idx, mut offsets)| {
            offsets.sort_unstable();
            offsets.dedup();
            HydrationRequest {
                file_idx,
                row_offsets: offsets,
            }
        })
        .collect()
}

pub(crate) fn index_hydrated(batches: &[HydratedBatch]) -> HashMap<(u32, u32), (usize, usize)> {
    let mut map = HashMap::new();
    for (b_idx, hb) in batches.iter().enumerate() {
        for (r_idx, &row_offset) in hb.row_offsets.iter().enumerate() {
            map.insert((hb.file_idx, row_offset), (b_idx, r_idx));
        }
    }
    map
}

pub(crate) fn resolve_key_plans(
    key_cols: &[AlignedColumn],
    left_schema: Option<&Schema>,
    right_schema: &Schema,
) -> Result<Vec<ExportColPlan>> {
    let mut out = Vec::with_capacity(key_cols.len());
    for col in key_cols {
        let r_dt = resolve_side_datatype(&col.right, Some(right_schema), &col.left, left_schema)?;
        let l_dt = if left_schema.is_some() {
            resolve_side_datatype(&col.left, left_schema, &col.right, Some(right_schema))?
        } else {
            r_dt.clone()
        };
        let key_dt = widen_key_datatype(&l_dt, &r_dt);
        out.push(ExportColPlan {
            canonical_name: col.canonical_name.clone(),
            left: col.left.clone(),
            right: col.right.clone(),
            key_type: Some(key_dt),
            left_type: l_dt,
            right_type: r_dt,
        });
    }
    Ok(out)
}

pub(crate) fn resolve_value_plans(
    val_cols: &[AlignedColumn],
    left_schema: Option<&Schema>,
    right_schema: &Schema,
) -> Result<Vec<ExportColPlan>> {
    let mut out = Vec::with_capacity(val_cols.len());
    for col in val_cols {
        let r_dt = resolve_side_datatype(&col.right, Some(right_schema), &col.left, left_schema)?;
        let l_dt = resolve_side_datatype(&col.left, left_schema, &col.right, Some(right_schema))?;
        out.push(ExportColPlan {
            canonical_name: col.canonical_name.clone(),
            left: col.left.clone(),
            right: col.right.clone(),
            key_type: None,
            left_type: l_dt,
            right_type: r_dt,
        });
    }
    Ok(out)
}

fn resolve_side_datatype(
    src: &ColumnAlignSource,
    schema: Option<&Schema>,
    opp_src: &ColumnAlignSource,
    opp_schema: Option<&Schema>,
) -> Result<DataType> {
    match src {
        ColumnAlignSource::Present { field_name, .. } => {
            let s = schema.ok_or_else(|| {
                LakeDiffError::SchemaIncompatible(format!(
                    "expected field `{field_name}` but side schema was omitted"
                ))
            })?;
            let field = s.field_with_name(field_name).map_err(|_| {
                LakeDiffError::SchemaIncompatible(format!(
                    "expected column `{field_name}` missing from schema"
                ))
            })?;
            Ok(normalize_export_datatype(field.data_type()))
        }
        ColumnAlignSource::Default(scalar) => {
            if let ColumnAlignSource::Present {
                field_name: opp_name,
                ..
            } = opp_src
                && let Some(os) = opp_schema
                && let Ok(opp_field) = os.field_with_name(opp_name)
            {
                let opp_dt = normalize_export_datatype(opp_field.data_type());
                if scalar_fits_datatype(scalar, &opp_dt) {
                    return Ok(opp_dt);
                }
            }
            Ok(default_scalar_datatype(scalar))
        }
    }
}

fn normalize_export_field(field: &Field) -> Field {
    Field::new(
        field.name(),
        normalize_export_datatype(field.data_type()),
        field.is_nullable(),
    )
}

/// Normalize Arrow data types for `ArrowWriter` compatibility (`Utf8View`->`Utf8`,
/// `BinaryView`->`Binary`, unwrapping `Dictionary` / `RunEndEncoded`, and converting
/// `ListView` / `LargeListView` to `List` / `LargeList`).
fn normalize_export_datatype(dt: &DataType) -> DataType {
    match dt {
        DataType::Utf8View => DataType::Utf8,
        DataType::BinaryView => DataType::Binary,
        DataType::Dictionary(_, val) => normalize_export_datatype(val),
        DataType::RunEndEncoded(_, field) => normalize_export_datatype(field.data_type()),
        DataType::List(f) | DataType::ListView(f) => {
            DataType::List(Arc::new(normalize_export_field(f)))
        }
        DataType::LargeList(f) | DataType::LargeListView(f) => {
            DataType::LargeList(Arc::new(normalize_export_field(f)))
        }
        DataType::FixedSizeList(f, n) => {
            DataType::FixedSizeList(Arc::new(normalize_export_field(f)), *n)
        }
        DataType::Struct(fields) => {
            let norm: Vec<Field> = fields.iter().map(|f| normalize_export_field(f)).collect();
            DataType::Struct(Fields::from(norm))
        }
        DataType::Map(entry_field, sorted) => {
            DataType::Map(Arc::new(normalize_export_field(entry_field)), *sorted)
        }
        other => other.clone(),
    }
}

fn default_scalar_datatype(scalar: &DefaultScalar) -> DataType {
    match scalar {
        DefaultScalar::Null => DataType::Null,
        DefaultScalar::Bool(_) => DataType::Boolean,
        DefaultScalar::Int(v) => {
            if i64::try_from(*v).is_ok() {
                DataType::Int64
            } else {
                DataType::Decimal128(38, 0)
            }
        }
        DefaultScalar::UInt(v) => {
            if u64::try_from(*v).is_ok() {
                DataType::UInt64
            } else {
                DataType::Decimal128(38, 0)
            }
        }
        DefaultScalar::Float32(_) => DataType::Float32,
        DefaultScalar::Float64(_) => DataType::Float64,
        DefaultScalar::Decimal { unscaled, scale } => {
            if unscaled.to_i128().is_some() {
                DataType::Decimal128(38, *scale)
            } else {
                DataType::Decimal256(76, *scale)
            }
        }
        DefaultScalar::String(_) => DataType::Utf8,
        DefaultScalar::Binary(_) => DataType::Binary,
        DefaultScalar::DateDays(_) => DataType::Date32,
        DefaultScalar::TimestampNs { tz, .. } => DataType::Timestamp(
            TimeUnit::Nanosecond,
            match tz {
                TzKind::UtcInstant => Some("UTC".into()),
                TzKind::LocalNaive => None,
            },
        ),
        DefaultScalar::List(items) => {
            let inner = items
                .iter()
                .find(|s| !matches!(s, DefaultScalar::Null))
                .map_or(DataType::Null, default_scalar_datatype);
            DataType::List(Arc::new(Field::new("item", inner, true)))
        }
        DefaultScalar::Struct(fields) => {
            let fs: Vec<Field> = fields
                .iter()
                .map(|(name, s)| Field::new(name, default_scalar_datatype(s), true))
                .collect();
            DataType::Struct(Fields::from(fs))
        }
        DefaultScalar::Map(entries) => {
            let (k_dt, v_dt) = entries
                .first()
                .map_or((DataType::Utf8, DataType::Null), |(k, v)| {
                    (default_scalar_datatype(k), default_scalar_datatype(v))
                });
            let entry_struct = DataType::Struct(Fields::from(vec![
                Field::new("key", k_dt, false),
                Field::new("value", v_dt, true),
            ]));
            DataType::Map(Arc::new(Field::new("entries", entry_struct, false)), false)
        }
    }
}

fn scalar_fits_datatype(scalar: &DefaultScalar, dt: &DataType) -> bool {
    match (scalar, dt) {
        (DefaultScalar::Null, _) => true,
        (DefaultScalar::Bool(_), DataType::Boolean) => true,
        (
            DefaultScalar::Int(v),
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64,
        ) => int_fits_target(*v, dt),
        (
            DefaultScalar::UInt(v),
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64,
        ) => i128::try_from(*v).is_ok_and(|sv| int_fits_target(sv, dt)),
        (DefaultScalar::Float32(_), DataType::Float32 | DataType::Float64) => true,
        (DefaultScalar::Float64(_), DataType::Float64) => true,
        (
            DefaultScalar::Decimal { .. },
            DataType::Decimal128(_, _) | DataType::Decimal256(_, _),
        ) => true,
        (DefaultScalar::String(_), DataType::Utf8 | DataType::LargeUtf8) => true,
        (DefaultScalar::Binary(_), DataType::Binary | DataType::LargeBinary) => true,
        (DefaultScalar::Binary(b), DataType::FixedSizeBinary(n)) => {
            i32::try_from(b.len()).ok() == Some(*n)
        }
        (DefaultScalar::DateDays(_), DataType::Date32 | DataType::Date64) => true,
        (DefaultScalar::TimestampNs { .. }, DataType::Timestamp(_, _)) => true,
        (DefaultScalar::List(_), DataType::List(_) | DataType::LargeList(_)) => true,
        (DefaultScalar::Struct(_), DataType::Struct(_)) => true,
        (DefaultScalar::Map(_), DataType::Map(_, _)) => true,
        _ => false,
    }
}

fn int_fits_target(v: i128, dt: &DataType) -> bool {
    match dt {
        DataType::Int8 => i8::try_from(v).is_ok(),
        DataType::Int16 => i16::try_from(v).is_ok(),
        DataType::Int32 => i32::try_from(v).is_ok(),
        DataType::Int64 => i64::try_from(v).is_ok(),
        DataType::UInt8 => u8::try_from(v).is_ok(),
        DataType::UInt16 => u16::try_from(v).is_ok(),
        DataType::UInt32 => u32::try_from(v).is_ok(),
        DataType::UInt64 => u64::try_from(v).is_ok(),
        _ => false,
    }
}

fn int_info(dt: &DataType) -> Option<(u8, bool)> {
    match dt {
        DataType::Int8 => Some((8, true)),
        DataType::Int16 => Some((16, true)),
        DataType::Int32 => Some((32, true)),
        DataType::Int64 => Some((64, true)),
        DataType::UInt8 => Some((8, false)),
        DataType::UInt16 => Some((16, false)),
        DataType::UInt32 => Some((32, false)),
        DataType::UInt64 => Some((64, false)),
        _ => None,
    }
}

fn finer_time_unit(a: TimeUnit, b: TimeUnit) -> TimeUnit {
    let rank = |u: TimeUnit| match u {
        TimeUnit::Second => 0,
        TimeUnit::Millisecond => 1,
        TimeUnit::Microsecond => 2,
        TimeUnit::Nanosecond => 3,
    };
    if rank(a) >= rank(b) { a } else { b }
}

fn widen_key_datatype(l_dt: &DataType, r_dt: &DataType) -> DataType {
    let l = normalize_export_datatype(l_dt);
    let r = normalize_export_datatype(r_dt);
    if l == r {
        return l;
    }
    match (&l, &r) {
        (DataType::Null, other) | (other, DataType::Null) => other.clone(),
        (DataType::Utf8, DataType::LargeUtf8) | (DataType::LargeUtf8, DataType::Utf8) => {
            DataType::LargeUtf8
        }
        (DataType::Binary, DataType::LargeBinary) | (DataType::LargeBinary, DataType::Binary) => {
            DataType::LargeBinary
        }
        (DataType::FixedSizeBinary(_), DataType::Binary)
        | (DataType::Binary, DataType::FixedSizeBinary(_)) => DataType::Binary,
        (DataType::FixedSizeBinary(_), DataType::LargeBinary)
        | (DataType::LargeBinary, DataType::FixedSizeBinary(_)) => DataType::LargeBinary,
        (DataType::FixedSizeBinary(_), DataType::FixedSizeBinary(_)) => DataType::Binary,
        (DataType::Date32, DataType::Date64) | (DataType::Date64, DataType::Date32) => {
            DataType::Date64
        }
        (DataType::Time32(u1), DataType::Time32(u2)) => DataType::Time32(finer_time_unit(*u1, *u2)),
        (DataType::Time32(_), DataType::Time64(u)) | (DataType::Time64(u), DataType::Time32(_)) => {
            DataType::Time64(*u)
        }
        (DataType::Time64(u1), DataType::Time64(u2)) => DataType::Time64(finer_time_unit(*u1, *u2)),
        (DataType::Timestamp(u1, tz1), DataType::Timestamp(u2, tz2)) => {
            let tz = if tz1 == tz2 { tz1.clone() } else { None };
            DataType::Timestamp(finer_time_unit(*u1, *u2), tz)
        }
        (DataType::Decimal128(p1, s1), DataType::Decimal128(p2, s2)) => {
            let max_s = (*s1).max(*s2);
            let int_digits = ((*p1 as i16 - *s1 as i16).max(*p2 as i16 - *s2 as i16)).max(0);
            let p = ((int_digits + max_s as i16).clamp(1, 38)) as u8;
            DataType::Decimal128(p, max_s)
        }
        (DataType::Float16, DataType::Float32) | (DataType::Float32, DataType::Float16) => {
            DataType::Float32
        }
        (DataType::Float16 | DataType::Float32, DataType::Float64)
        | (DataType::Float64, DataType::Float16 | DataType::Float32) => DataType::Float64,
        _ => {
            if let (Some((lw, ls)), Some((rw, rs))) = (int_info(&l), int_info(&r)) {
                match (ls, rs) {
                    (true, true) => match lw.max(rw) {
                        8 => DataType::Int8,
                        16 => DataType::Int16,
                        32 => DataType::Int32,
                        _ => DataType::Int64,
                    },
                    (false, false) => match lw.max(rw) {
                        8 => DataType::UInt8,
                        16 => DataType::UInt16,
                        32 => DataType::UInt32,
                        _ => DataType::UInt64,
                    },
                    (true, false) | (false, true) => {
                        let u_bits = if !ls { lw } else { rw };
                        let s_bits = if ls { lw } else { rw };
                        if u_bits < 64 {
                            match s_bits.max(u_bits * 2) {
                                16 => DataType::Int16,
                                32 => DataType::Int32,
                                _ => DataType::Int64,
                            }
                        } else {
                            DataType::Decimal128(20, 0)
                        }
                    }
                }
            } else {
                r
            }
        }
    }
}

fn hash_single_default_scalar(
    canonical_name: &str,
    scalar: &DefaultScalar,
    hasher: &mut ColumnarHasher,
) -> Result<u128> {
    let one_row = RecordBatch::try_new_with_options(
        Arc::new(Schema::empty()),
        Vec::new(),
        &RecordBatchOptions::new().with_row_count(Some(1)),
    )
    .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    let spec = ColumnHashSpec {
        canonical_name,
        input: ColumnInput::Default(scalar),
    };
    Ok(hasher.hash_columns_with_defaults(&one_row, &[spec])?[0])
}

pub(crate) fn hash_col_across_batches(
    batches: &[HydratedBatch],
    idx_map: &HashMap<(u32, u32), (usize, usize)>,
    canonical_name: &str,
    col_src: &ColumnAlignSource,
    loc_opts: &[Option<RowLoc>],
    hasher: &mut ColumnarHasher,
) -> Result<Vec<u128>> {
    if let ColumnAlignSource::Default(scalar) = col_src {
        let h = hash_single_default_scalar(canonical_name, scalar, hasher)?;
        return Ok(vec![h; loc_opts.len()]);
    }

    let mut per_batch: Vec<Vec<u128>> = Vec::with_capacity(batches.len());
    for hb in batches {
        let batch_schema = hb.batch.schema();
        let input = match col_src {
            ColumnAlignSource::Present { field_name, .. } => {
                match batch_schema.index_of(field_name) {
                    Ok(idx) => ColumnInput::BatchCol(idx),
                    Err(_) => ColumnInput::Default(&DefaultScalar::Null),
                }
            }
            ColumnAlignSource::Default(scalar) => ColumnInput::Default(scalar),
        };
        let spec = ColumnHashSpec {
            canonical_name,
            input,
        };
        let hashes = hasher.hash_columns_with_defaults(&hb.batch, &[spec])?;
        per_batch.push(hashes.to_vec());
    }

    let mut out = Vec::with_capacity(loc_opts.len());
    for loc_opt in loc_opts {
        match loc_opt {
            None => out.push(0),
            Some(loc) => {
                let &(b_idx, r_idx) =
                    idx_map
                        .get(&(loc.file_idx, loc.row_offset))
                        .ok_or_else(|| {
                            LakeDiffError::External(format!(
                                "hydrated batch missing row loc ({}, {})",
                                loc.file_idx, loc.row_offset
                            ))
                        })?;
                out.push(per_batch[b_idx][r_idx]);
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
enum CellSource<'a> {
    Null,
    Array { array: &'a dyn Array, row: usize },
    Scalar(&'a DefaultScalar),
}

pub(crate) fn gather_from_batches(
    batches: &[HydratedBatch],
    idx_map: &HashMap<(u32, u32), (usize, usize)>,
    col_src: &ColumnAlignSource,
    loc_opts: &[Option<RowLoc>],
    target_dt: &DataType,
) -> Result<ArrayRef> {
    let mut cells = Vec::with_capacity(loc_opts.len());
    match col_src {
        ColumnAlignSource::Present { field_name, .. } => {
            let batch_cols: Vec<Option<&ArrayRef>> = batches
                .iter()
                .map(|hb| hb.batch.column_by_name(field_name))
                .collect();
            for loc_opt in loc_opts {
                match loc_opt {
                    None => cells.push(CellSource::Null),
                    Some(loc) => {
                        let &(b_idx, r_idx) = idx_map
                            .get(&(loc.file_idx, loc.row_offset))
                            .ok_or_else(|| {
                                LakeDiffError::External(format!(
                                    "hydrated batch missing row loc ({}, {})",
                                    loc.file_idx, loc.row_offset
                                ))
                            })?;
                        match batch_cols[b_idx] {
                            Some(col) => cells.push(CellSource::Array {
                                array: col.as_ref(),
                                row: r_idx,
                            }),
                            None => cells.push(CellSource::Null),
                        }
                    }
                }
            }
        }
        ColumnAlignSource::Default(scalar) => {
            for loc_opt in loc_opts {
                if loc_opt.is_some() {
                    cells.push(CellSource::Scalar(scalar));
                } else {
                    cells.push(CellSource::Null);
                }
            }
        }
    }
    build_array_from_cells(&cells, target_dt)
}

fn unwrap_cell<'a>(cell: CellSource<'a>) -> CellSource<'a> {
    let mut cur = cell;
    for _ in 0..8 {
        match cur {
            CellSource::Array { array, row } => {
                if row >= array.len() || array.is_null(row) {
                    return CellSource::Null;
                }
                match array.data_type() {
                    DataType::Dictionary(k_dt, _) => match k_dt.as_ref() {
                        DataType::Int8 => cur = unwrap_dict::<Int8Type>(array, row),
                        DataType::Int16 => cur = unwrap_dict::<Int16Type>(array, row),
                        DataType::Int32 => cur = unwrap_dict::<Int32Type>(array, row),
                        DataType::Int64 => cur = unwrap_dict::<Int64Type>(array, row),
                        DataType::UInt8 => cur = unwrap_dict::<UInt8Type>(array, row),
                        DataType::UInt16 => cur = unwrap_dict::<UInt16Type>(array, row),
                        DataType::UInt32 => cur = unwrap_dict::<UInt32Type>(array, row),
                        DataType::UInt64 => cur = unwrap_dict::<UInt64Type>(array, row),
                        _ => return CellSource::Null,
                    },
                    DataType::RunEndEncoded(re_field, _) => match re_field.data_type() {
                        DataType::Int16 => cur = unwrap_ree::<Int16Type>(array, row),
                        DataType::Int32 => cur = unwrap_ree::<Int32Type>(array, row),
                        DataType::Int64 => cur = unwrap_ree::<Int64Type>(array, row),
                        _ => return CellSource::Null,
                    },
                    _ => return cur,
                }
            }
            CellSource::Scalar(DefaultScalar::Null) => return CellSource::Null,
            other => return other,
        }
    }
    cur
}

fn unwrap_dict<K: ArrowDictionaryKeyType>(array: &dyn Array, row: usize) -> CellSource<'_> {
    let Some(dict) = array.as_any().downcast_ref::<DictionaryArray<K>>() else {
        return CellSource::Null;
    };
    if dict.is_null(row) {
        return CellSource::Null;
    }
    let val_idx = dict.keys().value(row).as_usize();
    let values = dict.values();
    if val_idx >= values.len() || values.is_null(val_idx) {
        CellSource::Null
    } else {
        CellSource::Array {
            array: values.as_ref(),
            row: val_idx,
        }
    }
}

fn unwrap_ree<R: RunEndIndexType>(array: &dyn Array, row: usize) -> CellSource<'_> {
    let Some(ree) = array.as_any().downcast_ref::<RunArray<R>>() else {
        return CellSource::Null;
    };
    let phys_idx = ree.get_physical_index(row);
    let values = ree.values();
    if phys_idx >= values.len() || values.is_null(phys_idx) {
        CellSource::Null
    } else {
        CellSource::Array {
            array: values.as_ref(),
            row: phys_idx,
        }
    }
}

fn build_array_from_cells(cells: &[CellSource<'_>], target_dt: &DataType) -> Result<ArrayRef> {
    let len = cells.len();
    match target_dt {
        DataType::Null => Ok(Arc::new(NullArray::new(len))),
        DataType::Boolean => {
            let mut b = BooleanBuilder::with_capacity(len);
            for &c in cells {
                match unwrap_cell(c) {
                    CellSource::Null => b.append_null(),
                    CellSource::Scalar(DefaultScalar::Bool(v)) => b.append_value(*v),
                    CellSource::Array { array, row } => {
                        if let Some(a) = array.as_any().downcast_ref::<BooleanArray>() {
                            b.append_value(a.value(row));
                        } else {
                            return Err(type_mismatch_err(array.data_type(), target_dt));
                        }
                    }
                    CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, target_dt)),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Int8 => build_int_col::<Int8Type>(cells, target_dt, |v| i8::try_from(v).ok()),
        DataType::Int16 => build_int_col::<Int16Type>(cells, target_dt, |v| i16::try_from(v).ok()),
        DataType::Int32 => build_int_col::<Int32Type>(cells, target_dt, |v| i32::try_from(v).ok()),
        DataType::Int64 => build_int_col::<Int64Type>(cells, target_dt, |v| i64::try_from(v).ok()),
        DataType::UInt8 => build_int_col::<UInt8Type>(cells, target_dt, |v| u8::try_from(v).ok()),
        DataType::UInt16 => {
            build_int_col::<UInt16Type>(cells, target_dt, |v| u16::try_from(v).ok())
        }
        DataType::UInt32 => {
            build_int_col::<UInt32Type>(cells, target_dt, |v| u32::try_from(v).ok())
        }
        DataType::UInt64 => {
            build_int_col::<UInt64Type>(cells, target_dt, |v| u64::try_from(v).ok())
        }
        DataType::Float16 => build_float16_col(cells),
        DataType::Float32 => build_float32_col(cells),
        DataType::Float64 => build_float64_col(cells),
        DataType::Utf8 => build_utf8_col(cells),
        DataType::LargeUtf8 => build_large_utf8_col(cells),
        DataType::Binary => build_binary_col(cells),
        DataType::LargeBinary => build_large_binary_col(cells),
        DataType::FixedSizeBinary(byte_len) => build_fixed_binary_col(cells, *byte_len),
        DataType::Date32 => build_date32_col(cells),
        DataType::Date64 => build_date64_col(cells),
        DataType::Time32(unit) => build_time32_col(cells, *unit, target_dt),
        DataType::Time64(unit) => build_time64_col(cells, *unit, target_dt),
        DataType::Timestamp(unit, _) => build_timestamp_col(cells, *unit, target_dt),
        DataType::Duration(unit) => build_duration_col(cells, *unit, target_dt),
        DataType::Interval(unit) => build_interval_col(cells, *unit, target_dt),
        DataType::Decimal32(p, s) => build_decimal32_col(cells, *p, *s),
        DataType::Decimal64(p, s) => build_decimal64_col(cells, *p, *s),
        DataType::Decimal128(p, s) => build_decimal128_col(cells, *p, *s),
        DataType::Decimal256(p, s) => build_decimal256_col(cells, *p, *s),
        DataType::List(field) => build_list_col::<i32>(cells, field),
        DataType::LargeList(field) => build_list_col::<i64>(cells, field),
        DataType::FixedSizeList(field, size) => build_fixed_size_list_col(cells, field, *size),
        DataType::Struct(fields) => build_struct_col(cells, fields),
        DataType::Map(entry_field, sorted) => build_map_col(cells, entry_field, *sorted),
        other => Err(LakeDiffError::Unsupported(format!(
            "diff Parquet export does not support Arrow type {other:?}"
        ))),
    }
}

fn type_mismatch_err(actual: &DataType, target: &DataType) -> LakeDiffError {
    LakeDiffError::SchemaIncompatible(format!(
        "cannot convert Arrow value of type {actual:?} into export column type {target:?}"
    ))
}

fn scalar_mismatch_err(scalar: &DefaultScalar, target: &DataType) -> LakeDiffError {
    LakeDiffError::SchemaIncompatible(format!(
        "cannot convert DefaultScalar {scalar:?} into export column type {target:?}"
    ))
}

fn extract_int_i128(array: &dyn Array, row: usize) -> Option<i128> {
    match array.data_type() {
        DataType::Int8 => array
            .as_any()
            .downcast_ref::<Int8Array>()
            .map(|a| i128::from(a.value(row))),
        DataType::Int16 => array
            .as_any()
            .downcast_ref::<Int16Array>()
            .map(|a| i128::from(a.value(row))),
        DataType::Int32 => array
            .as_any()
            .downcast_ref::<Int32Array>()
            .map(|a| i128::from(a.value(row))),
        DataType::Int64 => array
            .as_any()
            .downcast_ref::<Int64Array>()
            .map(|a| i128::from(a.value(row))),
        DataType::UInt8 => array
            .as_any()
            .downcast_ref::<UInt8Array>()
            .map(|a| i128::from(a.value(row))),
        DataType::UInt16 => array
            .as_any()
            .downcast_ref::<UInt16Array>()
            .map(|a| i128::from(a.value(row))),
        DataType::UInt32 => array
            .as_any()
            .downcast_ref::<UInt32Array>()
            .map(|a| i128::from(a.value(row))),
        DataType::UInt64 => array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .map(|a| i128::from(a.value(row))),
        _ => None,
    }
}

fn build_int_col<T: ArrowPrimitiveType>(
    cells: &[CellSource<'_>],
    target_dt: &DataType,
    conv: impl Fn(i128) -> Option<T::Native>,
) -> Result<ArrayRef> {
    let mut b = PrimitiveBuilder::<T>::with_capacity(cells.len());
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::Int(v)) => {
                let n = conv(*v)
                    .ok_or_else(|| scalar_mismatch_err(&DefaultScalar::Int(*v), target_dt))?;
                b.append_value(n);
            }
            CellSource::Scalar(DefaultScalar::UInt(v)) => {
                let sv = i128::try_from(*v)
                    .map_err(|_| scalar_mismatch_err(&DefaultScalar::UInt(*v), target_dt))?;
                let n = conv(sv)
                    .ok_or_else(|| scalar_mismatch_err(&DefaultScalar::UInt(*v), target_dt))?;
                b.append_value(n);
            }
            CellSource::Array { array, row } => {
                let iv = extract_int_i128(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), target_dt))?;
                let n = conv(iv).ok_or_else(|| type_mismatch_err(array.data_type(), target_dt))?;
                b.append_value(n);
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, target_dt)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_float16_col(cells: &[CellSource<'_>]) -> Result<ArrayRef> {
    let mut b = PrimitiveBuilder::<Float16Type>::with_capacity(cells.len());
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Array { array, row } => {
                if let Some(a) = array.as_any().downcast_ref::<Float16Array>() {
                    b.append_value(a.value(row));
                } else {
                    return Err(type_mismatch_err(array.data_type(), &DataType::Float16));
                }
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, &DataType::Float16)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_float32_col(cells: &[CellSource<'_>]) -> Result<ArrayRef> {
    let mut b = PrimitiveBuilder::<Float32Type>::with_capacity(cells.len());
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::Float32(v)) => b.append_value(*v),
            CellSource::Array { array, row } => match array.data_type() {
                DataType::Float16 => {
                    if let Some(a) = array.as_any().downcast_ref::<Float16Array>() {
                        b.append_value(a.value(row).to_f32());
                    }
                }
                DataType::Float32 => {
                    if let Some(a) = array.as_any().downcast_ref::<Float32Array>() {
                        b.append_value(a.value(row));
                    }
                }
                _ => return Err(type_mismatch_err(array.data_type(), &DataType::Float32)),
            },
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, &DataType::Float32)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_float64_col(cells: &[CellSource<'_>]) -> Result<ArrayRef> {
    let mut b = PrimitiveBuilder::<Float64Type>::with_capacity(cells.len());
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::Float32(v)) => b.append_value(f64::from(*v)),
            CellSource::Scalar(DefaultScalar::Float64(v)) => b.append_value(*v),
            CellSource::Array { array, row } => match array.data_type() {
                DataType::Float16 => {
                    if let Some(a) = array.as_any().downcast_ref::<Float16Array>() {
                        b.append_value(f64::from(a.value(row).to_f32()));
                    }
                }
                DataType::Float32 => {
                    if let Some(a) = array.as_any().downcast_ref::<Float32Array>() {
                        b.append_value(f64::from(a.value(row)));
                    }
                }
                DataType::Float64 => {
                    if let Some(a) = array.as_any().downcast_ref::<Float64Array>() {
                        b.append_value(a.value(row));
                    }
                }
                _ => return Err(type_mismatch_err(array.data_type(), &DataType::Float64)),
            },
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, &DataType::Float64)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn extract_str(array: &dyn Array, row: usize) -> Option<&str> {
    match array.data_type() {
        DataType::Utf8 => array
            .as_any()
            .downcast_ref::<StringArray>()
            .map(|a| a.value(row)),
        DataType::LargeUtf8 => array
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .map(|a| a.value(row)),
        DataType::Utf8View => array
            .as_any()
            .downcast_ref::<StringViewArray>()
            .map(|a| a.value(row)),
        _ => None,
    }
}

fn build_utf8_col(cells: &[CellSource<'_>]) -> Result<ArrayRef> {
    let mut b = StringBuilder::with_capacity(cells.len(), cells.len() * 16);
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::String(s)) => b.append_value(s),
            CellSource::Array { array, row } => {
                let s = extract_str(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &DataType::Utf8))?;
                b.append_value(s);
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, &DataType::Utf8)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_large_utf8_col(cells: &[CellSource<'_>]) -> Result<ArrayRef> {
    let mut b = LargeStringBuilder::with_capacity(cells.len(), cells.len() * 16);
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::String(s)) => b.append_value(s),
            CellSource::Array { array, row } => {
                let s = extract_str(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &DataType::LargeUtf8))?;
                b.append_value(s);
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, &DataType::LargeUtf8)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn extract_bytes(array: &dyn Array, row: usize) -> Option<&[u8]> {
    match array.data_type() {
        DataType::Binary => array
            .as_any()
            .downcast_ref::<BinaryArray>()
            .map(|a| a.value(row)),
        DataType::LargeBinary => array
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .map(|a| a.value(row)),
        DataType::BinaryView => array
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .map(|a| a.value(row)),
        DataType::FixedSizeBinary(_) => array
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .map(|a| a.value(row)),
        _ => None,
    }
}

fn build_binary_col(cells: &[CellSource<'_>]) -> Result<ArrayRef> {
    let mut b = BinaryBuilder::with_capacity(cells.len(), cells.len() * 16);
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::Binary(v)) => b.append_value(v),
            CellSource::Array { array, row } => {
                let bytes = extract_bytes(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &DataType::Binary))?;
                b.append_value(bytes);
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, &DataType::Binary)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_large_binary_col(cells: &[CellSource<'_>]) -> Result<ArrayRef> {
    let mut b = LargeBinaryBuilder::with_capacity(cells.len(), cells.len() * 16);
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::Binary(v)) => b.append_value(v),
            CellSource::Array { array, row } => {
                let bytes = extract_bytes(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &DataType::LargeBinary))?;
                b.append_value(bytes);
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, &DataType::LargeBinary)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_fixed_binary_col(cells: &[CellSource<'_>], byte_len: i32) -> Result<ArrayRef> {
    let mut b = FixedSizeBinaryBuilder::with_capacity(cells.len(), byte_len);
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::Binary(v)) => b
                .append_value(v)
                .map_err(|e| LakeDiffError::Parquet(e.to_string()))?,
            CellSource::Array { array, row } => {
                let bytes = extract_bytes(array, row).ok_or_else(|| {
                    type_mismatch_err(array.data_type(), &DataType::FixedSizeBinary(byte_len))
                })?;
                b.append_value(bytes)
                    .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
            }
            CellSource::Scalar(s) => {
                return Err(scalar_mismatch_err(s, &DataType::FixedSizeBinary(byte_len)));
            }
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_date32_col(cells: &[CellSource<'_>]) -> Result<ArrayRef> {
    let mut b = PrimitiveBuilder::<Date32Type>::with_capacity(cells.len());
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::DateDays(d)) => {
                let d32 = i32::try_from(*d).map_err(|_| {
                    scalar_mismatch_err(&DefaultScalar::DateDays(*d), &DataType::Date32)
                })?;
                b.append_value(d32);
            }
            CellSource::Array { array, row } => {
                if let Some(a) = array.as_any().downcast_ref::<Date32Array>() {
                    b.append_value(a.value(row));
                } else {
                    return Err(type_mismatch_err(array.data_type(), &DataType::Date32));
                }
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, &DataType::Date32)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_date64_col(cells: &[CellSource<'_>]) -> Result<ArrayRef> {
    let mut b = PrimitiveBuilder::<Date64Type>::with_capacity(cells.len());
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::DateDays(d)) => {
                b.append_value(d.saturating_mul(86_400_000));
            }
            CellSource::Array { array, row } => match array.data_type() {
                DataType::Date64 => {
                    if let Some(a) = array.as_any().downcast_ref::<Date64Array>() {
                        b.append_value(a.value(row));
                    }
                }
                DataType::Date32 => {
                    if let Some(a) = array.as_any().downcast_ref::<Date32Array>() {
                        b.append_value(i64::from(a.value(row)).saturating_mul(86_400_000));
                    }
                }
                _ => return Err(type_mismatch_err(array.data_type(), &DataType::Date64)),
            },
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, &DataType::Date64)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn time_unit_scale_ns(unit: TimeUnit) -> i128 {
    match unit {
        TimeUnit::Second => 1_000_000_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    }
}

fn convert_time_unit(val: i128, from: TimeUnit, to: TimeUnit) -> Option<i64> {
    let from_ns = time_unit_scale_ns(from);
    let to_ns = time_unit_scale_ns(to);
    if from_ns >= to_ns {
        i64::try_from(val.checked_mul(from_ns / to_ns)?).ok()
    } else {
        i64::try_from(val / (to_ns / from_ns)).ok()
    }
}

fn extract_time_value_and_unit(array: &dyn Array, row: usize) -> Option<(i128, TimeUnit)> {
    match array.data_type() {
        DataType::Time32(TimeUnit::Second) => array
            .as_any()
            .downcast_ref::<PrimitiveArray<Time32SecondType>>()
            .map(|a| (i128::from(a.value(row)), TimeUnit::Second)),
        DataType::Time32(TimeUnit::Millisecond) => array
            .as_any()
            .downcast_ref::<PrimitiveArray<Time32MillisecondType>>()
            .map(|a| (i128::from(a.value(row)), TimeUnit::Millisecond)),
        DataType::Time64(TimeUnit::Microsecond) => array
            .as_any()
            .downcast_ref::<PrimitiveArray<Time64MicrosecondType>>()
            .map(|a| (i128::from(a.value(row)), TimeUnit::Microsecond)),
        DataType::Time64(TimeUnit::Nanosecond) => array
            .as_any()
            .downcast_ref::<PrimitiveArray<Time64NanosecondType>>()
            .map(|a| (i128::from(a.value(row)), TimeUnit::Nanosecond)),
        _ => None,
    }
}

fn build_time32_col(
    cells: &[CellSource<'_>],
    unit: TimeUnit,
    target_dt: &DataType,
) -> Result<ArrayRef> {
    match unit {
        TimeUnit::Second => build_time32_typed::<Time32SecondType>(cells, unit, target_dt),
        TimeUnit::Millisecond => {
            build_time32_typed::<Time32MillisecondType>(cells, unit, target_dt)
        }
        _ => Err(LakeDiffError::Unsupported(format!(
            "invalid Time32 unit {unit:?}"
        ))),
    }
}

fn build_time32_typed<T: ArrowPrimitiveType<Native = i32>>(
    cells: &[CellSource<'_>],
    unit: TimeUnit,
    target_dt: &DataType,
) -> Result<ArrayRef> {
    let mut b = PrimitiveBuilder::<T>::with_capacity(cells.len());
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Array { array, row } => {
                let (val, from_u) = extract_time_value_and_unit(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), target_dt))?;
                let scaled = convert_time_unit(val, from_u, unit)
                    .and_then(|v| i32::try_from(v).ok())
                    .ok_or_else(|| type_mismatch_err(array.data_type(), target_dt))?;
                b.append_value(scaled);
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, target_dt)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_time64_col(
    cells: &[CellSource<'_>],
    unit: TimeUnit,
    target_dt: &DataType,
) -> Result<ArrayRef> {
    match unit {
        TimeUnit::Microsecond => {
            build_time64_typed::<Time64MicrosecondType>(cells, unit, target_dt)
        }
        TimeUnit::Nanosecond => build_time64_typed::<Time64NanosecondType>(cells, unit, target_dt),
        _ => Err(LakeDiffError::Unsupported(format!(
            "invalid Time64 unit {unit:?}"
        ))),
    }
}

fn build_time64_typed<T: ArrowPrimitiveType<Native = i64>>(
    cells: &[CellSource<'_>],
    unit: TimeUnit,
    target_dt: &DataType,
) -> Result<ArrayRef> {
    let mut b = PrimitiveBuilder::<T>::with_capacity(cells.len());
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Array { array, row } => {
                let (val, from_u) = extract_time_value_and_unit(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), target_dt))?;
                let scaled = convert_time_unit(val, from_u, unit)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), target_dt))?;
                b.append_value(scaled);
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, target_dt)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn extract_timestamp_and_unit(array: &dyn Array, row: usize) -> Option<(i128, TimeUnit)> {
    match array.data_type() {
        DataType::Timestamp(TimeUnit::Second, _) => array
            .as_any()
            .downcast_ref::<PrimitiveArray<TimestampSecondType>>()
            .map(|a| (i128::from(a.value(row)), TimeUnit::Second)),
        DataType::Timestamp(TimeUnit::Millisecond, _) => array
            .as_any()
            .downcast_ref::<PrimitiveArray<TimestampMillisecondType>>()
            .map(|a| (i128::from(a.value(row)), TimeUnit::Millisecond)),
        DataType::Timestamp(TimeUnit::Microsecond, _) => array
            .as_any()
            .downcast_ref::<PrimitiveArray<TimestampMicrosecondType>>()
            .map(|a| (i128::from(a.value(row)), TimeUnit::Microsecond)),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => array
            .as_any()
            .downcast_ref::<PrimitiveArray<TimestampNanosecondType>>()
            .map(|a| (i128::from(a.value(row)), TimeUnit::Nanosecond)),
        _ => None,
    }
}

fn build_timestamp_col(
    cells: &[CellSource<'_>],
    unit: TimeUnit,
    target_dt: &DataType,
) -> Result<ArrayRef> {
    match unit {
        TimeUnit::Second => build_ts_typed::<TimestampSecondType>(cells, unit, target_dt),
        TimeUnit::Millisecond => build_ts_typed::<TimestampMillisecondType>(cells, unit, target_dt),
        TimeUnit::Microsecond => build_ts_typed::<TimestampMicrosecondType>(cells, unit, target_dt),
        TimeUnit::Nanosecond => build_ts_typed::<TimestampNanosecondType>(cells, unit, target_dt),
    }
}

fn build_ts_typed<T: ArrowPrimitiveType<Native = i64>>(
    cells: &[CellSource<'_>],
    unit: TimeUnit,
    target_dt: &DataType,
) -> Result<ArrayRef> {
    let mut b = PrimitiveBuilder::<T>::with_capacity(cells.len()).with_data_type(target_dt.clone());
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::TimestampNs { nanos, .. }) => {
                let scaled =
                    convert_time_unit(*nanos, TimeUnit::Nanosecond, unit).ok_or_else(|| {
                        scalar_mismatch_err(
                            &DefaultScalar::TimestampNs {
                                nanos: *nanos,
                                tz: TzKind::UtcInstant,
                            },
                            target_dt,
                        )
                    })?;
                b.append_value(scaled);
            }
            CellSource::Array { array, row } => {
                let (val, from_u) = extract_timestamp_and_unit(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), target_dt))?;
                let scaled = convert_time_unit(val, from_u, unit)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), target_dt))?;
                b.append_value(scaled);
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, target_dt)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_duration_col(
    cells: &[CellSource<'_>],
    unit: TimeUnit,
    target_dt: &DataType,
) -> Result<ArrayRef> {
    match unit {
        TimeUnit::Second => build_prim_exact::<DurationSecondType>(cells, target_dt),
        TimeUnit::Millisecond => build_prim_exact::<DurationMillisecondType>(cells, target_dt),
        TimeUnit::Microsecond => build_prim_exact::<DurationMicrosecondType>(cells, target_dt),
        TimeUnit::Nanosecond => build_prim_exact::<DurationNanosecondType>(cells, target_dt),
    }
}

fn build_interval_col(
    cells: &[CellSource<'_>],
    unit: IntervalUnit,
    target_dt: &DataType,
) -> Result<ArrayRef> {
    match unit {
        IntervalUnit::YearMonth => build_prim_exact::<IntervalYearMonthType>(cells, target_dt),
        IntervalUnit::DayTime => build_prim_exact::<IntervalDayTimeType>(cells, target_dt),
        IntervalUnit::MonthDayNano => {
            build_prim_exact::<IntervalMonthDayNanoType>(cells, target_dt)
        }
    }
}

fn build_prim_exact<T: ArrowPrimitiveType>(
    cells: &[CellSource<'_>],
    target_dt: &DataType,
) -> Result<ArrayRef> {
    let mut b = PrimitiveBuilder::<T>::with_capacity(cells.len());
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Array { array, row } => {
                if let Some(a) = array.as_any().downcast_ref::<PrimitiveArray<T>>() {
                    b.append_value(a.value(row));
                } else {
                    return Err(type_mismatch_err(array.data_type(), target_dt));
                }
            }
            CellSource::Scalar(s) => return Err(scalar_mismatch_err(s, target_dt)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn rescale_i256(val: i256, from_scale: i8, to_scale: i8) -> Option<i256> {
    if from_scale == to_scale {
        return Some(val);
    }
    let diff = i16::from(to_scale) - i16::from(from_scale);
    let ten = i256::from_i128(10);
    if diff > 0 {
        let mut cur = val;
        for _ in 0..diff {
            cur = cur.checked_mul(ten)?;
        }
        Some(cur)
    } else {
        let mut cur = val;
        for _ in 0..(-diff) {
            cur = cur.checked_div(ten)?;
        }
        Some(cur)
    }
}

fn extract_decimal_i256(array: &dyn Array, row: usize) -> Option<(i256, i8)> {
    match array.data_type() {
        DataType::Decimal32(_, s) => array
            .as_any()
            .downcast_ref::<Decimal32Array>()
            .map(|a| (i256::from_i128(i128::from(a.value(row))), *s)),
        DataType::Decimal64(_, s) => array
            .as_any()
            .downcast_ref::<Decimal64Array>()
            .map(|a| (i256::from_i128(i128::from(a.value(row))), *s)),
        DataType::Decimal128(_, s) => array
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .map(|a| (i256::from_i128(a.value(row)), *s)),
        DataType::Decimal256(_, s) => array
            .as_any()
            .downcast_ref::<Decimal256Array>()
            .map(|a| (a.value(row), *s)),
        _ => None,
    }
}

fn build_decimal32_col(cells: &[CellSource<'_>], p: u8, s: i8) -> Result<ArrayRef> {
    let target_dt = DataType::Decimal32(p, s);
    let mut b = Decimal32Builder::with_capacity(cells.len())
        .with_precision_and_scale(p, s)
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Array { array, row } => {
                let (v, from_s) = extract_decimal_i256(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &target_dt))?;
                let rescaled = rescale_i256(v, from_s, s)
                    .and_then(|x| x.to_i128())
                    .and_then(|x| i32::try_from(x).ok())
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &target_dt))?;
                b.append_value(rescaled);
            }
            CellSource::Scalar(sc) => return Err(scalar_mismatch_err(sc, &target_dt)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_decimal64_col(cells: &[CellSource<'_>], p: u8, s: i8) -> Result<ArrayRef> {
    let target_dt = DataType::Decimal64(p, s);
    let mut b = Decimal64Builder::with_capacity(cells.len())
        .with_precision_and_scale(p, s)
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Array { array, row } => {
                let (v, from_s) = extract_decimal_i256(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &target_dt))?;
                let rescaled = rescale_i256(v, from_s, s)
                    .and_then(|x| x.to_i128())
                    .and_then(|x| i64::try_from(x).ok())
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &target_dt))?;
                b.append_value(rescaled);
            }
            CellSource::Scalar(sc) => return Err(scalar_mismatch_err(sc, &target_dt)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_decimal128_col(cells: &[CellSource<'_>], p: u8, s: i8) -> Result<ArrayRef> {
    let target_dt = DataType::Decimal128(p, s);
    let mut b = Decimal128Builder::with_capacity(cells.len())
        .with_precision_and_scale(p, s)
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::Decimal { unscaled, scale }) => {
                let rescaled = rescale_i256(*unscaled, *scale, s)
                    .and_then(|x| x.to_i128())
                    .ok_or_else(|| {
                        scalar_mismatch_err(
                            &DefaultScalar::Decimal {
                                unscaled: *unscaled,
                                scale: *scale,
                            },
                            &target_dt,
                        )
                    })?;
                b.append_value(rescaled);
            }
            CellSource::Scalar(DefaultScalar::Int(v)) => {
                let rescaled = rescale_i256(i256::from_i128(*v), 0, s)
                    .and_then(|x| x.to_i128())
                    .ok_or_else(|| scalar_mismatch_err(&DefaultScalar::Int(*v), &target_dt))?;
                b.append_value(rescaled);
            }
            CellSource::Scalar(DefaultScalar::UInt(v)) => {
                let sv = i128::try_from(*v)
                    .map_err(|_| scalar_mismatch_err(&DefaultScalar::UInt(*v), &target_dt))?;
                let rescaled = rescale_i256(i256::from_i128(sv), 0, s)
                    .and_then(|x| x.to_i128())
                    .ok_or_else(|| scalar_mismatch_err(&DefaultScalar::UInt(*v), &target_dt))?;
                b.append_value(rescaled);
            }
            CellSource::Array { array, row } => {
                let (v, from_s) = if let Some((dv, ds)) = extract_decimal_i256(array, row) {
                    (dv, ds)
                } else if let Some(iv) = extract_int_i128(array, row) {
                    (i256::from_i128(iv), 0)
                } else {
                    return Err(type_mismatch_err(array.data_type(), &target_dt));
                };
                let rescaled = rescale_i256(v, from_s, s)
                    .and_then(|x| x.to_i128())
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &target_dt))?;
                b.append_value(rescaled);
            }
            CellSource::Scalar(sc) => return Err(scalar_mismatch_err(sc, &target_dt)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_decimal256_col(cells: &[CellSource<'_>], p: u8, s: i8) -> Result<ArrayRef> {
    let target_dt = DataType::Decimal256(p, s);
    let mut b = Decimal256Builder::with_capacity(cells.len())
        .with_precision_and_scale(p, s)
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => b.append_null(),
            CellSource::Scalar(DefaultScalar::Decimal { unscaled, scale }) => {
                let rescaled = rescale_i256(*unscaled, *scale, s).ok_or_else(|| {
                    scalar_mismatch_err(
                        &DefaultScalar::Decimal {
                            unscaled: *unscaled,
                            scale: *scale,
                        },
                        &target_dt,
                    )
                })?;
                b.append_value(rescaled);
            }
            CellSource::Array { array, row } => {
                let (v, from_s) = extract_decimal_i256(array, row)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &target_dt))?;
                let rescaled = rescale_i256(v, from_s, s)
                    .ok_or_else(|| type_mismatch_err(array.data_type(), &target_dt))?;
                b.append_value(rescaled);
            }
            CellSource::Scalar(sc) => return Err(scalar_mismatch_err(sc, &target_dt)),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn build_list_col<O: OffsetSizeTrait>(
    cells: &[CellSource<'_>],
    item_field: &Arc<Field>,
) -> Result<ArrayRef> {
    let norm_field = Arc::new(normalize_export_field(item_field));
    let mut nulls = NullBufferBuilder::new(cells.len());
    let mut offsets: Vec<O> = Vec::with_capacity(cells.len() + 1);
    let mut cur_offset = 0usize;
    offsets.push(O::zero());
    let mut child_cells: Vec<CellSource<'_>> = Vec::new();

    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => {
                nulls.append_null();
                offsets
                    .push(O::from_usize(cur_offset).ok_or_else(|| {
                        LakeDiffError::Parquet("list offset overflow".to_owned())
                    })?);
            }
            CellSource::Scalar(DefaultScalar::List(items)) => {
                nulls.append_non_null();
                for item in items {
                    child_cells.push(CellSource::Scalar(item));
                }
                cur_offset += items.len();
                offsets
                    .push(O::from_usize(cur_offset).ok_or_else(|| {
                        LakeDiffError::Parquet("list offset overflow".to_owned())
                    })?);
            }
            CellSource::Array { array, row } => {
                nulls.append_non_null();
                let (values_arr, start, count) = extract_list_slice(array, row)?;
                for i in 0..count {
                    child_cells.push(CellSource::Array {
                        array: values_arr,
                        row: start + i,
                    });
                }
                cur_offset += count;
                offsets
                    .push(O::from_usize(cur_offset).ok_or_else(|| {
                        LakeDiffError::Parquet("list offset overflow".to_owned())
                    })?);
            }
            CellSource::Scalar(s) => {
                return Err(scalar_mismatch_err(
                    s,
                    &DataType::List(Arc::clone(&norm_field)),
                ));
            }
        }
    }

    let values = build_array_from_cells(&child_cells, norm_field.data_type())?;
    let offset_buf = OffsetBuffer::new(ScalarBuffer::from(offsets));
    let arr = GenericListArray::<O>::try_new(norm_field, offset_buf, values, nulls.finish())
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    Ok(Arc::new(arr))
}

fn extract_list_slice(array: &dyn Array, row: usize) -> Result<(&dyn Array, usize, usize)> {
    match array.data_type() {
        DataType::List(_) => {
            let a = array
                .as_any()
                .downcast_ref::<ListArray>()
                .ok_or_else(|| LakeDiffError::Parquet("expected ListArray".to_owned()))?;
            let offsets = a.offsets();
            let start = offsets[row].as_usize();
            let end = offsets[row + 1].as_usize();
            Ok((a.values().as_ref(), start, end.saturating_sub(start)))
        }
        DataType::LargeList(_) => {
            let a = array
                .as_any()
                .downcast_ref::<LargeListArray>()
                .ok_or_else(|| LakeDiffError::Parquet("expected LargeListArray".to_owned()))?;
            let offsets = a.offsets();
            let start = offsets[row].as_usize();
            let end = offsets[row + 1].as_usize();
            Ok((a.values().as_ref(), start, end.saturating_sub(start)))
        }
        DataType::ListView(_) => {
            let a = array
                .as_any()
                .downcast_ref::<GenericListViewArray<i32>>()
                .ok_or_else(|| LakeDiffError::Parquet("expected ListViewArray".to_owned()))?;
            let start = a.offsets()[row].as_usize();
            let count = a.sizes()[row].as_usize();
            Ok((a.values().as_ref(), start, count))
        }
        DataType::LargeListView(_) => {
            let a = array
                .as_any()
                .downcast_ref::<GenericListViewArray<i64>>()
                .ok_or_else(|| LakeDiffError::Parquet("expected LargeListViewArray".to_owned()))?;
            let start = a.offsets()[row].as_usize();
            let count = a.sizes()[row].as_usize();
            Ok((a.values().as_ref(), start, count))
        }
        DataType::FixedSizeList(_, n) => {
            let a = array
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or_else(|| LakeDiffError::Parquet("expected FixedSizeListArray".to_owned()))?;
            let count = usize::try_from(*n).unwrap_or(0);
            Ok((a.values().as_ref(), row * count, count))
        }
        other => Err(type_mismatch_err(
            other,
            &DataType::List(Arc::new(Field::new("item", DataType::Null, true))),
        )),
    }
}

fn build_fixed_size_list_col(
    cells: &[CellSource<'_>],
    item_field: &Arc<Field>,
    size: i32,
) -> Result<ArrayRef> {
    let norm_field = Arc::new(normalize_export_field(item_field));
    let count = usize::try_from(size)
        .map_err(|_| LakeDiffError::Parquet(format!("invalid FixedSizeList size {size}")))?;
    let mut nulls = NullBufferBuilder::new(cells.len());
    let mut child_cells = Vec::with_capacity(cells.len() * count);

    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => {
                nulls.append_null();
                for _ in 0..count {
                    child_cells.push(CellSource::Null);
                }
            }
            CellSource::Array { array, row } => {
                nulls.append_non_null();
                let a = array
                    .as_any()
                    .downcast_ref::<FixedSizeListArray>()
                    .ok_or_else(|| {
                        type_mismatch_err(
                            array.data_type(),
                            &DataType::FixedSizeList(Arc::clone(&norm_field), size),
                        )
                    })?;
                let values = a.values();
                let start = row * count;
                for i in 0..count {
                    child_cells.push(CellSource::Array {
                        array: values.as_ref(),
                        row: start + i,
                    });
                }
            }
            CellSource::Scalar(s) => {
                return Err(scalar_mismatch_err(
                    s,
                    &DataType::FixedSizeList(Arc::clone(&norm_field), size),
                ));
            }
        }
    }

    let values = build_array_from_cells(&child_cells, norm_field.data_type())?;
    let arr = FixedSizeListArray::try_new(norm_field, size, values, nulls.finish())
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    Ok(Arc::new(arr))
}

fn build_struct_col(cells: &[CellSource<'_>], fields: &Fields) -> Result<ArrayRef> {
    let norm_fields: Fields = Fields::from(
        fields
            .iter()
            .map(|f| normalize_export_field(f))
            .collect::<Vec<_>>(),
    );
    let mut nulls = NullBufferBuilder::new(cells.len());
    let mut per_field_cells: Vec<Vec<CellSource<'_>>> =
        vec![Vec::with_capacity(cells.len()); norm_fields.len()];

    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => {
                nulls.append_null();
                for col_cells in &mut per_field_cells {
                    col_cells.push(CellSource::Null);
                }
            }
            CellSource::Scalar(DefaultScalar::Struct(s_fields)) => {
                nulls.append_non_null();
                for (f_idx, f) in norm_fields.iter().enumerate() {
                    let found = s_fields
                        .iter()
                        .find(|(name, _)| name == f.name())
                        .map(|(_, val)| val);
                    match found {
                        Some(val) => per_field_cells[f_idx].push(CellSource::Scalar(val)),
                        None => per_field_cells[f_idx].push(CellSource::Null),
                    }
                }
            }
            CellSource::Array { array, row } => {
                nulls.append_non_null();
                let sa = array
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .ok_or_else(|| {
                        type_mismatch_err(array.data_type(), &DataType::Struct(norm_fields.clone()))
                    })?;
                for (f_idx, f) in norm_fields.iter().enumerate() {
                    match sa.column_by_name(f.name()) {
                        Some(col) => per_field_cells[f_idx].push(CellSource::Array {
                            array: col.as_ref(),
                            row,
                        }),
                        None => per_field_cells[f_idx].push(CellSource::Null),
                    }
                }
            }
            CellSource::Scalar(s) => {
                return Err(scalar_mismatch_err(
                    s,
                    &DataType::Struct(norm_fields.clone()),
                ));
            }
        }
    }

    let mut child_arrays = Vec::with_capacity(norm_fields.len());
    for (f_idx, f) in norm_fields.iter().enumerate() {
        child_arrays.push(build_array_from_cells(
            &per_field_cells[f_idx],
            f.data_type(),
        )?);
    }

    let arr = StructArray::try_new(norm_fields, child_arrays, nulls.finish())
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    Ok(Arc::new(arr))
}

fn build_map_col(
    cells: &[CellSource<'_>],
    entry_field: &Arc<Field>,
    sorted: bool,
) -> Result<ArrayRef> {
    let norm_entry = Arc::new(normalize_export_field(entry_field));
    let DataType::Struct(entry_fields) = norm_entry.data_type() else {
        return Err(LakeDiffError::Parquet(
            "Map entry field must be Struct".to_owned(),
        ));
    };
    if entry_fields.len() != 2 {
        return Err(LakeDiffError::Parquet(
            "Map entry Struct must have 2 fields".to_owned(),
        ));
    }
    let key_dt = entry_fields[0].data_type();
    let val_dt = entry_fields[1].data_type();

    let mut nulls = NullBufferBuilder::new(cells.len());
    let mut offsets: Vec<i32> = Vec::with_capacity(cells.len() + 1);
    let mut cur_offset = 0usize;
    offsets.push(0);
    let mut k_cells: Vec<CellSource<'_>> = Vec::new();
    let mut v_cells: Vec<CellSource<'_>> = Vec::new();

    for &c in cells {
        match unwrap_cell(c) {
            CellSource::Null => {
                nulls.append_null();
                offsets.push(
                    i32::try_from(cur_offset)
                        .map_err(|_| LakeDiffError::Parquet("map offset overflow".to_owned()))?,
                );
            }
            CellSource::Scalar(DefaultScalar::Map(entries)) => {
                nulls.append_non_null();
                for (k, v) in entries {
                    k_cells.push(CellSource::Scalar(k));
                    v_cells.push(CellSource::Scalar(v));
                }
                cur_offset += entries.len();
                offsets.push(
                    i32::try_from(cur_offset)
                        .map_err(|_| LakeDiffError::Parquet("map offset overflow".to_owned()))?,
                );
            }
            CellSource::Array { array, row } => {
                nulls.append_non_null();
                let ma = array.as_any().downcast_ref::<MapArray>().ok_or_else(|| {
                    type_mismatch_err(
                        array.data_type(),
                        &DataType::Map(Arc::clone(&norm_entry), sorted),
                    )
                })?;
                let ma_offsets = ma.offsets();
                let start = ma_offsets[row].as_usize();
                let end = ma_offsets[row + 1].as_usize();
                let keys_arr = ma.keys();
                let vals_arr = ma.values();
                for i in start..end {
                    k_cells.push(CellSource::Array {
                        array: keys_arr.as_ref(),
                        row: i,
                    });
                    v_cells.push(CellSource::Array {
                        array: vals_arr.as_ref(),
                        row: i,
                    });
                }
                cur_offset += end.saturating_sub(start);
                offsets.push(
                    i32::try_from(cur_offset)
                        .map_err(|_| LakeDiffError::Parquet("map offset overflow".to_owned()))?,
                );
            }
            CellSource::Scalar(s) => {
                return Err(scalar_mismatch_err(
                    s,
                    &DataType::Map(Arc::clone(&norm_entry), sorted),
                ));
            }
        }
    }

    let keys_arr = build_array_from_cells(&k_cells, key_dt)?;
    let vals_arr = build_array_from_cells(&v_cells, val_dt)?;
    let entries_struct = StructArray::try_new(entry_fields.clone(), vec![keys_arr, vals_arr], None)
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    let offset_buf = OffsetBuffer::new(ScalarBuffer::from(offsets));
    let arr = MapArray::try_new(
        norm_entry,
        offset_buf,
        entries_struct,
        nulls.finish(),
        sorted,
    )
    .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    Ok(Arc::new(arr))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use arrow_array::{
        Decimal128Array, Float64Array, Int32Array, Int64Array, TimestampMicrosecondArray,
    };
    use lakediff_core::schema::{SchemaAlignOptions, SchemaMode, align_schemas};
    use lakediff_source::LocalParquetSource;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::TempDir;

    fn write_parquet_file(path: &Path, batch: &RecordBatch) {
        let file = File::create(path).expect("create parquet");
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).expect("arrow writer");
        writer.write(batch).expect("write batch");
        writer.close().expect("close writer");
    }

    fn read_all_parquet_batches(path: &Path) -> (SchemaRef, Vec<RecordBatch>, Option<Compression>) {
        let file = File::open(path).expect("open exported parquet");
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("reader builder");
        let meta = builder.metadata().clone();
        let compression = meta
            .row_groups()
            .first()
            .and_then(|rg| rg.columns().first())
            .map(|c| c.compression());
        let schema = builder.schema().clone();
        let reader = builder.build().expect("build reader");
        let batches: Vec<RecordBatch> = reader
            .collect::<std::result::Result<Vec<_>, _>>()
            .expect("read batches");
        (schema, batches, compression)
    }

    #[tokio::test]
    async fn export_mixed_added_removed_modified_typed_and_zstd() {
        let dir = TempDir::new().expect("tempdir");
        let left_path = dir.path().join("left.parquet");
        let right_path = dir.path().join("right.parquet");
        let out_path = dir.path().join("nested").join("diff.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, true),
            Field::new("amt", DataType::Decimal128(10, 2), true),
            Field::new("active", DataType::Boolean, true),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
            Field::new("note", DataType::Utf8, true),
        ]));

        // Left: id 1 (will be removed), id 2 (will be modified), id 3 (unchanged)
        let left_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float64Array::from(vec![Some(10.0), Some(20.0), Some(30.0)])),
                Arc::new(
                    Decimal128Array::from(vec![Some(100), Some(200), Some(300)])
                        .with_precision_and_scale(10, 2)
                        .expect("dec"),
                ),
                Arc::new(BooleanArray::from(vec![
                    Some(true),
                    Some(false),
                    Some(true),
                ])),
                Arc::new(
                    TimestampMicrosecondArray::from(vec![Some(1_000), Some(2_000), Some(3_000)])
                        .with_timezone("UTC"),
                ),
                Arc::new(StringArray::from(vec![
                    Some("old1"),
                    Some("old2"),
                    Some("same"),
                ])),
            ],
        )
        .expect("left batch");

        // Right: id 2 (modified score & note), id 3 (unchanged), id 4 (added)
        let right_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![2, 3, 4])),
                Arc::new(Float64Array::from(vec![Some(25.5), Some(30.0), Some(40.0)])),
                Arc::new(
                    Decimal128Array::from(vec![Some(200), Some(300), Some(400)])
                        .with_precision_and_scale(10, 2)
                        .expect("dec"),
                ),
                Arc::new(BooleanArray::from(vec![Some(false), Some(true), None])),
                Arc::new(
                    TimestampMicrosecondArray::from(vec![Some(2_000), Some(3_000), Some(4_000)])
                        .with_timezone("UTC"),
                ),
                Arc::new(StringArray::from(vec![
                    Some("new2"),
                    Some("same"),
                    Some("add4"),
                ])),
            ],
        )
        .expect("right batch");

        write_parquet_file(&left_path, &left_batch);
        write_parquet_file(&right_path, &right_batch);

        let left_src =
            LocalParquetSource::new(left_path.to_string_lossy().into_owned(), &left_path)
                .expect("open left");
        let right_src =
            LocalParquetSource::new(right_path.to_string_lossy().into_owned(), &right_path)
                .expect("open right");

        let plan = align_schemas(
            &schema,
            &schema,
            &["id".to_owned()],
            &SchemaAlignOptions::default(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .expect("align");

        let added = vec![RowLoc {
            file_idx: 0,
            row_offset: 2,
        }];
        let removed = vec![ExportRemovedRow {
            loc: Some(RowLoc {
                file_idx: 0,
                row_offset: 0,
            }),
            pk_hash: 0x1111,
        }];
        let modified = vec![ExportModifiedPair {
            left: RowLoc {
                file_idx: 0,
                row_offset: 1,
            },
            right: RowLoc {
                file_idx: 0,
                row_offset: 0,
            },
        }];

        let budget = MemoryBudget::new(64 * 1024 * 1024);
        let exported = write_diff_parquet(
            &out_path,
            Some(&left_src),
            &right_src,
            Some(&schema),
            &schema,
            &plan,
            &added,
            &removed,
            &modified,
            &budget,
            128,
        )
        .await
        .expect("write_diff_parquet");

        assert_eq!(exported, 3);

        let (out_schema, batches, compression) = read_all_parquet_batches(&out_path);
        assert!(matches!(compression, Some(Compression::ZSTD(_))));
        assert_eq!(out_schema.field(0).name(), "_diff_kind");
        assert_eq!(out_schema.field(1).name(), "_changed_columns");
        assert_eq!(out_schema.field(2).name(), "id");
        assert!(out_schema.field(2).is_nullable());
        assert_eq!(out_schema.field(3).name(), "_pk_hash");
        assert!(out_schema.field(3).is_nullable());
        assert_eq!(
            out_schema
                .field_with_name("left__score")
                .expect("left__score")
                .data_type(),
            &DataType::Float64
        );
        assert_eq!(
            out_schema
                .field_with_name("right__amt")
                .expect("right__amt")
                .data_type(),
            &DataType::Decimal128(10, 2)
        );

        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 3);

        let b = &batches[0];
        let kinds = b
            .column_by_name("_diff_kind")
            .expect("_diff_kind")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");
        let changed = b
            .column_by_name("_changed_columns")
            .expect("_changed_columns")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");
        let ids = b
            .column_by_name("id")
            .expect("id")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("i64");
        let pk_hashes = b
            .column_by_name("_pk_hash")
            .expect("_pk_hash")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");
        let l_scores = b
            .column_by_name("left__score")
            .expect("left__score")
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("f64");
        let r_scores = b
            .column_by_name("right__score")
            .expect("right__score")
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("f64");
        let l_notes = b
            .column_by_name("left__note")
            .expect("left__note")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");
        let r_notes = b
            .column_by_name("right__note")
            .expect("right__note")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");

        // Row 0: added (id=4)
        assert_eq!(kinds.value(0), "added");
        assert_eq!(changed.value(0), "");
        assert_eq!(ids.value(0), 4);
        assert!(pk_hashes.is_null(0));
        assert!(l_scores.is_null(0));
        assert_eq!(r_scores.value(0), 40.0);
        assert!(l_notes.is_null(0));
        assert_eq!(r_notes.value(0), "add4");

        // Row 1: removed (id=1)
        assert_eq!(kinds.value(1), "removed");
        assert_eq!(changed.value(1), "");
        assert_eq!(ids.value(1), 1);
        assert!(pk_hashes.is_null(1));
        assert_eq!(l_scores.value(1), 10.0);
        assert!(r_scores.is_null(1));
        assert_eq!(l_notes.value(1), "old1");
        assert!(r_notes.is_null(1));

        // Row 2: modified (id=2; note & score changed)
        assert_eq!(kinds.value(2), "modified");
        assert_eq!(changed.value(2), "note,score");
        assert_eq!(ids.value(2), 2);
        assert!(pk_hashes.is_null(2));
        assert_eq!(l_scores.value(2), 20.0);
        assert_eq!(r_scores.value(2), 25.5);
        assert_eq!(l_notes.value(2), "old2");
        assert_eq!(r_notes.value(2), "new2");
    }

    #[tokio::test]
    async fn export_against_snap_hash_only_removed_and_defaults() {
        let dir = TempDir::new().expect("tempdir");
        let right_path = dir.path().join("right.parquet");
        let out_path = dir.path().join("snap_diff.parquet");

        let left_schema = Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("val", DataType::Utf8View, true),
        ]);
        let right_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, true),
            Field::new("added_with_def", DataType::Int64, true),
        ]));

        let right_batch = RecordBatch::try_new(
            Arc::clone(&right_schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(StringArray::from(vec![Some("a"), Some("b")])),
                Arc::new(Int64Array::from(vec![Some(77), Some(99)])),
            ],
        )
        .expect("right batch");
        write_parquet_file(&right_path, &right_batch);

        let right_src =
            LocalParquetSource::new(right_path.to_string_lossy().into_owned(), &right_path)
                .expect("open right");

        let mut left_defaults = BTreeMap::new();
        left_defaults.insert("added_with_def".to_owned(), DefaultScalar::Int(77));

        let plan = align_schemas(
            &left_schema,
            &right_schema,
            &["id".to_owned()],
            &SchemaAlignOptions {
                mode: SchemaMode::Evolve,
                ..Default::default()
            },
            &left_defaults,
            &BTreeMap::new(),
        )
        .expect("align");

        let added = vec![RowLoc {
            file_idx: 0,
            row_offset: 1,
        }];
        let removed = vec![ExportRemovedRow {
            loc: None,
            pk_hash: 0x0000_0000_0000_0000_dead_beef_cafe_babe,
        }];

        let budget = MemoryBudget::new(64 * 1024 * 1024);
        let exported = write_diff_parquet(
            &out_path,
            None,
            &right_src,
            Some(&left_schema),
            &right_schema,
            &plan,
            &added,
            &removed,
            &[],
            &budget,
            64,
        )
        .await
        .expect("write_diff_parquet");

        assert_eq!(exported, 2);
        let (out_schema, batches, _) = read_all_parquet_batches(&out_path);
        // Key widened Int32 -> Int64, Utf8View normalized -> Utf8
        assert_eq!(
            out_schema.field_with_name("id").expect("id").data_type(),
            &DataType::Int64
        );
        assert_eq!(
            out_schema
                .field_with_name("left__val")
                .expect("left__val")
                .data_type(),
            &DataType::Utf8
        );
        assert_eq!(
            out_schema
                .field_with_name("left__added_with_def")
                .expect("left__added_with_def")
                .data_type(),
            &DataType::Int64
        );

        let b = &batches[0];
        let kinds = b
            .column_by_name("_diff_kind")
            .expect("_diff_kind")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");
        let ids = b
            .column_by_name("id")
            .expect("id")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("i64");
        let pk_hashes = b
            .column_by_name("_pk_hash")
            .expect("_pk_hash")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");
        let r_def = b
            .column_by_name("right__added_with_def")
            .expect("right__added_with_def")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("i64");
        let l_def = b
            .column_by_name("left__added_with_def")
            .expect("left__added_with_def")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("i64");

        // Row 0: added (id=20)
        assert_eq!(kinds.value(0), "added");
        assert_eq!(ids.value(0), 20);
        assert!(pk_hashes.is_null(0));
        assert!(l_def.is_null(0));
        assert_eq!(r_def.value(0), 99);

        // Row 1: hash-only removed
        assert_eq!(kinds.value(1), "removed");
        assert!(ids.is_null(1));
        assert_eq!(pk_hashes.value(1), "0x0000000000000000deadbeefcafebabe");
        assert!(l_def.is_null(1));
        assert!(r_def.is_null(1));
    }

    #[tokio::test]
    async fn export_normalizes_view_dictionary_and_default_scalar_on_modified() {
        let dir = TempDir::new().expect("tempdir");
        let left_path = dir.path().join("left.parquet");
        let right_path = dir.path().join("right.parquet");
        let out_path = dir.path().join("norm.parquet");

        // Write parquet files with Utf8/Binary; wrap a custom source returning Utf8View/BinaryView/Dictionary
        let left_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("txt", DataType::Utf8View, true),
            Field::new("bin", DataType::BinaryView, true),
            Field::new(
                "dict_tag",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
        ]));
        let right_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("txt", DataType::Utf8View, true),
            Field::new("bin", DataType::BinaryView, true),
            Field::new(
                "dict_tag",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new("new_col", DataType::Int64, true),
        ]));

        let dict_l: DictionaryArray<Int32Type> =
            vec![Some("alpha"), Some("beta")].into_iter().collect();
        let dict_r: DictionaryArray<Int32Type> =
            vec![Some("alpha"), Some("gamma")].into_iter().collect();

        let l_batch = RecordBatch::try_new(
            Arc::clone(&left_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringViewArray::from(vec![Some("hi"), Some("same")])),
                Arc::new(BinaryViewArray::from(vec![
                    Some(b"aa".as_slice()),
                    Some(b"bb".as_slice()),
                ])),
                Arc::new(dict_l),
            ],
        )
        .expect("l batch");
        let r_batch = RecordBatch::try_new(
            Arc::clone(&right_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringViewArray::from(vec![Some("hi"), Some("same")])),
                Arc::new(BinaryViewArray::from(vec![
                    Some(b"aa".as_slice()),
                    Some(b"cc".as_slice()),
                ])),
                Arc::new(dict_r),
                Arc::new(Int64Array::from(vec![Some(5), Some(5)])),
            ],
        )
        .expect("r batch");

        struct MemSource {
            batch: RecordBatch,
            cached_calls: AtomicUsize,
        }
        impl LakeSource for MemSource {
            fn uri_display(&self) -> &str {
                "mem://"
            }
            fn snapshot_meta(
                &self,
            ) -> std::pin::Pin<
                Box<
                    dyn std::future::Future<Output = Result<lakediff_source::TableSnapshotMeta>>
                        + Send
                        + '_,
                >,
            > {
                Box::pin(async { unreachable!() })
            }
            fn open_scan(
                &self,
                _opts: lakediff_source::ScanOptions,
            ) -> Result<tokio::sync::mpsc::Receiver<Result<RecordBatch>>> {
                unreachable!()
            }
            fn open_indexed_scan(
                &self,
                _opts: lakediff_source::ScanOptions,
            ) -> Result<tokio::sync::mpsc::Receiver<Result<lakediff_source::IndexedBatch>>>
            {
                unreachable!()
            }
            fn hydrate_rows(
                &self,
                requests: &[HydrationRequest],
                projected_columns: &[String],
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>,
            > {
                let reqs = requests.to_vec();
                let proj = projected_columns.to_vec();
                Box::pin(async move {
                    let mut out = Vec::new();
                    let schema = self.batch.schema();
                    let indices: Vec<usize> = proj
                        .iter()
                        .filter_map(|name| schema.index_of(name).ok())
                        .collect();
                    let sub = self
                        .batch
                        .project(&indices)
                        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
                    for r in reqs {
                        let rows: Vec<u32> = r.row_offsets.clone();
                        let take_idx = UInt32Array::from(rows.clone());
                        let taken_cols: Vec<ArrayRef> = sub
                            .columns()
                            .iter()
                            .map(|col| {
                                let cells: Vec<CellSource<'_>> = (0..take_idx.len())
                                    .map(|i| CellSource::Array {
                                        array: col.as_ref(),
                                        row: take_idx.value(i) as usize,
                                    })
                                    .collect();
                                build_array_from_cells(&cells, col.data_type())
                                    .unwrap_or_else(|_| Arc::clone(col))
                            })
                            .collect();
                        let b = if sub.schema().fields().iter().any(|f| {
                            matches!(
                                f.data_type(),
                                DataType::Dictionary(_, _)
                                    | DataType::Utf8View
                                    | DataType::BinaryView
                            )
                        }) {
                            // Return exact requested row slices directly for single-row or full batch
                            let _ = taken_cols;
                            let offsets: Vec<u32> = (0..self.batch.num_rows() as u32).collect();
                            return Ok(vec![HydratedBatch {
                                file_idx: r.file_idx,
                                row_offsets: offsets,
                                batch: sub,
                            }]);
                        } else {
                            RecordBatch::try_new(sub.schema(), taken_cols)
                                .map_err(|e| LakeDiffError::Parquet(e.to_string()))?
                        };
                        out.push(HydratedBatch {
                            file_idx: r.file_idx,
                            row_offsets: rows,
                            batch: b,
                        });
                    }
                    Ok(out)
                })
            }
            fn hydrate_columns_cached(
                &self,
                requests: &[HydrationRequest],
                projected_columns: &[String],
                _budget: &MemoryBudget,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<Vec<HydratedBatch>>> + Send + '_>,
            > {
                self.cached_calls.fetch_add(1, Ordering::Relaxed);
                self.hydrate_rows(requests, projected_columns)
            }
        }

        let _ = (&left_path, &right_path);
        let left_src = MemSource {
            batch: l_batch,
            cached_calls: AtomicUsize::new(0),
        };
        let right_src = MemSource {
            batch: r_batch,
            cached_calls: AtomicUsize::new(0),
        };

        let mut left_defaults = BTreeMap::new();
        left_defaults.insert("new_col".to_owned(), DefaultScalar::Int(5));

        let plan = align_schemas(
            &left_schema,
            &right_schema,
            &["id".to_owned()],
            &SchemaAlignOptions::default(),
            &left_defaults,
            &BTreeMap::new(),
        )
        .expect("align");

        // Row index 1 (id=2): bin changed ("bb"->"cc"), dict_tag changed ("beta"->"gamma"), new_col unchanged (5==5)
        let modified = vec![ExportModifiedPair {
            left: RowLoc {
                file_idx: 0,
                row_offset: 1,
            },
            right: RowLoc {
                file_idx: 0,
                row_offset: 1,
            },
        }];

        // Use est_row_bytes >= 4096 to exercise the 1-col cached streaming path too!
        let budget = MemoryBudget::new(32 * 1024 * 1024);
        let exported = write_diff_parquet(
            &out_path,
            Some(&left_src),
            &right_src,
            Some(&left_schema),
            &right_schema,
            &plan,
            &[],
            &[],
            &modified,
            &budget,
            4096,
        )
        .await
        .expect("write_diff_parquet");

        assert_eq!(exported, 1);
        assert!(left_src.cached_calls.load(Ordering::Relaxed) >= 3);
        assert!(right_src.cached_calls.load(Ordering::Relaxed) >= 4);

        let (out_schema, batches, _) = read_all_parquet_batches(&out_path);
        assert_eq!(
            out_schema
                .field_with_name("left__txt")
                .expect("left__txt")
                .data_type(),
            &DataType::Utf8
        );
        assert_eq!(
            out_schema
                .field_with_name("left__bin")
                .expect("left__bin")
                .data_type(),
            &DataType::Binary
        );
        assert_eq!(
            out_schema
                .field_with_name("left__dict_tag")
                .expect("left__dict_tag")
                .data_type(),
            &DataType::Utf8
        );

        let b = &batches[0];
        let changed = b
            .column_by_name("_changed_columns")
            .expect("_changed_columns")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");
        assert_eq!(changed.value(0), "bin,dict_tag");

        let l_dict = b
            .column_by_name("left__dict_tag")
            .expect("left__dict_tag")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");
        let r_dict = b
            .column_by_name("right__dict_tag")
            .expect("right__dict_tag")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");
        assert_eq!(l_dict.value(0), "beta");
        assert_eq!(r_dict.value(0), "gamma");

        let l_new_col = b
            .column_by_name("left__new_col")
            .expect("left__new_col")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("i64");
        assert_eq!(l_new_col.value(0), 5);
    }

    #[tokio::test]
    async fn export_empty_diff_writes_valid_zero_row_parquet() {
        let dir = TempDir::new().expect("tempdir");
        let left_path = dir.path().join("left.parquet");
        let right_path = dir.path().join("right.parquet");
        let out_path = dir.path().join("empty.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(StringArray::from(vec![Some("x")])),
            ],
        )
        .expect("batch");
        write_parquet_file(&left_path, &batch);
        write_parquet_file(&right_path, &batch);

        let left_src =
            LocalParquetSource::new(left_path.to_string_lossy().into_owned(), &left_path)
                .expect("open left");
        let right_src =
            LocalParquetSource::new(right_path.to_string_lossy().into_owned(), &right_path)
                .expect("open right");

        let plan = align_schemas(
            &schema,
            &schema,
            &["id".to_owned()],
            &SchemaAlignOptions::default(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .expect("align");

        let exported = write_diff_parquet(
            &out_path,
            Some(&left_src),
            &right_src,
            Some(&schema),
            &schema,
            &plan,
            &[],
            &[],
            &[],
            &MemoryBudget::default(),
            64,
        )
        .await
        .expect("empty export");

        assert_eq!(exported, 0);
        let (out_schema, batches, compression) = read_all_parquet_batches(&out_path);
        assert!(compression.is_none());
        assert_eq!(out_schema.fields().len(), 6);
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 0);
    }

    #[tokio::test]
    async fn export_streaming_multi_chunk_respects_budget_chunking() {
        let dir = TempDir::new().expect("tempdir");
        let left_path = dir.path().join("left.parquet");
        let right_path = dir.path().join("right.parquet");
        let out_path = dir.path().join("chunked.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int32, true),
        ]));
        let n = 100i64;
        let l_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..n)),
                Arc::new(Int32Array::from_iter_values(0..n as i32)),
            ],
        )
        .expect("l");
        let r_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..n)),
                Arc::new(Int32Array::from_iter_values((0..n as i32).map(|x| x + 1))),
            ],
        )
        .expect("r");
        write_parquet_file(&left_path, &l_batch);
        write_parquet_file(&right_path, &r_batch);

        let left_src =
            LocalParquetSource::new(left_path.to_string_lossy().into_owned(), &left_path)
                .expect("open left");
        let right_src =
            LocalParquetSource::new(right_path.to_string_lossy().into_owned(), &right_path)
                .expect("open right");
        let plan = align_schemas(
            &schema,
            &schema,
            &["id".to_owned()],
            &SchemaAlignOptions::default(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .expect("align");

        let modified: Vec<ExportModifiedPair> = (0..n as u32)
            .map(|i| ExportModifiedPair {
                left: RowLoc {
                    file_idx: 0,
                    row_offset: i,
                },
                right: RowLoc {
                    file_idx: 0,
                    row_offset: i,
                },
            })
            .collect();

        // Clamped minimum budget (1 MiB -> scan_limit 256 KiB) with est_row_bytes=4096 forces chunk_size = 8.
        let tiny_budget = MemoryBudget::new(16 * 1024);
        assert_eq!(tiny_budget.adaptive_hydration_chunk_size(4096, 2), 8);

        let exported = write_diff_parquet(
            &out_path,
            Some(&left_src),
            &right_src,
            Some(&schema),
            &schema,
            &plan,
            &[],
            &[],
            &modified,
            &tiny_budget,
            4096,
        )
        .await
        .expect("chunked export");

        assert_eq!(exported, 100);
        let (_, batches, compression) = read_all_parquet_batches(&out_path);
        assert!(matches!(compression, Some(Compression::ZSTD(_))));
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 100);
    }

    #[tokio::test]
    async fn export_nested_list_struct_and_composite_renamed_keys() {
        let dir = TempDir::new().expect("tempdir");
        let left_path = dir.path().join("left.parquet");
        let right_path = dir.path().join("right.parquet");
        let out_path = dir.path().join("nested_types.parquet");

        let tag_item = Arc::new(Field::new("item", DataType::Utf8, true));
        let meta_fields = Fields::from(vec![
            Field::new("code", DataType::Int32, true),
            Field::new("label", DataType::Utf8, true),
        ]);

        let left_schema = Arc::new(Schema::new(vec![
            Field::new("k_a", DataType::Int32, false),
            Field::new("k_b", DataType::Utf8, false),
            Field::new("tags", DataType::List(Arc::clone(&tag_item)), true),
            Field::new("meta", DataType::Struct(meta_fields.clone()), true),
        ]));
        let right_schema = Arc::new(Schema::new(vec![
            Field::new("k_a", DataType::Int64, false),
            Field::new("k_b_new", DataType::Utf8, false),
            Field::new("tags", DataType::List(Arc::clone(&tag_item)), true),
            Field::new("meta", DataType::Struct(meta_fields.clone()), true),
        ]));

        let mut l_list_b = arrow_array::builder::ListBuilder::new(StringBuilder::new());
        l_list_b.values().append_value("x");
        l_list_b.values().append_value("y");
        l_list_b.append(true);
        let l_tags_arr = Arc::new(l_list_b.finish());

        let mut r_list_b = arrow_array::builder::ListBuilder::new(StringBuilder::new());
        r_list_b.values().append_value("x");
        r_list_b.values().append_value("z");
        r_list_b.append(true);
        let r_tags_arr = Arc::new(r_list_b.finish());

        let l_meta = Arc::new(
            StructArray::try_new(
                meta_fields.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![Some(10)])) as ArrayRef,
                    Arc::new(StringArray::from(vec![Some("ok")])) as ArrayRef,
                ],
                None,
            )
            .expect("l struct"),
        );
        let r_meta = Arc::new(
            StructArray::try_new(
                meta_fields,
                vec![
                    Arc::new(Int32Array::from(vec![Some(10)])) as ArrayRef,
                    Arc::new(StringArray::from(vec![Some("ok")])) as ArrayRef,
                ],
                None,
            )
            .expect("r struct"),
        );

        let l_batch = RecordBatch::try_new(
            Arc::clone(&left_schema),
            vec![
                Arc::new(Int32Array::from(vec![7])),
                Arc::new(StringArray::from(vec!["k1"])),
                l_tags_arr,
                l_meta,
            ],
        )
        .expect("l batch");
        let r_batch = RecordBatch::try_new(
            Arc::clone(&right_schema),
            vec![
                Arc::new(Int64Array::from(vec![7])),
                Arc::new(StringArray::from(vec!["k1"])),
                r_tags_arr,
                r_meta,
            ],
        )
        .expect("r batch");

        write_parquet_file(&left_path, &l_batch);
        write_parquet_file(&right_path, &r_batch);

        let left_src =
            LocalParquetSource::new(left_path.to_string_lossy().into_owned(), &left_path)
                .expect("open left");
        let right_src =
            LocalParquetSource::new(right_path.to_string_lossy().into_owned(), &right_path)
                .expect("open right");

        let mut renames = BTreeMap::new();
        renames.insert("k_b_new".to_owned(), "k_b".to_owned());
        let plan = align_schemas(
            &left_schema,
            &right_schema,
            &["k_a".to_owned(), "k_b".to_owned()],
            &SchemaAlignOptions {
                renames,
                ..Default::default()
            },
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .expect("align");

        let modified = vec![ExportModifiedPair {
            left: RowLoc {
                file_idx: 0,
                row_offset: 0,
            },
            right: RowLoc {
                file_idx: 0,
                row_offset: 0,
            },
        }];

        let exported = write_diff_parquet(
            &out_path,
            Some(&left_src),
            &right_src,
            Some(&left_schema),
            &right_schema,
            &plan,
            &[],
            &[],
            &modified,
            &MemoryBudget::default(),
            128,
        )
        .await
        .expect("nested export");

        assert_eq!(exported, 1);
        let (out_schema, batches, _) = read_all_parquet_batches(&out_path);
        assert_eq!(
            out_schema.field_with_name("k_a").expect("k_a").data_type(),
            &DataType::Int64
        );
        assert_eq!(
            out_schema.field_with_name("k_b").expect("k_b").data_type(),
            &DataType::Utf8
        );
        let b = &batches[0];
        let changed = b
            .column_by_name("_changed_columns")
            .expect("_changed_columns")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8");
        assert_eq!(changed.value(0), "tags");

        let r_tags_out = b
            .column_by_name("right__tags")
            .expect("right__tags")
            .as_any()
            .downcast_ref::<ListArray>()
            .expect("list");
        let inner_arr = r_tags_out.value(0);
        let inner = inner_arr
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8")
            .iter()
            .flatten()
            .collect::<Vec<_>>();
        assert_eq!(inner, vec!["x", "z"]);
    }
}
