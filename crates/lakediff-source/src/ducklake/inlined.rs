use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arrow_array::builder::{
    ArrayBuilder, BinaryBuilder, BooleanBuilder, Date32Builder, Decimal128Builder,
    Decimal256Builder, FixedSizeBinaryBuilder, Float32Builder, Float64Builder, Int8Builder,
    Int16Builder, Int32Builder, Int64Builder, IntervalMonthDayNanoBuilder, ListBuilder, MapBuilder,
    NullBuilder, StringBuilder, StructBuilder, Time64MicrosecondBuilder,
    TimestampMicrosecondBuilder, TimestampMillisecondBuilder, TimestampNanosecondBuilder,
    TimestampSecondBuilder, UInt8Builder, UInt16Builder, UInt32Builder, UInt64Builder,
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Date32Array, Decimal128Array, Decimal256Array,
    Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    IntervalMonthDayNanoArray, NullArray, RecordBatch, RecordBatchOptions, StringArray,
    Time64MicrosecondArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array, new_null_array,
};
use arrow_buffer::{IntervalMonthDayNano, i256};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use lakediff_core::hasher::DefaultScalar;
use lakediff_core::{LakeDiffError, Result};

use crate::ducklake::backend::{CatalogBackend, CatalogCell, RowAt, quote_ident};
use crate::ducklake::schema::{
    DuckLakeColumn, DuckLakeInlinedTableRef, DuckLakeVersion, DuckVal, column_to_arrow_field,
    load_columns_at_snapshot, parse_blob_str, parse_bool_str_literal, parse_date_days,
    parse_decimal_i256, parse_duckdb_text_value, parse_f32_str, parse_f64_str, parse_time_us,
    parse_timestamp_to_utc_ns, parse_uuid_bytes,
};
use crate::traits::{encode_inlined_file_idx, encode_inlined_row_loc};

pub(crate) const DUCKLAKE_ROW_ID_COL: &str = "_ducklake_row_id";

#[derive(Debug, Clone)]
pub(crate) struct InlinedTableMeta {
    pub(crate) file_idx: u32,
    pub(crate) table_name: String,
    pub(crate) schema_version: i64,
    pub(crate) row_id_col: String,
    pub(crate) begin_col: String,
    pub(crate) end_col: String,
    pub(crate) active_row_count: u64,
    /// Maps target snapshot `column_id` -> physical column name in this inlined table.
    pub(crate) physical_col_by_id: HashMap<i64, String>,
}

pub(crate) fn resolve_inlined_tables(
    backend: &CatalogBackend,
    version: DuckLakeVersion,
    table_id: i64,
    snapshot_id: i64,
    inlined_refs: &[DuckLakeInlinedTableRef],
    schema_versions: &HashMap<i64, i64>,
    target_columns: &[DuckLakeColumn],
) -> Result<Vec<InlinedTableMeta>> {
    let mut out = Vec::with_capacity(inlined_refs.len());

    for (idx, tbl_ref) in inlined_refs.iter().enumerate() {
        let idx_u32 = u32::try_from(idx).map_err(|_| {
            LakeDiffError::InvalidContract("inlined table index exceeds u32".to_owned())
        })?;
        let file_idx = encode_inlined_file_idx(idx_u32).ok_or_else(|| {
            LakeDiffError::InvalidContract("inlined table index exceeds 31-bit limit".to_owned())
        })?;

        let phys_cols = backend.table_columns(&tbl_ref.table_name)?;
        let phys_names: Vec<String> = phys_cols.into_iter().map(|(n, _)| n).collect();

        let (row_id_col, begin_col, end_col) = detect_system_cols(&phys_names, version);

        let count_sql = format!(
            "SELECT COUNT(*) AS cnt FROM {} WHERE {snapshot_id} >= {} AND ({snapshot_id} < {} OR {} IS NULL)",
            quote_ident(&tbl_ref.table_name),
            quote_ident(&begin_col),
            quote_ident(&end_col),
            quote_ident(&end_col),
        );
        let count_rows = backend.query_named(&count_sql, &["cnt"])?;
        let active_row_count = count_rows
            .first()
            .and_then(|r| r.first())
            .ok_or_else(|| {
                LakeDiffError::External(format!(
                    "COUNT(*) over inlined table `{}` returned no row",
                    tbl_ref.table_name
                ))
            })?
            .req_u64(
                RowAt {
                    table: &tbl_ref.table_name,
                    row: 0,
                },
                "COUNT(*)",
            )?;

        let mut physical_col_by_id = HashMap::new();
        if let Some(&ver_snap) = schema_versions.get(&tbl_ref.schema_version) {
            let (ver_cols, _) = load_columns_at_snapshot(backend, table_id, ver_snap)?;
            for vc in ver_cols {
                if phys_names.iter().any(|n| n == &vc.column_name) {
                    physical_col_by_id.insert(vc.column_id, vc.column_name);
                }
            }
        } else {
            for tc in target_columns {
                if phys_names.iter().any(|n| n == &tc.column_name) {
                    physical_col_by_id.insert(tc.column_id, tc.column_name.clone());
                }
            }
        }

        out.push(InlinedTableMeta {
            file_idx,
            table_name: tbl_ref.table_name.clone(),
            schema_version: tbl_ref.schema_version,
            row_id_col,
            begin_col,
            end_col,
            active_row_count,
            physical_col_by_id,
        });
    }

    Ok(out)
}

fn detect_system_cols(phys_names: &[String], version: DuckLakeVersion) -> (String, String, String) {
    if phys_names.iter().any(|n| n == "_ducklake_row_id") {
        (
            "_ducklake_row_id".to_owned(),
            "_ducklake_begin_snapshot".to_owned(),
            "_ducklake_end_snapshot".to_owned(),
        )
    } else if phys_names.iter().any(|n| n == "row_id") {
        (
            "row_id".to_owned(),
            "begin_snapshot".to_owned(),
            "end_snapshot".to_owned(),
        )
    } else {
        match version {
            DuckLakeVersion::V1_0 => (
                "row_id".to_owned(),
                "begin_snapshot".to_owned(),
                "end_snapshot".to_owned(),
            ),
            DuckLakeVersion::V1_1 => (
                "_ducklake_row_id".to_owned(),
                "_ducklake_begin_snapshot".to_owned(),
                "_ducklake_end_snapshot".to_owned(),
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn read_inlined_table_batches(
    backend: &CatalogBackend,
    meta: &InlinedTableMeta,
    snapshot_id: i64,
    top_columns: &[DuckLakeColumn],
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
    initial_defaults: &BTreeMap<String, DefaultScalar>,
    projected_columns: Option<&[String]>,
    row_id_filter: Option<&HashSet<u64>>,
) -> Result<Vec<(u32, RecordBatch, Vec<u32>)>> {
    if meta.active_row_count == 0 {
        return Ok(Vec::new());
    }

    let requested_names: Vec<String> = match projected_columns {
        Some(cols) => cols.to_vec(),
        None => top_columns.iter().map(|c| c.column_name.clone()).collect(),
    };

    let mut target_cols: Vec<Option<&DuckLakeColumn>> = Vec::with_capacity(requested_names.len());
    for name in &requested_names {
        if name == DUCKLAKE_ROW_ID_COL {
            target_cols.push(None);
        } else {
            let col = top_columns
                .iter()
                .find(|c| c.column_name == *name)
                .ok_or_else(|| {
                    LakeDiffError::SchemaIncompatible(format!(
                        "projected column `{name}` not found in DuckLake table schema"
                    ))
                })?;
            target_cols.push(Some(col));
        }
    }

    // Always select the physical row_id column at index 0 so we can pack 63-bit row_ids across
    // (file_idx = INLINED_FILE_IDX_BIT | (row_id >> 32), row_offset = row_id as u32).
    let mut select_exprs = vec![format!(
        "{} AS \"__inlined_row_id\"",
        quote_ident(&meta.row_id_col)
    )];
    let mut query_col_names: Vec<String> = vec!["__inlined_row_id".to_owned()];
    let mut phys_col_index: HashMap<i64, usize> = HashMap::new();

    for col in target_cols.iter().flatten() {
        if let Some(phys_name) = meta.physical_col_by_id.get(&col.column_id)
            && !phys_col_index.contains_key(&col.column_id)
        {
            let alias = format!("__col_{}", col.column_id);
            let expr = format!("{} AS {}", quote_ident(phys_name), quote_ident(&alias));
            let q_idx = query_col_names.len();
            select_exprs.push(expr);
            query_col_names.push(alias);
            phys_col_index.insert(col.column_id, q_idx);
        }
    }

    let sql = format!(
        "SELECT {} FROM {} WHERE {snapshot_id} >= {} AND ({snapshot_id} < {} OR {} IS NULL) ORDER BY {} ASC",
        select_exprs.join(", "),
        quote_ident(&meta.table_name),
        quote_ident(&meta.begin_col),
        quote_ident(&meta.end_col),
        quote_ident(&meta.end_col),
        quote_ident(&meta.row_id_col),
    );
    let col_name_refs: Vec<&str> = query_col_names.iter().map(String::as_str).collect();
    let all_rows = backend.query_named(&sql, &col_name_refs)?;

    // Group rows by encoded `file_idx = INLINED_FILE_IDX_BIT | ((row_id >> 32) as u32)`.
    let mut grouped: BTreeMap<u32, Vec<(usize, u32, i64)>> = BTreeMap::new();
    for (idx, row) in all_rows.iter().enumerate() {
        let raw_rid = row[0].as_i64()?.ok_or_else(|| {
            LakeDiffError::InvalidContract(format!(
                "NULL `{}` in inlined table `{}`",
                meta.row_id_col, meta.table_name
            ))
        })?;
        let rid_u64 = u64::try_from(raw_rid).map_err(|_| {
            LakeDiffError::InvalidContract(format!(
                "negative `{}` ({raw_rid}) in inlined table `{}`",
                meta.row_id_col, meta.table_name
            ))
        })?;
        if let Some(filter) = row_id_filter
            && !filter.contains(&rid_u64)
        {
            continue;
        }
        let (tagged_file_idx, low_offset) = encode_inlined_row_loc(rid_u64).ok_or_else(|| {
            LakeDiffError::InvalidContract(format!(
                "inlined row_id {rid_u64} exceeds 63-bit packing limit (< 2^63)"
            ))
        })?;
        grouped
            .entry(tagged_file_idx)
            .or_default()
            .push((idx, low_offset, raw_rid));
    }

    let mut out = Vec::with_capacity(grouped.len());
    for (tagged_file_idx, entries) in grouped {
        let num_rows = entries.len();
        let selected_rows: Vec<&Vec<CatalogCell>> =
            entries.iter().map(|&(idx, _, _)| &all_rows[idx]).collect();
        let low_offsets: Vec<u32> = entries.iter().map(|&(_, lo, _)| lo).collect();

        let mut fields = Vec::with_capacity(requested_names.len());
        let mut arrays = Vec::with_capacity(requested_names.len());

        for (pos, name) in requested_names.iter().enumerate() {
            if name == DUCKLAKE_ROW_ID_COL {
                let mut builder = Int64Builder::with_capacity(num_rows);
                for &(_, _, rid) in &entries {
                    builder.append_value(rid);
                }
                fields.push(Arc::new(Field::new(
                    DUCKLAKE_ROW_ID_COL,
                    DataType::Int64,
                    false,
                )));
                arrays.push(Arc::new(builder.finish()) as ArrayRef);
                continue;
            }

            let col = target_cols[pos].ok_or_else(|| {
                LakeDiffError::InvalidContract("missing target column metadata".to_owned())
            })?;
            let arrow_field = column_to_arrow_field(col, children_by_parent)?;

            let arr = if let Some(&q_idx) = phys_col_index.get(&col.column_id) {
                decode_cells_to_array(
                    &selected_rows,
                    q_idx,
                    col,
                    arrow_field.data_type(),
                    children_by_parent,
                )?
            } else {
                let scalar = initial_defaults
                    .get(&col.column_name)
                    .unwrap_or(&DefaultScalar::Null);
                build_constant_array(arrow_field.data_type(), scalar, num_rows)?
            };

            fields.push(Arc::new(arrow_field));
            arrays.push(arr);
        }

        let schema = Arc::new(Schema::new(fields));
        let batch = if arrays.is_empty() {
            RecordBatch::try_new_with_options(
                schema,
                arrays,
                &RecordBatchOptions::new().with_row_count(Some(num_rows)),
            )
        } else {
            RecordBatch::try_new(schema, arrays)
        }
        .map_err(|e| {
            LakeDiffError::External(format!("failed to build inlined RecordBatch: {e}"))
        })?;

        out.push((tagged_file_idx, batch, low_offsets));
    }

    Ok(out)
}

fn decode_cells_to_array(
    rows: &[&Vec<CatalogCell>],
    col_idx: usize,
    col: &DuckLakeColumn,
    dt: &DataType,
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
) -> Result<ArrayRef> {
    let n = rows.len();
    match dt {
        DataType::Null => Ok(Arc::new(NullArray::new(n))),
        DataType::Boolean => {
            let mut b = BooleanBuilder::with_capacity(n);
            for row in rows {
                match row[col_idx].as_bool()? {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Int8 => {
            let mut b = Int8Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].as_i64()? {
                    Some(v) => b.append_value(i8::try_from(v).map_err(|_| {
                        LakeDiffError::External(format!("value {v} overflows Int8"))
                    })?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Int16 => {
            let mut b = Int16Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].as_i64()? {
                    Some(v) => b.append_value(i16::try_from(v).map_err(|_| {
                        LakeDiffError::External(format!("value {v} overflows Int16"))
                    })?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Int32 => {
            let mut b = Int32Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].as_i64()? {
                    Some(v) => b.append_value(i32::try_from(v).map_err(|_| {
                        LakeDiffError::External(format!("value {v} overflows Int32"))
                    })?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Int64 => {
            let mut b = Int64Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].as_i64()? {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::UInt8 => {
            let mut b = UInt8Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].as_u64()? {
                    Some(v) => b.append_value(u8::try_from(v).map_err(|_| {
                        LakeDiffError::External(format!("value {v} overflows UInt8"))
                    })?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::UInt16 => {
            let mut b = UInt16Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].as_u64()? {
                    Some(v) => b.append_value(u16::try_from(v).map_err(|_| {
                        LakeDiffError::External(format!("value {v} overflows UInt16"))
                    })?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::UInt32 => {
            let mut b = UInt32Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].as_u64()? {
                    Some(v) => b.append_value(u32::try_from(v).map_err(|_| {
                        LakeDiffError::External(format!("value {v} overflows UInt32"))
                    })?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::UInt64 => {
            let mut b = UInt64Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].as_u64()? {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Float32 => {
            let mut b = Float32Builder::with_capacity(n);
            for row in rows {
                match cell_to_f32(&row[col_idx])? {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Float64 => {
            let mut b = Float64Builder::with_capacity(n);
            for row in rows {
                match cell_to_f64(&row[col_idx])? {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Decimal128(p, s) => {
            let mut b = Decimal128Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].to_opt_string()? {
                    Some(raw) => {
                        let v256 = parse_decimal_i256(&raw, *s)?;
                        let v128 = v256.to_i128().ok_or_else(|| {
                            LakeDiffError::External(format!("decimal `{raw}` overflows i128"))
                        })?;
                        b.append_value(v128);
                    }
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(
                b.finish()
                    .with_precision_and_scale(*p, *s)
                    .map_err(|e| LakeDiffError::External(format!("decimal128 metadata: {e}")))?,
            ))
        }
        DataType::Decimal256(p, s) => {
            let mut b = Decimal256Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].to_opt_string()? {
                    Some(raw) => {
                        let v256 = parse_decimal_i256(&raw, *s)?;
                        b.append_value(v256);
                    }
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(
                b.finish()
                    .with_precision_and_scale(*p, *s)
                    .map_err(|e| LakeDiffError::External(format!("decimal256 metadata: {e}")))?,
            ))
        }
        DataType::Utf8 => {
            let mut b = StringBuilder::with_capacity(n, n * 16);
            for row in rows {
                match &row[col_idx] {
                    CatalogCell::Null => {
                        b.append_null();
                    }
                    CatalogCell::Blob(bytes) => {
                        b.append_value(String::from_utf8_lossy(bytes).as_ref());
                    }
                    other => match other.to_opt_string()? {
                        Some(s) => b.append_value(s),
                        None => b.append_null(),
                    },
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Binary => {
            let mut b = BinaryBuilder::with_capacity(n, n * 16);
            for row in rows {
                match &row[col_idx] {
                    CatalogCell::Null => {
                        b.append_null();
                    }
                    CatalogCell::Blob(bytes) => b.append_value(bytes),
                    CatalogCell::Text(s) => {
                        b.append_value(parse_blob_str(s)?);
                    }
                    other => {
                        let s = other.to_opt_string()?.unwrap_or_default();
                        b.append_value(s.as_bytes());
                    }
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::FixedSizeBinary(16) => {
            let mut b = FixedSizeBinaryBuilder::with_capacity(n, 16);
            for row in rows {
                match &row[col_idx] {
                    CatalogCell::Null => {
                        b.append_null();
                    }
                    CatalogCell::Blob(bytes) if bytes.len() == 16 => b
                        .append_value(bytes)
                        .map_err(|e| LakeDiffError::External(e.to_string()))?,
                    other => match other.to_opt_string()? {
                        Some(s) => {
                            let bytes = parse_uuid_bytes(&s)?;
                            b.append_value(bytes)
                                .map_err(|e| LakeDiffError::External(e.to_string()))?;
                        }
                        None => b.append_null(),
                    },
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Date32 => {
            let mut b = Date32Builder::with_capacity(n);
            for row in rows {
                match row[col_idx].to_opt_string()? {
                    Some(s) => b.append_value(parse_date_days(&s)?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            let mut b = Time64MicrosecondBuilder::with_capacity(n);
            for row in rows {
                match row[col_idx].to_opt_string()? {
                    Some(s) => b.append_value(parse_time_us(&s)?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Timestamp(unit, tz) => decode_timestamp_array(rows, col_idx, *unit, tz.clone()),
        DataType::Interval(_) => {
            let mut b = IntervalMonthDayNanoBuilder::with_capacity(n);
            for row in rows {
                match row[col_idx].to_opt_string()? {
                    Some(s) => b.append_value(parse_interval_mdn(&s)?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::List(_) | DataType::Struct(_) | DataType::Map(_, _) => {
            let mut parsed_vals = Vec::with_capacity(n);
            for row in rows {
                parsed_vals.push(cell_to_duck_val(&row[col_idx])?);
            }
            build_nested_array_from_duck_vals(&parsed_vals, col, dt, children_by_parent)
        }
        other => Err(LakeDiffError::Unsupported(format!(
            "unsupported Arrow type `{other:?}` in DuckLake inlined decoder"
        ))),
    }
}

fn decode_timestamp_array(
    rows: &[&Vec<CatalogCell>],
    col_idx: usize,
    unit: TimeUnit,
    tz: Option<Arc<str>>,
) -> Result<ArrayRef> {
    let n = rows.len();
    let convert = |raw: &str| -> Result<i64> {
        let ns = parse_timestamp_to_utc_ns(raw)
            .map_err(|e| LakeDiffError::External(format!("invalid timestamp `{raw}`: {e}")))?;
        let scaled = match unit {
            TimeUnit::Second => ns.div_euclid(1_000_000_000),
            TimeUnit::Millisecond => ns.div_euclid(1_000_000),
            TimeUnit::Microsecond => ns.div_euclid(1_000),
            TimeUnit::Nanosecond => ns,
        };
        i64::try_from(scaled)
            .map_err(|_| LakeDiffError::External(format!("timestamp `{raw}` overflows i64")))
    };

    match unit {
        TimeUnit::Second => {
            let mut b = TimestampSecondBuilder::with_capacity(n);
            for row in rows {
                match row[col_idx].to_opt_string()? {
                    Some(s) => b.append_value(convert(&s)?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish().with_timezone_opt(tz)))
        }
        TimeUnit::Millisecond => {
            let mut b = TimestampMillisecondBuilder::with_capacity(n);
            for row in rows {
                match row[col_idx].to_opt_string()? {
                    Some(s) => b.append_value(convert(&s)?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish().with_timezone_opt(tz)))
        }
        TimeUnit::Microsecond => {
            let mut b = TimestampMicrosecondBuilder::with_capacity(n);
            for row in rows {
                match row[col_idx].to_opt_string()? {
                    Some(s) => b.append_value(convert(&s)?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish().with_timezone_opt(tz)))
        }
        TimeUnit::Nanosecond => {
            let mut b = TimestampNanosecondBuilder::with_capacity(n);
            for row in rows {
                match row[col_idx].to_opt_string()? {
                    Some(s) => b.append_value(convert(&s)?),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish().with_timezone_opt(tz)))
        }
    }
}

fn cell_to_f32(cell: &CatalogCell) -> Result<Option<f32>> {
    match cell {
        CatalogCell::Null => Ok(None),
        CatalogCell::Float(f) => Ok(Some(*f as f32)),
        CatalogCell::Int(i) => Ok(Some(*i as f32)),
        CatalogCell::Text(s) => parse_f32_str(s).map(Some),
        other => Err(LakeDiffError::External(format!(
            "invalid f32 cell `{other:?}`"
        ))),
    }
}

fn cell_to_f64(cell: &CatalogCell) -> Result<Option<f64>> {
    match cell {
        CatalogCell::Null => Ok(None),
        CatalogCell::Float(f) => Ok(Some(*f)),
        CatalogCell::Int(i) => Ok(Some(*i as f64)),
        CatalogCell::Text(s) => parse_f64_str(s).map(Some),
        other => Err(LakeDiffError::External(format!(
            "invalid f64 cell `{other:?}`"
        ))),
    }
}

fn cell_to_duck_val(cell: &CatalogCell) -> Result<DuckVal> {
    match cell {
        CatalogCell::Null => Ok(DuckVal::Null),
        CatalogCell::Text(s) => parse_duckdb_text_value(s),
        other => Ok(DuckVal::Scalar(other.to_opt_string()?.unwrap_or_default())),
    }
}

fn build_nested_array_from_duck_vals(
    vals: &[DuckVal],
    col: &DuckLakeColumn,
    dt: &DataType,
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
) -> Result<ArrayRef> {
    let dummy_col = col.clone();
    let _ = dummy_col;
    let mut builder = make_builder_for_type(dt, vals.len())?;
    for val in vals {
        append_duck_val_to_builder(builder.as_mut(), dt, val)?;
    }
    let _ = children_by_parent;
    Ok(builder.finish())
}

fn make_builder_for_type(dt: &DataType, cap: usize) -> Result<Box<dyn ArrayBuilder>> {
    match dt {
        DataType::Null => Ok(Box::new(NullBuilder::new())),
        DataType::Boolean => Ok(Box::new(BooleanBuilder::with_capacity(cap))),
        DataType::Int8 => Ok(Box::new(Int8Builder::with_capacity(cap))),
        DataType::Int16 => Ok(Box::new(Int16Builder::with_capacity(cap))),
        DataType::Int32 => Ok(Box::new(Int32Builder::with_capacity(cap))),
        DataType::Int64 => Ok(Box::new(Int64Builder::with_capacity(cap))),
        DataType::UInt8 => Ok(Box::new(UInt8Builder::with_capacity(cap))),
        DataType::UInt16 => Ok(Box::new(UInt16Builder::with_capacity(cap))),
        DataType::UInt32 => Ok(Box::new(UInt32Builder::with_capacity(cap))),
        DataType::UInt64 => Ok(Box::new(UInt64Builder::with_capacity(cap))),
        DataType::Float32 => Ok(Box::new(Float32Builder::with_capacity(cap))),
        DataType::Float64 => Ok(Box::new(Float64Builder::with_capacity(cap))),
        DataType::Decimal128(p, s) => Ok(Box::new(
            Decimal128Builder::with_capacity(cap).with_data_type(DataType::Decimal128(*p, *s)),
        )),
        DataType::Decimal256(p, s) => Ok(Box::new(
            Decimal256Builder::with_capacity(cap).with_data_type(DataType::Decimal256(*p, *s)),
        )),
        DataType::Utf8 => Ok(Box::new(StringBuilder::with_capacity(cap, cap * 8))),
        DataType::Binary => Ok(Box::new(BinaryBuilder::with_capacity(cap, cap * 8))),
        DataType::FixedSizeBinary(len) => {
            Ok(Box::new(FixedSizeBinaryBuilder::with_capacity(cap, *len)))
        }
        DataType::Date32 => Ok(Box::new(Date32Builder::with_capacity(cap))),
        DataType::Time64(TimeUnit::Microsecond) => {
            Ok(Box::new(Time64MicrosecondBuilder::with_capacity(cap)))
        }
        DataType::Timestamp(TimeUnit::Second, tz) => Ok(Box::new(
            TimestampSecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => Ok(Box::new(
            TimestampMillisecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Microsecond, tz) => Ok(Box::new(
            TimestampMicrosecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => Ok(Box::new(
            TimestampNanosecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone()),
        )),
        DataType::Interval(_) => Ok(Box::new(IntervalMonthDayNanoBuilder::with_capacity(cap))),
        DataType::List(field) => {
            let child_builder = make_builder_for_type(field.data_type(), cap)?;
            Ok(Box::new(
                ListBuilder::new(child_builder).with_field(Arc::clone(field)),
            ))
        }
        DataType::Struct(fields) => {
            let mut field_builders = Vec::with_capacity(fields.len());
            for f in fields {
                field_builders.push(make_builder_for_type(f.data_type(), cap)?);
            }
            Ok(Box::new(StructBuilder::new(fields.clone(), field_builders)))
        }
        DataType::Map(entries_field, _) => {
            let DataType::Struct(kv_fields) = entries_field.data_type() else {
                return Err(LakeDiffError::InvalidContract(
                    "Map entries field must be Struct".to_owned(),
                ));
            };
            if kv_fields.len() != 2 {
                return Err(LakeDiffError::InvalidContract(
                    "Map entries Struct must have 2 fields".to_owned(),
                ));
            }
            let key_builder = make_builder_for_type(kv_fields[0].data_type(), cap)?;
            let val_builder = make_builder_for_type(kv_fields[1].data_type(), cap)?;
            let names = arrow_array::builder::MapFieldNames {
                entry: entries_field.name().clone(),
                key: kv_fields[0].name().clone(),
                value: kv_fields[1].name().clone(),
            };
            Ok(Box::new(
                MapBuilder::new(Some(names), key_builder, val_builder)
                    .with_keys_field(Arc::clone(&kv_fields[0]))
                    .with_values_field(Arc::clone(&kv_fields[1])),
            ))
        }
        other => Err(LakeDiffError::Unsupported(format!(
            "unsupported nested Arrow type `{other:?}`"
        ))),
    }
}

fn append_duck_val_to_builder(
    builder: &mut dyn ArrayBuilder,
    dt: &DataType,
    val: &DuckVal,
) -> Result<()> {
    let any = builder.as_any_mut();
    match (dt, val) {
        (DataType::Null, DuckVal::Null) => downcast::<NullBuilder>(any)?.append_null(),
        (DataType::Boolean, DuckVal::Null) => downcast::<BooleanBuilder>(any)?.append_null(),
        (DataType::Boolean, DuckVal::Scalar(s)) => {
            downcast::<BooleanBuilder>(any)?.append_value(parse_bool_str_literal(s)?)
        }
        (DataType::Int8, DuckVal::Null) => downcast::<Int8Builder>(any)?.append_null(),
        (DataType::Int8, DuckVal::Scalar(s)) => downcast::<Int8Builder>(any)?.append_value(
            s.trim()
                .parse::<i8>()
                .map_err(|e| LakeDiffError::External(e.to_string()))?,
        ),
        (DataType::Int16, DuckVal::Null) => downcast::<Int16Builder>(any)?.append_null(),
        (DataType::Int16, DuckVal::Scalar(s)) => downcast::<Int16Builder>(any)?.append_value(
            s.trim()
                .parse::<i16>()
                .map_err(|e| LakeDiffError::External(e.to_string()))?,
        ),
        (DataType::Int32, DuckVal::Null) => downcast::<Int32Builder>(any)?.append_null(),
        (DataType::Int32, DuckVal::Scalar(s)) => downcast::<Int32Builder>(any)?.append_value(
            s.trim()
                .parse::<i32>()
                .map_err(|e| LakeDiffError::External(e.to_string()))?,
        ),
        (DataType::Int64, DuckVal::Null) => downcast::<Int64Builder>(any)?.append_null(),
        (DataType::Int64, DuckVal::Scalar(s)) => downcast::<Int64Builder>(any)?.append_value(
            s.trim()
                .parse::<i64>()
                .map_err(|e| LakeDiffError::External(e.to_string()))?,
        ),
        (DataType::UInt8, DuckVal::Null) => downcast::<UInt8Builder>(any)?.append_null(),
        (DataType::UInt8, DuckVal::Scalar(s)) => downcast::<UInt8Builder>(any)?.append_value(
            s.trim()
                .parse::<u8>()
                .map_err(|e| LakeDiffError::External(e.to_string()))?,
        ),
        (DataType::UInt16, DuckVal::Null) => downcast::<UInt16Builder>(any)?.append_null(),
        (DataType::UInt16, DuckVal::Scalar(s)) => downcast::<UInt16Builder>(any)?.append_value(
            s.trim()
                .parse::<u16>()
                .map_err(|e| LakeDiffError::External(e.to_string()))?,
        ),
        (DataType::UInt32, DuckVal::Null) => downcast::<UInt32Builder>(any)?.append_null(),
        (DataType::UInt32, DuckVal::Scalar(s)) => downcast::<UInt32Builder>(any)?.append_value(
            s.trim()
                .parse::<u32>()
                .map_err(|e| LakeDiffError::External(e.to_string()))?,
        ),
        (DataType::UInt64, DuckVal::Null) => downcast::<UInt64Builder>(any)?.append_null(),
        (DataType::UInt64, DuckVal::Scalar(s)) => downcast::<UInt64Builder>(any)?.append_value(
            s.trim()
                .parse::<u64>()
                .map_err(|e| LakeDiffError::External(e.to_string()))?,
        ),
        (DataType::Float32, DuckVal::Null) => downcast::<Float32Builder>(any)?.append_null(),
        (DataType::Float32, DuckVal::Scalar(s)) => {
            downcast::<Float32Builder>(any)?.append_value(parse_f32_str(s)?)
        }
        (DataType::Float64, DuckVal::Null) => downcast::<Float64Builder>(any)?.append_null(),
        (DataType::Float64, DuckVal::Scalar(s)) => {
            downcast::<Float64Builder>(any)?.append_value(parse_f64_str(s)?)
        }
        (DataType::Decimal128(_, scale), DuckVal::Null) => {
            let _ = scale;
            downcast::<Decimal128Builder>(any)?.append_null();
        }
        (DataType::Decimal128(_, scale), DuckVal::Scalar(s)) => {
            let v = parse_decimal_i256(s, *scale)?
                .to_i128()
                .ok_or_else(|| LakeDiffError::External(format!("decimal `{s}` overflows i128")))?;
            downcast::<Decimal128Builder>(any)?.append_value(v);
        }
        (DataType::Decimal256(_, _), DuckVal::Null) => {
            downcast::<Decimal256Builder>(any)?.append_null();
        }
        (DataType::Decimal256(_, scale), DuckVal::Scalar(s)) => {
            let v = parse_decimal_i256(s, *scale)?;
            downcast::<Decimal256Builder>(any)?.append_value(v);
        }
        (DataType::Utf8, DuckVal::Null) => downcast::<StringBuilder>(any)?.append_null(),
        (DataType::Utf8, DuckVal::Scalar(s)) => downcast::<StringBuilder>(any)?.append_value(s),
        (DataType::Utf8, other) => {
            downcast::<StringBuilder>(any)?.append_value(other.to_text_repr());
        }
        (DataType::Binary, DuckVal::Null) => downcast::<BinaryBuilder>(any)?.append_null(),
        (DataType::Binary, DuckVal::Scalar(s)) => {
            downcast::<BinaryBuilder>(any)?.append_value(parse_blob_str(s)?);
        }
        (DataType::FixedSizeBinary(16), DuckVal::Null) => {
            downcast::<FixedSizeBinaryBuilder>(any)?.append_null();
        }
        (DataType::FixedSizeBinary(16), DuckVal::Scalar(s)) => {
            downcast::<FixedSizeBinaryBuilder>(any)?
                .append_value(parse_uuid_bytes(s)?)
                .map_err(|e| LakeDiffError::External(e.to_string()))?;
        }
        (DataType::Date32, DuckVal::Null) => downcast::<Date32Builder>(any)?.append_null(),
        (DataType::Date32, DuckVal::Scalar(s)) => {
            downcast::<Date32Builder>(any)?.append_value(parse_date_days(s)?);
        }
        (DataType::Time64(TimeUnit::Microsecond), DuckVal::Null) => {
            downcast::<Time64MicrosecondBuilder>(any)?.append_null();
        }
        (DataType::Time64(TimeUnit::Microsecond), DuckVal::Scalar(s)) => {
            downcast::<Time64MicrosecondBuilder>(any)?.append_value(parse_time_us(s)?);
        }
        (DataType::Timestamp(unit, _), DuckVal::Null) => match unit {
            TimeUnit::Second => downcast::<TimestampSecondBuilder>(any)?.append_null(),
            TimeUnit::Millisecond => downcast::<TimestampMillisecondBuilder>(any)?.append_null(),
            TimeUnit::Microsecond => downcast::<TimestampMicrosecondBuilder>(any)?.append_null(),
            TimeUnit::Nanosecond => downcast::<TimestampNanosecondBuilder>(any)?.append_null(),
        },
        (DataType::Timestamp(unit, _), DuckVal::Scalar(s)) => {
            let ns = parse_timestamp_to_utc_ns(s)
                .map_err(|e| LakeDiffError::External(format!("invalid timestamp `{s}`: {e}")))?;
            match unit {
                TimeUnit::Second => {
                    let v = i64::try_from(ns.div_euclid(1_000_000_000))
                        .map_err(|_| LakeDiffError::External("timestamp overflow".to_owned()))?;
                    downcast::<TimestampSecondBuilder>(any)?.append_value(v);
                }
                TimeUnit::Millisecond => {
                    let v = i64::try_from(ns.div_euclid(1_000_000))
                        .map_err(|_| LakeDiffError::External("timestamp overflow".to_owned()))?;
                    downcast::<TimestampMillisecondBuilder>(any)?.append_value(v);
                }
                TimeUnit::Microsecond => {
                    let v = i64::try_from(ns.div_euclid(1_000))
                        .map_err(|_| LakeDiffError::External("timestamp overflow".to_owned()))?;
                    downcast::<TimestampMicrosecondBuilder>(any)?.append_value(v);
                }
                TimeUnit::Nanosecond => {
                    let v = i64::try_from(ns)
                        .map_err(|_| LakeDiffError::External("timestamp overflow".to_owned()))?;
                    downcast::<TimestampNanosecondBuilder>(any)?.append_value(v);
                }
            }
        }
        (DataType::Interval(_), DuckVal::Null) => {
            downcast::<IntervalMonthDayNanoBuilder>(any)?.append_null();
        }
        (DataType::Interval(_), DuckVal::Scalar(s)) => {
            downcast::<IntervalMonthDayNanoBuilder>(any)?.append_value(parse_interval_mdn(s)?);
        }
        (DataType::List(field), DuckVal::Null) => {
            let _ = field;
            downcast::<ListBuilder<Box<dyn ArrayBuilder>>>(any)?.append(false);
        }
        (DataType::List(field), DuckVal::List(items)) => {
            let lb = downcast::<ListBuilder<Box<dyn ArrayBuilder>>>(any)?;
            for item in items {
                append_duck_val_to_builder(lb.values().as_mut(), field.data_type(), item)?;
            }
            lb.append(true);
        }
        (DataType::Struct(fields), DuckVal::Null) => {
            let sb = downcast::<StructBuilder>(any)?;
            for (idx, field) in fields.iter().enumerate() {
                let fb = sb.field_builder::<Box<dyn ArrayBuilder>>(idx);
                if let Some(b) = fb {
                    append_duck_val_to_builder(b.as_mut(), field.data_type(), &DuckVal::Null)?;
                } else {
                    append_null_to_any_builder(
                        sb.field_builders_mut()[idx].as_mut(),
                        field.data_type(),
                    )?;
                }
            }
            sb.append(false);
        }
        (DataType::Struct(fields), DuckVal::Struct(entries)) => {
            let sb = downcast::<StructBuilder>(any)?;
            for (idx, field) in fields.iter().enumerate() {
                let val_for_field = entries
                    .iter()
                    .find(|(k, _)| k == field.name())
                    .map_or(&DuckVal::Null, |(_, v)| v);
                append_duck_val_to_builder(
                    sb.field_builders_mut()[idx].as_mut(),
                    field.data_type(),
                    val_for_field,
                )?;
            }
            sb.append(true);
        }
        (DataType::Map(entries_field, _), DuckVal::Null) => {
            let _ = entries_field;
            downcast::<MapBuilder<Box<dyn ArrayBuilder>, Box<dyn ArrayBuilder>>>(any)?
                .append(false)
                .map_err(|e| LakeDiffError::External(e.to_string()))?;
        }
        (DataType::Map(entries_field, _), DuckVal::Map(entries)) => {
            let DataType::Struct(kv_fields) = entries_field.data_type() else {
                return Err(LakeDiffError::InvalidContract(
                    "Map entries must be Struct".to_owned(),
                ));
            };
            let mb = downcast::<MapBuilder<Box<dyn ArrayBuilder>, Box<dyn ArrayBuilder>>>(any)?;
            let (kb, vb) = mb.entries();
            for (k, v) in entries {
                append_duck_val_to_builder(kb.as_mut(), kv_fields[0].data_type(), k)?;
                append_duck_val_to_builder(vb.as_mut(), kv_fields[1].data_type(), v)?;
            }
            mb.append(true)
                .map_err(|e| LakeDiffError::External(e.to_string()))?;
        }
        (DataType::Map(_, _), DuckVal::Struct(entries)) if entries.is_empty() => {
            downcast::<MapBuilder<Box<dyn ArrayBuilder>, Box<dyn ArrayBuilder>>>(any)?
                .append(true)
                .map_err(|e| LakeDiffError::External(e.to_string()))?;
        }
        (other_dt, other_val) => {
            return Err(LakeDiffError::External(format!(
                "cannot decode DuckDB value {other_val:?} as Arrow type {other_dt:?}"
            )));
        }
    }
    Ok(())
}

fn append_null_to_any_builder(builder: &mut dyn ArrayBuilder, dt: &DataType) -> Result<()> {
    append_duck_val_to_builder(builder, dt, &DuckVal::Null)
}

fn downcast<T: 'static>(any: &mut dyn std::any::Any) -> Result<&mut T> {
    any.downcast_mut::<T>().ok_or_else(|| {
        LakeDiffError::External(format!(
            "internal Arrow builder downcast failed for {}",
            std::any::type_name::<T>()
        ))
    })
}

pub(crate) fn parse_interval_mdn(raw: &str) -> Result<IntervalMonthDayNano> {
    let trimmed = raw.trim();
    let mut months: i32 = 0;
    let mut days: i32 = 0;
    let mut nanos: i64 = 0;

    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    let mut i = 0_usize;
    while i < parts.len() {
        let tok = parts[i];
        if tok.contains(':') {
            let (neg, time_body) = if let Some(rest) = tok.strip_prefix('-') {
                (true, rest)
            } else if let Some(rest) = tok.strip_prefix('+') {
                (false, rest)
            } else {
                (false, tok)
            };
            let mut tparts = time_body.split(':');
            let hh =
                tparts.next().unwrap_or("0").parse::<i64>().map_err(|e| {
                    LakeDiffError::External(format!("invalid interval `{raw}`: {e}"))
                })?;
            let mm =
                tparts.next().unwrap_or("0").parse::<i64>().map_err(|e| {
                    LakeDiffError::External(format!("invalid interval `{raw}`: {e}"))
                })?;
            let sec_raw = tparts.next().unwrap_or("0");
            let (sec_str, frac_str) = sec_raw.split_once('.').unwrap_or((sec_raw, ""));
            let ss = sec_str
                .parse::<i64>()
                .map_err(|e| LakeDiffError::External(format!("invalid interval `{raw}`: {e}")))?;
            if !frac_str.bytes().all(|b| b.is_ascii_digit()) {
                return Err(LakeDiffError::External(format!(
                    "invalid fractional seconds in interval `{raw}`"
                )));
            }
            let mut sub_ns = 0_i64;
            let mut mult = 100_000_000_i64;
            for b in frac_str.bytes().take(9) {
                sub_ns += i64::from(b - b'0') * mult;
                mult /= 10;
            }
            let total = ((hh * 3_600 + mm * 60 + ss) * 1_000_000_000) + sub_ns;
            nanos += if neg { -total } else { total };
            i += 1;
        } else if i + 1 < parts.len() {
            let val = tok
                .parse::<i32>()
                .map_err(|e| LakeDiffError::External(format!("invalid interval `{raw}`: {e}")))?;
            let unit = parts[i + 1].to_ascii_lowercase();
            if unit.starts_with("year") {
                months += val * 12;
            } else if unit.starts_with("month") {
                months += val;
            } else if unit.starts_with("day") {
                days += val;
            } else {
                return Err(LakeDiffError::External(format!(
                    "unknown interval unit `{unit}` in `{raw}`"
                )));
            }
            i += 2;
        } else {
            return Err(LakeDiffError::External(format!(
                "invalid interval token `{tok}` in `{raw}`"
            )));
        }
    }

    Ok(IntervalMonthDayNano::new(months, days, nanos))
}

/// Materialize an Arrow array of length `num_rows` filled with `scalar`.
pub(crate) fn build_constant_array(
    dt: &DataType,
    scalar: &DefaultScalar,
    num_rows: usize,
) -> Result<ArrayRef> {
    if matches!(scalar, DefaultScalar::Null) {
        return Ok(new_null_array(dt, num_rows));
    }

    match (dt, scalar) {
        (DataType::Null, _) => Ok(Arc::new(NullArray::new(num_rows))),
        (DataType::Boolean, DefaultScalar::Bool(v)) => {
            Ok(Arc::new(BooleanArray::from(vec![*v; num_rows])))
        }
        (DataType::Int8, DefaultScalar::Int(v)) => {
            let x = i8::try_from(*v)
                .map_err(|_| LakeDiffError::External(format!("default {v} overflows Int8")))?;
            Ok(Arc::new(Int8Array::from(vec![x; num_rows])))
        }
        (DataType::Int16, DefaultScalar::Int(v)) => {
            let x = i16::try_from(*v)
                .map_err(|_| LakeDiffError::External(format!("default {v} overflows Int16")))?;
            Ok(Arc::new(Int16Array::from(vec![x; num_rows])))
        }
        (DataType::Int32, DefaultScalar::Int(v)) => {
            let x = i32::try_from(*v)
                .map_err(|_| LakeDiffError::External(format!("default {v} overflows Int32")))?;
            Ok(Arc::new(Int32Array::from(vec![x; num_rows])))
        }
        (DataType::Int64, DefaultScalar::Int(v)) => {
            let x = i64::try_from(*v)
                .map_err(|_| LakeDiffError::External(format!("default {v} overflows Int64")))?;
            Ok(Arc::new(Int64Array::from(vec![x; num_rows])))
        }
        (DataType::UInt8, DefaultScalar::UInt(v)) => {
            let x = u8::try_from(*v)
                .map_err(|_| LakeDiffError::External(format!("default {v} overflows UInt8")))?;
            Ok(Arc::new(UInt8Array::from(vec![x; num_rows])))
        }
        (DataType::UInt16, DefaultScalar::UInt(v)) => {
            let x = u16::try_from(*v)
                .map_err(|_| LakeDiffError::External(format!("default {v} overflows UInt16")))?;
            Ok(Arc::new(UInt16Array::from(vec![x; num_rows])))
        }
        (DataType::UInt32, DefaultScalar::UInt(v)) => {
            let x = u32::try_from(*v)
                .map_err(|_| LakeDiffError::External(format!("default {v} overflows UInt32")))?;
            Ok(Arc::new(UInt32Array::from(vec![x; num_rows])))
        }
        (DataType::UInt64, DefaultScalar::UInt(v)) => {
            let x = u64::try_from(*v)
                .map_err(|_| LakeDiffError::External(format!("default {v} overflows UInt64")))?;
            Ok(Arc::new(UInt64Array::from(vec![x; num_rows])))
        }
        (DataType::Float32, DefaultScalar::Float32(v)) => {
            Ok(Arc::new(Float32Array::from(vec![*v; num_rows])))
        }
        (DataType::Float64, DefaultScalar::Float64(v)) => {
            Ok(Arc::new(Float64Array::from(vec![*v; num_rows])))
        }
        (DataType::Decimal128(p, s), DefaultScalar::Decimal { unscaled, scale: _ }) => {
            let x = unscaled.to_i128().ok_or_else(|| {
                LakeDiffError::External("decimal default overflows i128".to_owned())
            })?;
            let arr = Decimal128Array::from(vec![x; num_rows])
                .with_precision_and_scale(*p, *s)
                .map_err(|e| LakeDiffError::External(e.to_string()))?;
            Ok(Arc::new(arr))
        }
        (DataType::Decimal256(p, s), DefaultScalar::Decimal { unscaled, scale: _ }) => {
            let arr = Decimal256Array::from(vec![*unscaled; num_rows])
                .with_precision_and_scale(*p, *s)
                .map_err(|e| LakeDiffError::External(e.to_string()))?;
            Ok(Arc::new(arr))
        }
        (DataType::Utf8, DefaultScalar::String(s)) => {
            let refs: Vec<&str> = vec![s.as_str(); num_rows];
            Ok(Arc::new(StringArray::from(refs)))
        }
        (DataType::Binary, DefaultScalar::Binary(bytes)) => {
            let refs: Vec<&[u8]> = vec![bytes.as_slice(); num_rows];
            Ok(Arc::new(BinaryArray::from(refs)))
        }
        (DataType::FixedSizeBinary(16), DefaultScalar::Binary(bytes)) => {
            let mut b = FixedSizeBinaryBuilder::with_capacity(num_rows, 16);
            for _ in 0..num_rows {
                b.append_value(bytes)
                    .map_err(|e| LakeDiffError::External(e.to_string()))?;
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::Date32, DefaultScalar::DateDays(days)) => {
            let d = i32::try_from(*days)
                .map_err(|_| LakeDiffError::External("date default overflows i32".to_owned()))?;
            Ok(Arc::new(Date32Array::from(vec![d; num_rows])))
        }
        (DataType::Time64(TimeUnit::Microsecond), DefaultScalar::Int(us)) => {
            let v = i64::try_from(*us)
                .map_err(|_| LakeDiffError::External("time default overflows i64".to_owned()))?;
            Ok(Arc::new(Time64MicrosecondArray::from(vec![v; num_rows])))
        }
        (DataType::Timestamp(unit, tz), DefaultScalar::TimestampNs { nanos, .. }) => {
            let scaled = match unit {
                TimeUnit::Second => nanos.div_euclid(1_000_000_000),
                TimeUnit::Millisecond => nanos.div_euclid(1_000_000),
                TimeUnit::Microsecond => nanos.div_euclid(1_000),
                TimeUnit::Nanosecond => *nanos,
            };
            let v = i64::try_from(scaled).map_err(|_| {
                LakeDiffError::External("timestamp default overflows i64".to_owned())
            })?;
            match unit {
                TimeUnit::Second => Ok(Arc::new(
                    TimestampSecondArray::from(vec![v; num_rows]).with_timezone_opt(tz.clone()),
                )),
                TimeUnit::Millisecond => Ok(Arc::new(
                    TimestampMillisecondArray::from(vec![v; num_rows])
                        .with_timezone_opt(tz.clone()),
                )),
                TimeUnit::Microsecond => Ok(Arc::new(
                    TimestampMicrosecondArray::from(vec![v; num_rows])
                        .with_timezone_opt(tz.clone()),
                )),
                TimeUnit::Nanosecond => Ok(Arc::new(
                    TimestampNanosecondArray::from(vec![v; num_rows]).with_timezone_opt(tz.clone()),
                )),
            }
        }
        (DataType::Interval(_), DefaultScalar::String(s)) => {
            let mdn = parse_interval_mdn(s)?;
            Ok(Arc::new(IntervalMonthDayNanoArray::from(vec![
                mdn;
                num_rows
            ])))
        }
        (DataType::List(_) | DataType::Struct(_) | DataType::Map(_, _), other) => {
            let mut builder = make_builder_for_type(dt, num_rows)?;
            let dv = default_scalar_to_duck_val(other);
            for _ in 0..num_rows {
                append_duck_val_to_builder(builder.as_mut(), dt, &dv)?;
            }
            Ok(builder.finish())
        }
        (other_dt, other_sc) => Err(LakeDiffError::External(format!(
            "cannot materialize default {other_sc:?} for Arrow type {other_dt:?}"
        ))),
    }
}

fn default_scalar_to_duck_val(s: &DefaultScalar) -> DuckVal {
    match s {
        DefaultScalar::Null => DuckVal::Null,
        DefaultScalar::Bool(b) => DuckVal::Scalar(b.to_string()),
        DefaultScalar::Int(i) => DuckVal::Scalar(i.to_string()),
        DefaultScalar::UInt(u) => DuckVal::Scalar(u.to_string()),
        DefaultScalar::Float32(f) => DuckVal::Scalar(f.to_string()),
        DefaultScalar::Float64(f) => DuckVal::Scalar(f.to_string()),
        DefaultScalar::Decimal { unscaled, scale } => {
            DuckVal::Scalar(format_decimal_i256(*unscaled, *scale))
        }
        DefaultScalar::String(st) => DuckVal::Scalar(st.clone()),
        DefaultScalar::Binary(bytes) => {
            let mut hex = String::with_capacity(2 + bytes.len() * 2);
            hex.push_str("\\x");
            for b in bytes {
                use std::fmt::Write;
                let _ = write!(&mut hex, "{b:02x}");
            }
            DuckVal::Scalar(hex)
        }
        DefaultScalar::DateDays(days) => DuckVal::Scalar(days.to_string()),
        DefaultScalar::TimestampNs { nanos, .. } => DuckVal::Scalar(nanos.to_string()),
        DefaultScalar::List(items) => {
            DuckVal::List(items.iter().map(default_scalar_to_duck_val).collect())
        }
        DefaultScalar::Struct(fields) => DuckVal::Struct(
            fields
                .iter()
                .map(|(k, v)| (k.clone(), default_scalar_to_duck_val(v)))
                .collect(),
        ),
        DefaultScalar::Map(entries) => DuckVal::Map(
            entries
                .iter()
                .map(|(k, v)| (default_scalar_to_duck_val(k), default_scalar_to_duck_val(v)))
                .collect(),
        ),
    }
}

fn format_decimal_i256(unscaled: i256, scale: i8) -> String {
    let raw = unscaled.to_string();
    if scale <= 0 {
        return raw;
    }
    let scale_u = scale as usize;
    let (neg, digits) = match raw.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, raw.as_str()),
    };
    let mut out = if neg { "-".to_owned() } else { String::new() };
    if digits.len() <= scale_u {
        out.push_str("0.");
        for _ in 0..(scale_u - digits.len()) {
            out.push('0');
        }
        out.push_str(digits);
    } else {
        let split = digits.len() - scale_u;
        out.push_str(&digits[..split]);
        out.push('.');
        out.push_str(&digits[split..]);
    }
    out
}

pub(crate) fn widen_array_if_needed(arr: ArrayRef, target_dt: &DataType) -> Result<ArrayRef> {
    if arr.data_type() == target_dt {
        return Ok(arr);
    }

    match (arr.data_type(), target_dt) {
        (DataType::Int8, DataType::Int16) => {
            let src = downcast_arr::<Int8Array>(&arr)?;
            let mut b = Int16Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(i16::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::Int8, DataType::Int32) => {
            let src = downcast_arr::<Int8Array>(&arr)?;
            let mut b = Int32Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(i32::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::Int8, DataType::Int64) => {
            let src = downcast_arr::<Int8Array>(&arr)?;
            let mut b = Int64Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(i64::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::Int16, DataType::Int32) => {
            let src = downcast_arr::<Int16Array>(&arr)?;
            let mut b = Int32Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(i32::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::Int16, DataType::Int64) => {
            let src = downcast_arr::<Int16Array>(&arr)?;
            let mut b = Int64Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(i64::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::Int32, DataType::Int64) => {
            let src = downcast_arr::<Int32Array>(&arr)?;
            let mut b = Int64Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(i64::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::UInt8, DataType::UInt16) => {
            let src = downcast_arr::<UInt8Array>(&arr)?;
            let mut b = UInt16Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(u16::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::UInt8, DataType::UInt32) => {
            let src = downcast_arr::<UInt8Array>(&arr)?;
            let mut b = UInt32Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(u32::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::UInt8, DataType::UInt64) => {
            let src = downcast_arr::<UInt8Array>(&arr)?;
            let mut b = UInt64Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(u64::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::UInt16, DataType::UInt32) => {
            let src = downcast_arr::<UInt16Array>(&arr)?;
            let mut b = UInt32Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(u32::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::UInt16, DataType::UInt64) => {
            let src = downcast_arr::<UInt16Array>(&arr)?;
            let mut b = UInt64Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(u64::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::UInt32, DataType::UInt64) => {
            let src = downcast_arr::<UInt32Array>(&arr)?;
            let mut b = UInt64Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(u64::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::Float32, DataType::Float64) => {
            let src = downcast_arr::<Float32Array>(&arr)?;
            let mut b = Float64Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    b.append_value(f64::from(src.value(i)));
                }
            }
            Ok(Arc::new(b.finish()))
        }
        (DataType::Decimal128(_, src_s), DataType::Decimal128(dst_p, dst_s)) => {
            let src = downcast_arr::<Decimal128Array>(&arr)?;
            let diff = i32::from(*dst_s) - i32::from(*src_s);
            let mut b = Decimal128Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else if diff >= 0 {
                    let factor = 10_i128.pow(diff as u32);
                    b.append_value(src.value(i) * factor);
                } else {
                    let factor = 10_i128.pow((-diff) as u32);
                    b.append_value(src.value(i) / factor);
                }
            }
            Ok(Arc::new(
                b.finish()
                    .with_precision_and_scale(*dst_p, *dst_s)
                    .map_err(|e| LakeDiffError::External(e.to_string()))?,
            ))
        }
        (DataType::Decimal128(_, src_s), DataType::Decimal256(dst_p, dst_s)) => {
            let src = downcast_arr::<Decimal128Array>(&arr)?;
            let diff = i32::from(*dst_s) - i32::from(*src_s);
            let mut b = Decimal256Builder::with_capacity(src.len());
            for i in 0..src.len() {
                if src.is_null(i) {
                    b.append_null();
                } else {
                    let v = i256::from_i128(src.value(i));
                    if diff >= 0 {
                        let factor = i256::from_i128(10_i128).wrapping_pow(diff as u32);
                        b.append_value(v.wrapping_mul(factor));
                    } else {
                        let factor = i256::from_i128(10_i128).wrapping_pow((-diff) as u32);
                        b.append_value(v.wrapping_div(factor));
                    }
                }
            }
            Ok(Arc::new(
                b.finish()
                    .with_precision_and_scale(*dst_p, *dst_s)
                    .map_err(|e| LakeDiffError::External(e.to_string()))?,
            ))
        }
        // Keep original array for representations already canonically equivalent (e.g. Utf8View vs Utf8,
        // or Float64 for Parquet-exported HUGEINT, or Timestamp units).
        _ => Ok(arr),
    }
}

fn downcast_arr<T: 'static>(arr: &ArrayRef) -> Result<&T> {
    arr.as_any().downcast_ref::<T>().ok_or_else(|| {
        LakeDiffError::External(format!(
            "failed to downcast Arrow array to {}",
            std::any::type_name::<T>()
        ))
    })
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;

    #[test]
    fn parse_interval_mdn_rejects_non_digit_fractional_seconds() {
        let err = parse_interval_mdn("01:02:03.12x4").unwrap_err();
        assert!(err.to_string().contains("invalid fractional seconds"));
        let ok = parse_interval_mdn("01:02:03.450000").unwrap();
        assert_eq!(
            ok.nanoseconds,
            (3_600 + 120 + 3) * 1_000_000_000 + 450_000_000
        );
    }

    #[test]
    fn make_builder_supports_nested_null_type() {
        let struct_dt = DataType::Struct(vec![Field::new("n", DataType::Null, true)].into());
        let mut builder = make_builder_for_type(&struct_dt, 1).unwrap();
        append_duck_val_to_builder(
            builder.as_mut(),
            &struct_dt,
            &DuckVal::Struct(vec![("n".to_owned(), DuckVal::Null)]),
        )
        .unwrap();
        let arr = builder.finish();
        assert_eq!(arr.len(), 1);
    }
}
