use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{
    DataType as ArrowDataType, Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema,
    SchemaRef, TimeUnit,
};
use delta_kernel::schema::{
    ArrayType, ColumnMetadataKey, DataType as KernelDataType, MapType, MetadataValue,
    PrimitiveType, StructField, StructType,
};
use delta_kernel::{KernelError, KernelResult};
use parquet::arrow::ProjectionMask;
use parquet::schema::types::SchemaDescriptor;

const PARQUET_FIELD_ID_META_KEY: &str = "PARQUET:field_id";

/// Convert a Delta Kernel `StructType` to an Arrow `Schema`.
pub(crate) fn kernel_schema_to_arrow(schema: &StructType) -> KernelResult<ArrowSchema> {
    let fields: Vec<ArrowField> = schema
        .fields()
        .map(kernel_field_to_arrow)
        .collect::<KernelResult<Vec<_>>>()?;
    Ok(ArrowSchema::new(fields))
}

/// Convert a Delta Kernel `StructField` to an Arrow `Field`.
pub(crate) fn kernel_field_to_arrow(field: &StructField) -> KernelResult<ArrowField> {
    let dt = kernel_type_to_arrow(field.data_type())?;
    let mut arrow_field = ArrowField::new(field.name(), dt, field.is_nullable());
    let mut meta = HashMap::new();
    if let Some(MetadataValue::Number(id)) =
        field.get_config_value(&ColumnMetadataKey::ColumnMappingId)
    {
        meta.insert(PARQUET_FIELD_ID_META_KEY.to_owned(), id.to_string());
    } else if let Some(MetadataValue::Number(id)) =
        field.get_config_value(&ColumnMetadataKey::ParquetFieldId)
    {
        meta.insert(PARQUET_FIELD_ID_META_KEY.to_owned(), id.to_string());
    }
    if !meta.is_empty() {
        arrow_field = arrow_field.with_metadata(meta);
    }
    Ok(arrow_field)
}

/// Convert a Delta Kernel `DataType` to an Arrow `DataType`.
pub(crate) fn kernel_type_to_arrow(dt: &KernelDataType) -> KernelResult<ArrowDataType> {
    match dt {
        KernelDataType::Primitive(p) => Ok(match p {
            PrimitiveType::String => ArrowDataType::Utf8,
            PrimitiveType::Long => ArrowDataType::Int64,
            PrimitiveType::Integer => ArrowDataType::Int32,
            PrimitiveType::Short => ArrowDataType::Int16,
            PrimitiveType::Byte => ArrowDataType::Int8,
            PrimitiveType::Float => ArrowDataType::Float32,
            PrimitiveType::Double => ArrowDataType::Float64,
            PrimitiveType::Boolean => ArrowDataType::Boolean,
            PrimitiveType::Binary => ArrowDataType::Binary,
            PrimitiveType::Date => ArrowDataType::Date32,
            PrimitiveType::Timestamp => {
                ArrowDataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
            }
            PrimitiveType::TimestampNtz => ArrowDataType::Timestamp(TimeUnit::Microsecond, None),
            PrimitiveType::Void => ArrowDataType::Null,
            PrimitiveType::Decimal(d) => {
                ArrowDataType::Decimal128(d.precision(), i8::try_from(d.scale()).unwrap_or(0))
            }
            PrimitiveType::IntervalDayTime(_) => {
                ArrowDataType::Interval(arrow_schema::IntervalUnit::DayTime)
            }
            PrimitiveType::IntervalYearMonth(_) => {
                ArrowDataType::Interval(arrow_schema::IntervalUnit::YearMonth)
            }
        }),
        KernelDataType::Array(arr) => {
            let elem = ArrowField::new(
                "element",
                kernel_type_to_arrow(arr.element_type())?,
                arr.contains_null(),
            );
            Ok(ArrowDataType::List(Arc::new(elem)))
        }
        KernelDataType::Struct(st) => {
            let fields: Vec<ArrowField> = st
                .fields()
                .map(kernel_field_to_arrow)
                .collect::<KernelResult<Vec<_>>>()?;
            Ok(ArrowDataType::Struct(ArrowFields::from(fields)))
        }
        KernelDataType::Map(m) => {
            let key_field = ArrowField::new("key", kernel_type_to_arrow(m.key_type())?, false);
            let val_field = ArrowField::new(
                "value",
                kernel_type_to_arrow(m.value_type())?,
                m.value_contains_null(),
            );
            let entry_struct = ArrowField::new(
                "entries",
                ArrowDataType::Struct(ArrowFields::from(vec![key_field, val_field])),
                false,
            );
            Ok(ArrowDataType::Map(Arc::new(entry_struct), false))
        }
        KernelDataType::Variant(st) | KernelDataType::File(st) => {
            let fields: Vec<ArrowField> = st
                .fields()
                .map(kernel_field_to_arrow)
                .collect::<KernelResult<Vec<_>>>()?;
            Ok(ArrowDataType::Struct(ArrowFields::from(fields)))
        }
    }
}

/// Convert an Arrow `Schema` to a Delta Kernel `StructType`.
pub(crate) fn arrow_schema_to_kernel(schema: &ArrowSchema) -> KernelResult<StructType> {
    let fields: Vec<StructField> = schema
        .fields()
        .iter()
        .map(|f| arrow_field_to_kernel(f))
        .collect::<KernelResult<Vec<_>>>()?;
    StructType::try_new(fields)
}

fn arrow_field_to_kernel(field: &ArrowField) -> KernelResult<StructField> {
    let dt = arrow_type_to_kernel(field.data_type())?;
    let mut sf = StructField::new(field.name(), dt, field.is_nullable());
    if let Some(id_str) = field.metadata().get(PARQUET_FIELD_ID_META_KEY)
        && let Ok(id) = id_str.parse::<i64>()
    {
        sf = sf.add_metadata([(
            ColumnMetadataKey::ParquetFieldId.as_ref().to_owned(),
            MetadataValue::Number(id),
        )]);
    }
    Ok(sf)
}

/// Convert an Arrow `DataType` to a Delta Kernel `DataType`.
pub(crate) fn arrow_type_to_kernel(dt: &ArrowDataType) -> KernelResult<KernelDataType> {
    match dt {
        ArrowDataType::Null => Ok(KernelDataType::Primitive(PrimitiveType::Void)),
        ArrowDataType::Boolean => Ok(KernelDataType::Primitive(PrimitiveType::Boolean)),
        ArrowDataType::Int8 => Ok(KernelDataType::Primitive(PrimitiveType::Byte)),
        ArrowDataType::Int16 => Ok(KernelDataType::Primitive(PrimitiveType::Short)),
        ArrowDataType::Int32 => Ok(KernelDataType::Primitive(PrimitiveType::Integer)),
        ArrowDataType::Int64 => Ok(KernelDataType::Primitive(PrimitiveType::Long)),
        ArrowDataType::Float32 => Ok(KernelDataType::Primitive(PrimitiveType::Float)),
        ArrowDataType::Float64 => Ok(KernelDataType::Primitive(PrimitiveType::Double)),
        ArrowDataType::Utf8 | ArrowDataType::LargeUtf8 | ArrowDataType::Utf8View => {
            Ok(KernelDataType::Primitive(PrimitiveType::String))
        }
        ArrowDataType::Binary | ArrowDataType::LargeBinary | ArrowDataType::BinaryView => {
            Ok(KernelDataType::Primitive(PrimitiveType::Binary))
        }
        ArrowDataType::Date32 | ArrowDataType::Date64 => {
            Ok(KernelDataType::Primitive(PrimitiveType::Date))
        }
        ArrowDataType::Timestamp(_, Some(_)) => {
            Ok(KernelDataType::Primitive(PrimitiveType::Timestamp))
        }
        ArrowDataType::Timestamp(_, None) => {
            Ok(KernelDataType::Primitive(PrimitiveType::TimestampNtz))
        }
        ArrowDataType::Decimal128(p, s) => {
            let scale = u8::try_from(*s).map_err(|_| {
                KernelError::Schema(format!("negative decimal scale {s} is unsupported"))
            })?;
            Ok(KernelDataType::Primitive(PrimitiveType::decimal(
                *p, scale,
            )?))
        }
        ArrowDataType::List(elem) | ArrowDataType::LargeList(elem) => {
            Ok(KernelDataType::Array(Box::new(ArrayType::new(
                arrow_type_to_kernel(elem.data_type())?,
                elem.is_nullable(),
            ))))
        }
        ArrowDataType::Struct(fields) => {
            let kfields: Vec<StructField> = fields
                .iter()
                .map(|f| arrow_field_to_kernel(f))
                .collect::<KernelResult<Vec<_>>>()?;
            Ok(KernelDataType::Struct(Box::new(StructType::try_new(
                kfields,
            )?)))
        }
        ArrowDataType::Map(entry_field, _) => {
            let ArrowDataType::Struct(kv) = entry_field.data_type() else {
                return Err(KernelError::Schema(
                    "Arrow Map entry must be Struct".to_owned(),
                ));
            };
            if kv.len() != 2 {
                return Err(KernelError::Schema(
                    "Arrow Map entry must have 2 fields".to_owned(),
                ));
            }
            Ok(KernelDataType::Map(Box::new(MapType::new(
                arrow_type_to_kernel(kv[0].data_type())?,
                arrow_type_to_kernel(kv[1].data_type())?,
                kv[1].is_nullable(),
            ))))
        }
        other => Err(KernelError::Unsupported(format!(
            "unsupported Arrow data type for Delta schema conversion: {other:?}"
        ))),
    }
}

/// Mapping from a logical Delta column to its physical Parquet name and optional column-mapping ID.
#[derive(Debug, Clone)]
pub(crate) struct MappedColumn {
    pub logical_name: String,
    pub physical_name: String,
    pub column_id: Option<i64>,
    pub arrow_field: ArrowField,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeltaColumnMappingMode {
    None,
    Name,
    Id,
}

/// Resolves logical Delta columns against physical Parquet files under `none`, `name`, or `id`
/// column mapping modes.
#[derive(Debug, Clone)]
pub(crate) struct ColumnMappingResolver {
    pub mode: DeltaColumnMappingMode,
    pub columns: Vec<MappedColumn>,
    pub logical_schema: SchemaRef,
    by_logical: HashMap<String, usize>,
}

impl ColumnMappingResolver {
    pub(crate) fn from_kernel_schema(
        logical: &StructType,
        mode: DeltaColumnMappingMode,
    ) -> KernelResult<Self> {
        let mut columns = Vec::with_capacity(logical.num_fields());
        let mut by_logical = HashMap::with_capacity(logical.num_fields());
        let mut arrow_fields = Vec::with_capacity(logical.num_fields());

        for (idx, field) in logical.fields().enumerate() {
            let physical_name = match mode {
                DeltaColumnMappingMode::None => field.name().clone(),
                DeltaColumnMappingMode::Name | DeltaColumnMappingMode::Id => {
                    match field.get_config_value(&ColumnMetadataKey::ColumnMappingPhysicalName) {
                        Some(MetadataValue::String(phys)) => phys.clone(),
                        _ => field.name().clone(),
                    }
                }
            };
            let column_id = match field.get_config_value(&ColumnMetadataKey::ColumnMappingId) {
                Some(MetadataValue::Number(id)) => Some(*id),
                _ => match field.get_config_value(&ColumnMetadataKey::ParquetFieldId) {
                    Some(MetadataValue::Number(id)) => Some(*id),
                    _ => None,
                },
            };
            let arrow_field = kernel_field_to_arrow(field)?;
            arrow_fields.push(arrow_field.clone());
            by_logical.insert(field.name().clone(), idx);
            columns.push(MappedColumn {
                logical_name: field.name().clone(),
                physical_name,
                column_id,
                arrow_field,
            });
        }

        Ok(Self {
            mode,
            columns,
            logical_schema: Arc::new(ArrowSchema::new(arrow_fields)),
            by_logical,
        })
    }

    pub(crate) fn physical_name(&self, logical_name: &str) -> Option<&str> {
        self.by_logical
            .get(logical_name)
            .map(|&idx| self.columns[idx].physical_name.as_str())
    }

    /// Build a `ProjectionMask` and physical-to-logical column rename plan for a Parquet file.
    pub(crate) fn build_parquet_projection(
        &self,
        schema_descr: &SchemaDescriptor,
        requested_logical: &[String],
    ) -> std::result::Result<(ProjectionMask, Vec<Option<usize>>, SchemaRef), String> {
        let root_cols = schema_descr.root_schema().get_fields();
        let mut root_indices = Vec::with_capacity(requested_logical.len());
        let mut out_fields = Vec::with_capacity(requested_logical.len());

        for logical_name in requested_logical {
            let Some(&col_idx) = self.by_logical.get(logical_name) else {
                return Err(format!("unknown logical column `{logical_name}`"));
            };
            let mapped = &self.columns[col_idx];
            let matched_root = match self.mode {
                DeltaColumnMappingMode::Id => {
                    let target_id = mapped.column_id.and_then(|id| i32::try_from(id).ok());
                    target_id.and_then(|tid| {
                        root_cols.iter().position(|t| {
                            t.get_basic_info().has_id() && t.get_basic_info().id() == tid
                        })
                    })
                }
                DeltaColumnMappingMode::Name | DeltaColumnMappingMode::None => root_cols
                    .iter()
                    .position(|t| t.name() == mapped.physical_name),
            };

            if matched_root.is_none() && !mapped.arrow_field.is_nullable() {
                return Err(format!(
                    "Parquet file missing non-nullable physical column `{}` (logical `{}`)",
                    mapped.physical_name, mapped.logical_name
                ));
            }
            root_indices.push(matched_root);
            out_fields.push(mapped.arrow_field.clone());
        }

        let mask = ProjectionMask::roots(schema_descr, root_indices.iter().flatten().copied());
        let out_schema = Arc::new(ArrowSchema::new(out_fields));
        Ok((mask, root_indices, out_schema))
    }

    /// Rename and reorder a decoded physical `RecordBatch` to match `logical_target_schema`.
    pub(crate) fn remap_batch(
        &self,
        batch: RecordBatch,
        schema_descr: &SchemaDescriptor,
        requested_logical: &[String],
        root_indices: &[Option<usize>],
        logical_target_schema: &SchemaRef,
    ) -> std::result::Result<RecordBatch, String> {
        let root_fields = schema_descr.root_schema().get_fields();
        let num_rows = batch.num_rows();
        let mut arrays = Vec::with_capacity(requested_logical.len());
        for (idx, root_idx_opt) in root_indices.iter().enumerate() {
            match root_idx_opt {
                Some(root_idx) => {
                    let phys_name = root_fields[*root_idx].name();
                    let Some(col) = batch.column_by_name(phys_name) else {
                        return Err(format!(
                            "decoded Parquet batch missing physical column `{phys_name}`"
                        ));
                    };
                    arrays.push(Arc::clone(col));
                }
                None => {
                    let target_field = logical_target_schema.field(idx);
                    arrays.push(arrow_array::new_null_array(
                        target_field.data_type(),
                        num_rows,
                    ));
                }
            }
        }
        RecordBatch::try_new_with_options(
            Arc::clone(logical_target_schema),
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(num_rows)),
        )
        .map_err(|e| format!("failed to remap batch to logical schema: {e}"))
    }
}
