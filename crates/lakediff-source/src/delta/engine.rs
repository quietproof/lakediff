use std::sync::Arc;

use arrow_array::types::{
    Date32Type, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, TimestampMicrosecondType,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, LargeListArray, LargeStringArray, ListArray, MapArray,
    RecordBatch, RecordBatchOptions, StringArray, StringViewArray, StructArray, cast::AsArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
use bytes::Bytes;
use delta_kernel::arrow::compute::{cast, filter_record_batch};
use delta_kernel::engine_data::{
    EngineData, GetData, ListItem, MapItem, RowVisitor, StringArrayAccessor,
};
use delta_kernel::expressions::{ArrayData, ColumnName, PredicateRef};
use delta_kernel::schema::{ColumnMetadataKey, MetadataValue, SchemaRef as KernelSchemaRef};
use delta_kernel::{
    Engine, EvaluationHandler, FileDataReadResultIterator, FileMeta, FileSlice, JsonHandler,
    KernelError, KernelResult, KernelResultIterator, ParquetFooter, ParquetHandler, StorageHandler,
    reserved_field_ids,
};
use futures::TryStreamExt;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value as JsonValue;
use tokio::runtime::Handle;
use url::Url;

use super::eval::{LakediffEvaluationHandler, array_data_to_arrow, json_values_to_record_batch};
use super::schema::{arrow_schema_to_kernel, kernel_field_to_arrow, kernel_schema_to_arrow};

/// Thin `delta_kernel::Engine` backed by `lakediff`'s `ObjectStore`, `parquet 60.2`, and `arrow 60.2`.
pub(crate) struct LakediffDeltaEngine {
    storage: Arc<LakediffStorageHandler>,
    json: Arc<LakediffJsonHandler>,
    parquet: Arc<LakediffParquetHandler>,
    evaluation: Arc<LakediffEvaluationHandler>,
}

impl LakediffDeltaEngine {
    pub(crate) fn new(store: Arc<dyn ObjectStore>, handle: Handle) -> Self {
        let storage = Arc::new(LakediffStorageHandler { store, handle });
        let json = Arc::new(LakediffJsonHandler {
            storage: Arc::clone(&storage),
        });
        let parquet = Arc::new(LakediffParquetHandler {
            storage: Arc::clone(&storage),
        });
        let evaluation = Arc::new(LakediffEvaluationHandler);
        Self {
            storage,
            json,
            parquet,
            evaluation,
        }
    }
}

impl Engine for LakediffDeltaEngine {
    fn evaluation_handler(&self) -> Arc<dyn EvaluationHandler> {
        Arc::clone(&self.evaluation) as Arc<dyn EvaluationHandler>
    }

    fn storage_handler(&self) -> Arc<dyn StorageHandler> {
        Arc::clone(&self.storage) as Arc<dyn StorageHandler>
    }

    fn json_handler(&self) -> Arc<dyn JsonHandler> {
        Arc::clone(&self.json) as Arc<dyn JsonHandler>
    }

    fn parquet_handler(&self) -> Arc<dyn ParquetHandler> {
        Arc::clone(&self.parquet) as Arc<dyn ParquetHandler>
    }
}

/// Wrapper around Arrow `RecordBatch` implementing `delta_kernel::EngineData`.
#[derive(Debug, Clone)]
pub(crate) struct ArrowBatchData(pub(crate) RecordBatch);

impl EngineData for ArrowBatchData {
    fn visit_rows(
        &self,
        column_names: &[ColumnName],
        visitor: &mut dyn RowVisitor,
    ) -> KernelResult<()> {
        let mut resolved: Vec<Option<(ArrayRef, Vec<NullBuffer>)>> =
            Vec::with_capacity(column_names.len());
        for col_name in column_names {
            resolved.push(resolve_column_path(&self.0, col_name));
        }

        let wrappers: Vec<ArrowColumnGetter> =
            resolved.into_iter().map(ArrowColumnGetter::new).collect();
        let getters: Vec<&dyn GetData<'_>> =
            wrappers.iter().map(|w| w as &dyn GetData<'_>).collect();
        visitor.visit(self.0.num_rows(), &getters)
    }

    fn len(&self) -> usize {
        self.0.num_rows()
    }

    fn append_columns(
        &self,
        schema: KernelSchemaRef,
        columns: Vec<ArrayData>,
    ) -> KernelResult<Box<dyn EngineData>> {
        if schema.num_fields() != columns.len() {
            return Err(KernelError::Generic(format!(
                "append_columns schema field count ({}) != columns len ({})",
                schema.num_fields(),
                columns.len()
            )));
        }
        let mut fields: Vec<ArrowField> = self
            .0
            .schema()
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        let mut arrays: Vec<ArrayRef> = self.0.columns().to_vec();

        for (field, arr_data) in schema.fields().zip(columns) {
            let arrow_field = kernel_field_to_arrow(field)?;
            let arrow_arr = array_data_to_arrow(&arr_data, arrow_field.data_type())?;
            if arrow_arr.len() != self.0.num_rows() {
                return Err(KernelError::Generic(format!(
                    "appended column `{}` length {} != batch len {}",
                    field.name(),
                    arrow_arr.len(),
                    self.0.num_rows()
                )));
            }
            fields.push(arrow_field);
            arrays.push(arrow_arr);
        }

        let new_schema = Arc::new(ArrowSchema::new(fields));
        let batch = RecordBatch::try_new_with_options(
            new_schema,
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(self.0.num_rows())),
        )
        .map_err(KernelError::generic_err)?;
        Ok(Box::new(ArrowBatchData(batch)))
    }

    fn apply_selection_vector(
        self: Box<Self>,
        mut selection_vector: Vec<bool>,
    ) -> KernelResult<Box<dyn EngineData>> {
        if selection_vector.len() > self.0.num_rows() {
            return Err(KernelError::InvalidSelectionVector(format!(
                "selection vector len {} > data len {}",
                selection_vector.len(),
                self.0.num_rows()
            )));
        }
        if selection_vector.is_empty() {
            return Ok(self);
        }
        if selection_vector.len() < self.0.num_rows() {
            selection_vector.resize(self.0.num_rows(), true);
        }
        let mask = BooleanArray::from(selection_vector);
        let filtered = filter_record_batch(&self.0, &mask).map_err(KernelError::generic_err)?;
        Ok(Box::new(ArrowBatchData(filtered)))
    }

    fn has_field(&self, name: &ColumnName) -> bool {
        let path = name.path();
        if path.is_empty() {
            return false;
        }
        let schema = self.0.schema();
        let Ok(mut field) = schema.field_with_name(&path[0]) else {
            return false;
        };
        for seg in &path[1..] {
            let ArrowDataType::Struct(children) = field.data_type() else {
                return false;
            };
            let Some((_, child)) = children.find(seg) else {
                return false;
            };
            field = child;
        }
        true
    }
}

fn resolve_column_path(
    batch: &RecordBatch,
    path: &ColumnName,
) -> Option<(ArrayRef, Vec<NullBuffer>)> {
    let mut segs = path.path().iter();
    let first = segs.next()?;
    let mut current: ArrayRef = Arc::clone(batch.column_by_name(first)?);
    let mut parent_nulls = Vec::new();
    for seg in segs {
        let st = current.as_any().downcast_ref::<StructArray>()?;
        if let Some(nb) = st.nulls() {
            parent_nulls.push(nb.clone());
        }
        current = Arc::clone(st.column_by_name(seg)?);
    }
    Some((current, parent_nulls))
}

struct ArrowColumnGetter {
    inner: Option<(ArrayRef, Vec<NullBuffer>)>,
    list_values: Option<OwnedStringAccessor>,
    map_keys: Option<OwnedStringAccessor>,
    map_values: Option<OwnedStringAccessor>,
}

enum OwnedStringAccessor {
    Utf8(StringArray),
    LargeUtf8(LargeStringArray),
    Utf8View(StringViewArray),
}

impl OwnedStringAccessor {
    fn try_from_array(arr: &dyn Array) -> Option<Self> {
        if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
            Some(Self::Utf8(a.clone()))
        } else if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
            Some(Self::LargeUtf8(a.clone()))
        } else {
            arr.as_any()
                .downcast_ref::<StringViewArray>()
                .map(|a| Self::Utf8View(a.clone()))
        }
    }
}

impl StringArrayAccessor for OwnedStringAccessor {
    fn len(&self) -> usize {
        match self {
            Self::Utf8(a) => a.len(),
            Self::LargeUtf8(a) => a.len(),
            Self::Utf8View(a) => a.len(),
        }
    }

    fn is_valid(&self, index: usize) -> bool {
        match self {
            Self::Utf8(a) => a.is_valid(index),
            Self::LargeUtf8(a) => a.is_valid(index),
            Self::Utf8View(a) => a.is_valid(index),
        }
    }

    fn value(&self, index: usize) -> &str {
        match self {
            Self::Utf8(a) => a.value(index),
            Self::LargeUtf8(a) => a.value(index),
            Self::Utf8View(a) => a.value(index),
        }
    }
}

impl ArrowColumnGetter {
    fn new(inner: Option<(ArrayRef, Vec<NullBuffer>)>) -> Self {
        let mut list_values = None;
        let mut map_keys = None;
        let mut map_values = None;
        if let Some((ref arr, _)) = inner {
            if let Some(list) = arr.as_any().downcast_ref::<ListArray>() {
                list_values = OwnedStringAccessor::try_from_array(list.values().as_ref());
            } else if let Some(list) = arr.as_any().downcast_ref::<LargeListArray>() {
                list_values = OwnedStringAccessor::try_from_array(list.values().as_ref());
            } else if let Some(map) = arr.as_any().downcast_ref::<MapArray>() {
                map_keys = OwnedStringAccessor::try_from_array(map.keys().as_ref());
                map_values = OwnedStringAccessor::try_from_array(map.values().as_ref());
            }
        }
        Self {
            inner,
            list_values,
            map_keys,
            map_values,
        }
    }

    fn is_valid_at(&self, row_index: usize) -> Option<&ArrayRef> {
        let (arr, parent_nulls) = self.inner.as_ref()?;
        for nb in parent_nulls {
            if nb.is_null(row_index) {
                return None;
            }
        }
        if arr.is_null(row_index) {
            return None;
        }
        Some(arr)
    }
}

impl<'a> GetData<'a> for ArrowColumnGetter {
    fn get_bool(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<bool>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let a = arr
            .as_ref()
            .as_boolean_opt()
            .ok_or_else(|| KernelError::UnexpectedColumnType(format!("{:?}", arr.data_type())))?;
        Ok(Some(a.value(row_index)))
    }

    fn get_byte(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<i8>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let a = arr
            .as_ref()
            .as_primitive_opt::<Int8Type>()
            .ok_or_else(|| KernelError::UnexpectedColumnType(format!("{:?}", arr.data_type())))?;
        Ok(Some(a.value(row_index)))
    }

    fn get_short(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<i16>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let a = arr
            .as_ref()
            .as_primitive_opt::<Int16Type>()
            .ok_or_else(|| KernelError::UnexpectedColumnType(format!("{:?}", arr.data_type())))?;
        Ok(Some(a.value(row_index)))
    }

    fn get_int(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<i32>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let a = arr
            .as_ref()
            .as_primitive_opt::<Int32Type>()
            .ok_or_else(|| KernelError::UnexpectedColumnType(format!("{:?}", arr.data_type())))?;
        Ok(Some(a.value(row_index)))
    }

    fn get_long(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<i64>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        if let Some(a) = arr.as_ref().as_primitive_opt::<Int64Type>() {
            return Ok(Some(a.value(row_index)));
        }
        if let Some(a) = arr.as_ref().as_primitive_opt::<Int32Type>() {
            return Ok(Some(i64::from(a.value(row_index))));
        }
        Err(KernelError::UnexpectedColumnType(format!(
            "{:?}",
            arr.data_type()
        )))
    }

    fn get_float(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<f32>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let a = arr
            .as_ref()
            .as_primitive_opt::<Float32Type>()
            .ok_or_else(|| KernelError::UnexpectedColumnType(format!("{:?}", arr.data_type())))?;
        Ok(Some(a.value(row_index)))
    }

    fn get_double(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<f64>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let a = arr
            .as_ref()
            .as_primitive_opt::<Float64Type>()
            .ok_or_else(|| KernelError::UnexpectedColumnType(format!("{:?}", arr.data_type())))?;
        Ok(Some(a.value(row_index)))
    }

    fn get_date(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<i32>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let a = arr
            .as_ref()
            .as_primitive_opt::<Date32Type>()
            .ok_or_else(|| KernelError::UnexpectedColumnType(format!("{:?}", arr.data_type())))?;
        Ok(Some(a.value(row_index)))
    }

    fn get_timestamp(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<i64>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let a = arr
            .as_ref()
            .as_primitive_opt::<TimestampMicrosecondType>()
            .ok_or_else(|| KernelError::UnexpectedColumnType(format!("{:?}", arr.data_type())))?;
        Ok(Some(a.value(row_index)))
    }

    fn get_decimal(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<i128>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let a = arr
            .as_ref()
            .as_primitive_opt::<Decimal128Type>()
            .ok_or_else(|| KernelError::UnexpectedColumnType(format!("{:?}", arr.data_type())))?;
        Ok(Some(a.value(row_index)))
    }

    fn get_str(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<&'a str>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
            Ok(Some(a.value(row_index)))
        } else if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
            Ok(Some(a.value(row_index)))
        } else if let Some(a) = arr.as_any().downcast_ref::<StringViewArray>() {
            Ok(Some(a.value(row_index)))
        } else {
            Err(KernelError::UnexpectedColumnType(format!(
                "{:?}",
                arr.data_type()
            )))
        }
    }

    fn get_binary(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<&'a [u8]>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let a = arr
            .as_ref()
            .as_binary_opt::<i32>()
            .ok_or_else(|| KernelError::UnexpectedColumnType(format!("{:?}", arr.data_type())))?;
        Ok(Some(a.value(row_index)))
    }

    fn get_list(
        &'a self,
        row_index: usize,
        _field_name: &str,
    ) -> KernelResult<Option<ListItem<'a>>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let Some(ref accessor) = self.list_values else {
            return Err(KernelError::UnexpectedColumnType(format!(
                "{:?}",
                arr.data_type()
            )));
        };
        if let Some(list) = arr.as_any().downcast_ref::<ListArray>() {
            let offsets = list.value_offsets();
            let start = usize::try_from(offsets[row_index]).unwrap_or(0);
            let end = usize::try_from(offsets[row_index + 1]).unwrap_or(start);
            return Ok(Some(ListItem::new(accessor, start..end)));
        }
        if let Some(list) = arr.as_any().downcast_ref::<LargeListArray>() {
            let offsets = list.value_offsets();
            let start = usize::try_from(offsets[row_index]).unwrap_or(0);
            let end = usize::try_from(offsets[row_index + 1]).unwrap_or(start);
            return Ok(Some(ListItem::new(accessor, start..end)));
        }
        Err(KernelError::UnexpectedColumnType(format!(
            "{:?}",
            arr.data_type()
        )))
    }

    fn get_map(&'a self, row_index: usize, _field_name: &str) -> KernelResult<Option<MapItem<'a>>> {
        let Some(arr) = self.is_valid_at(row_index) else {
            return Ok(None);
        };
        let (Some(keys), Some(values)) = (&self.map_keys, &self.map_values) else {
            return Err(KernelError::UnexpectedColumnType(format!(
                "{:?}",
                arr.data_type()
            )));
        };
        if let Some(map) = arr.as_any().downcast_ref::<MapArray>() {
            let offsets = map.value_offsets();
            let start = usize::try_from(offsets[row_index]).unwrap_or(0);
            let end = usize::try_from(offsets[row_index + 1]).unwrap_or(start);
            return Ok(Some(MapItem::new(keys, values, start..end)));
        }
        Err(KernelError::UnexpectedColumnType(format!(
            "{:?}",
            arr.data_type()
        )))
    }
}

// ============================================================================
// StorageHandler
// ============================================================================

struct LakediffStorageHandler {
    store: Arc<dyn ObjectStore>,
    handle: Handle,
}

pub(crate) fn url_to_object_path(url: &Url) -> KernelResult<ObjectPath> {
    let raw_path = crate::uri::percent_decode(url.path());
    let trimmed = raw_path.trim_start_matches('/');
    ObjectPath::parse(trimmed).map_err(|e| {
        KernelError::InvalidTableLocation(format!("invalid object path `{trimmed}`: {e}"))
    })
}

fn object_path_to_url(base: &Url, path: &ObjectPath) -> KernelResult<Url> {
    let mut out = base.clone();
    let p = format!("/{}", path.as_ref());
    out.set_path(&p);
    Ok(out)
}

impl StorageHandler for LakediffStorageHandler {
    fn list_from(
        &self,
        path: &Url,
        end: Option<&Url>,
    ) -> KernelResult<Box<dyn KernelResultIterator<FileMeta>>> {
        let store = Arc::clone(&self.store);
        let start_path = url_to_object_path(path)?;
        let is_dir_like = path.path().ends_with('/');
        let parent_prefix = if is_dir_like {
            start_path.clone()
        } else {
            let s = start_path.as_ref();
            match s.rfind('/') {
                Some(idx) => ObjectPath::from(&s[..idx]),
                None => ObjectPath::default(),
            }
        };
        let end_decoded = end.map(|u| {
            crate::uri::percent_decode(u.path())
                .trim_start_matches('/')
                .to_owned()
        });
        let start_str = start_path.as_ref().to_owned();
        let base_url = path.clone();

        let metas: Vec<KernelResult<FileMeta>> = tokio::task::block_in_place(|| {
            self.handle.block_on(async move {
                let mut stream = store.list(Some(&parent_prefix));
                let mut collected = Vec::new();
                while let Some(meta) = stream.try_next().await.map_err(KernelError::generic_err)? {
                    let loc = meta.location.as_ref();
                    if !is_dir_like && loc <= start_str.as_str() {
                        continue;
                    }
                    if let Some(ref end_s) = end_decoded
                        && loc >= end_s.as_str()
                    {
                        continue;
                    }
                    let url = object_path_to_url(&base_url, &meta.location)?;
                    let last_modified = meta.last_modified.timestamp_millis();
                    collected.push(Ok(FileMeta {
                        location: url,
                        last_modified,
                        size: meta.size,
                    }));
                }
                collected.sort_by(|a, b| match (a, b) {
                    (Ok(x), Ok(y)) => x.location.as_str().cmp(y.location.as_str()),
                    _ => std::cmp::Ordering::Equal,
                });
                Ok::<_, KernelError>(collected)
            })
        })?;

        Ok(Box::new(metas.into_iter()))
    }

    fn read_files(
        &self,
        files: Vec<FileSlice>,
    ) -> KernelResult<Box<dyn KernelResultIterator<Bytes>>> {
        let store = Arc::clone(&self.store);
        let results: Vec<KernelResult<Bytes>> = tokio::task::block_in_place(|| {
            self.handle.block_on(async move {
                let mut out = Vec::with_capacity(files.len());
                for (url, range) in files {
                    let obj_path = match url_to_object_path(&url) {
                        Ok(p) => p,
                        Err(e) => {
                            out.push(Err(e));
                            continue;
                        }
                    };
                    let res = if let Some(r) = range {
                        store.get_range(&obj_path, r).await
                    } else {
                        match store.get(&obj_path).await {
                            Ok(get_res) => get_res.bytes().await,
                            Err(e) => Err(e),
                        }
                    };
                    match res {
                        Ok(bytes) => out.push(Ok(bytes)),
                        Err(object_store::Error::NotFound { path, .. }) => {
                            out.push(Err(KernelError::FileNotFound(path)));
                        }
                        Err(e) => out.push(Err(KernelError::generic_err(e))),
                    }
                }
                out
            })
        });
        Ok(Box::new(results.into_iter()))
    }

    fn copy_atomic(&self, _src: &Url, _dest: &Url) -> KernelResult<()> {
        Err(KernelError::unsupported(
            "read-only Delta engine cannot copy",
        ))
    }

    fn put(&self, _path: &Url, _data: Bytes, _overwrite: bool) -> KernelResult<()> {
        Err(KernelError::unsupported(
            "read-only Delta engine cannot put",
        ))
    }

    fn head(&self, path: &Url) -> KernelResult<FileMeta> {
        let obj_path = url_to_object_path(path)?;
        let store = Arc::clone(&self.store);
        let url = path.clone();
        tokio::task::block_in_place(|| {
            self.handle.block_on(async move {
                match store.head(&obj_path).await {
                    Ok(meta) => Ok(FileMeta {
                        location: url,
                        last_modified: meta.last_modified.timestamp_millis(),
                        size: meta.size,
                    }),
                    Err(object_store::Error::NotFound { path, .. }) => {
                        Err(KernelError::FileNotFound(path))
                    }
                    Err(e) => Err(KernelError::generic_err(e)),
                }
            })
        })
    }

    fn delete(&self, _path: &Url) -> KernelResult<()> {
        Err(KernelError::unsupported(
            "read-only Delta engine cannot delete",
        ))
    }
}

// ============================================================================
// JsonHandler
// ============================================================================

struct LakediffJsonHandler {
    storage: Arc<LakediffStorageHandler>,
}

impl JsonHandler for LakediffJsonHandler {
    fn parse_json(
        &self,
        json_strings: Box<dyn EngineData>,
        output_schema: KernelSchemaRef,
    ) -> KernelResult<Box<dyn EngineData>> {
        let batch_data = json_strings
            .as_ref()
            .any_ref()
            .downcast_ref::<ArrowBatchData>()
            .ok_or_else(|| {
                KernelError::Generic("expected ArrowBatchData in parse_json".to_owned())
            })?;
        if batch_data.0.num_columns() != 1 {
            return Err(KernelError::Generic(format!(
                "parse_json expected 1 column, got {}",
                batch_data.0.num_columns()
            )));
        }
        let col = batch_data.0.column(0);
        let mut parsed_rows: Vec<Option<JsonValue>> = Vec::with_capacity(batch_data.0.num_rows());
        for i in 0..batch_data.0.num_rows() {
            if col.is_null(i) {
                parsed_rows.push(None);
                continue;
            }
            let s = extract_str_at(col.as_ref(), i)?;
            if s.trim().is_empty() {
                parsed_rows.push(None);
                continue;
            }
            match serde_json::from_str::<JsonValue>(s) {
                Ok(v) => parsed_rows.push(Some(v)),
                Err(e) => {
                    return Err(KernelError::Generic(format!(
                        "corrupt JSON in Delta log row {i}: {e}"
                    )));
                }
            }
        }
        let batch = json_values_to_record_batch(&parsed_rows, &output_schema)?;
        Ok(Box::new(ArrowBatchData(batch)))
    }

    fn read_json_files(
        &self,
        files: &[FileMeta],
        physical_schema: KernelSchemaRef,
        _predicate: Option<PredicateRef>,
    ) -> KernelResult<FileDataReadResultIterator> {
        let slices: Vec<FileSlice> = files.iter().map(|f| (f.location.clone(), None)).collect();
        let bytes_iter = self.storage.read_files(slices)?;
        let mut batches: Vec<KernelResult<Box<dyn EngineData>>> = Vec::new();
        for (file_meta, res) in files.iter().zip(bytes_iter) {
            let bytes = res?;
            let text = std::str::from_utf8(&bytes).map_err(|e| {
                KernelError::Generic(format!("invalid UTF-8 in JSON log file: {e}"))
            })?;
            let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
            let num_lines = lines.len();
            let str_arr = Arc::new(StringArray::from(lines)) as ArrayRef;
            let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "json",
                ArrowDataType::Utf8,
                true,
            )]));
            let input_batch = RecordBatch::try_new_with_options(
                arrow_schema,
                vec![str_arr],
                &RecordBatchOptions::new().with_row_count(Some(num_lines)),
            )
            .map_err(|e| KernelError::Generic(format!("read_json_files batch error: {e}")))?;
            let parsed = self.parse_json(
                Box::new(ArrowBatchData(input_batch)),
                Arc::clone(&physical_schema),
            )?;
            let parsed_batch = parsed
                .as_ref()
                .any_ref()
                .downcast_ref::<ArrowBatchData>()
                .ok_or_else(|| KernelError::Generic("expected ArrowBatchData".to_owned()))?
                .0
                .clone();
            let enriched =
                inject_file_name_col(parsed_batch, &physical_schema, &file_meta.location)?;
            batches.push(Ok(Box::new(ArrowBatchData(enriched))));
        }
        Ok(Box::new(batches.into_iter()))
    }

    fn write_json_file(
        &self,
        _path: &Url,
        _data: Box<dyn KernelResultIterator<delta_kernel::engine_data::FilteredEngineData> + '_>,
        _overwrite: bool,
    ) -> KernelResult<delta_kernel::FileSize> {
        Err(KernelError::unsupported(
            "read-only Delta engine cannot write JSON",
        ))
    }
}

fn extract_str_at(arr: &dyn Array, idx: usize) -> KernelResult<&str> {
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        Ok(a.value(idx))
    } else if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        Ok(a.value(idx))
    } else if let Some(a) = arr.as_any().downcast_ref::<StringViewArray>() {
        Ok(a.value(idx))
    } else {
        Err(KernelError::UnexpectedColumnType(format!(
            "{:?}",
            arr.data_type()
        )))
    }
}

// ============================================================================
// ParquetHandler
// ============================================================================

struct LakediffParquetHandler {
    storage: Arc<LakediffStorageHandler>,
}

impl ParquetHandler for LakediffParquetHandler {
    fn read_parquet_files(
        &self,
        files: &[FileMeta],
        physical_schema: KernelSchemaRef,
        _predicate: Option<PredicateRef>,
    ) -> KernelResult<FileDataReadResultIterator> {
        let slices: Vec<FileSlice> = files.iter().map(|f| (f.location.clone(), None)).collect();
        let bytes_iter = self.storage.read_files(slices)?;
        let mut out: Vec<KernelResult<Box<dyn EngineData>>> = Vec::new();

        for (file_meta, res) in files.iter().zip(bytes_iter) {
            let bytes = res?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)
                .map_err(KernelError::generic_err)?;
            let parquet_schema_descr = builder.metadata().file_metadata().schema_descr_ptr();
            let root_fields = parquet_schema_descr.root_schema().get_fields();

            let mut proj_indices = Vec::new();
            let mut matched_phys_names: Vec<Option<String>> =
                Vec::with_capacity(physical_schema.num_fields());

            for kfield in physical_schema.fields() {
                let target_id = kfield
                    .get_config_value(&ColumnMetadataKey::ParquetFieldId)
                    .or_else(|| kfield.get_config_value(&ColumnMetadataKey::ColumnMappingId))
                    .and_then(|v| match v {
                        MetadataValue::Number(n) => i32::try_from(*n).ok(),
                        _ => None,
                    });
                let found_idx = target_id
                    .and_then(|id| {
                        root_fields.iter().position(|t| {
                            t.get_basic_info().has_id() && t.get_basic_info().id() == id
                        })
                    })
                    .or_else(|| root_fields.iter().position(|t| t.name() == kfield.name()));
                if let Some(idx) = found_idx {
                    proj_indices.push(idx);
                    matched_phys_names.push(Some(root_fields[idx].name().to_owned()));
                } else if kfield.is_nullable() {
                    matched_phys_names.push(None);
                } else {
                    return Err(KernelError::MissingColumn(kfield.name().clone()));
                }
            }

            let mask = ProjectionMask::roots(&parquet_schema_descr, proj_indices);
            let reader = builder
                .with_projection(mask)
                .build()
                .map_err(KernelError::generic_err)?;

            let target_arrow_schema = Arc::new(kernel_schema_to_arrow(&physical_schema)?);
            for batch_res in reader {
                let batch = batch_res.map_err(KernelError::generic_err)?;
                let num_rows = batch.num_rows();
                let mut cols: Vec<ArrayRef> = Vec::with_capacity(physical_schema.num_fields());
                for (i, kfield) in physical_schema.fields().enumerate() {
                    let target_dt = target_arrow_schema.field(i).data_type();
                    let is_file_name_col = kfield.name() == "_file"
                        || kfield
                            .get_config_value(&ColumnMetadataKey::ParquetFieldId)
                            .is_some_and(|v| matches!(v, MetadataValue::Number(id) if *id == reserved_field_ids::FILE_NAME));
                    if is_file_name_col {
                        let vals = vec![file_meta.location.as_str(); num_rows];
                        cols.push(Arc::new(StringArray::from(vals)) as ArrayRef);
                    } else if let Some(ref phys_name) = matched_phys_names[i] {
                        let col = batch
                            .column_by_name(phys_name)
                            .ok_or_else(|| KernelError::MissingColumn(phys_name.clone()))?;
                        let coerced = coerce_arrow_array(col, target_dt, kfield.data_type())?;
                        cols.push(coerced);
                    } else {
                        cols.push(arrow_array::new_null_array(target_dt, num_rows));
                    }
                }
                let out_batch = RecordBatch::try_new_with_options(
                    Arc::clone(&target_arrow_schema),
                    cols,
                    &RecordBatchOptions::new().with_row_count(Some(num_rows)),
                )
                .map_err(KernelError::generic_err)?;
                out.push(Ok(Box::new(ArrowBatchData(out_batch))));
            }
        }

        Ok(Box::new(out.into_iter()))
    }

    fn write_parquet_file(
        &self,
        _location: Url,
        _data: Box<dyn KernelResultIterator<Box<dyn EngineData>>>,
    ) -> KernelResult<delta_kernel::FileSize> {
        Err(KernelError::unsupported(
            "read-only Delta engine cannot write Parquet",
        ))
    }

    fn read_parquet_footer(&self, file: &FileMeta) -> KernelResult<ParquetFooter> {
        let mut iter = self
            .storage
            .read_files(vec![(file.location.clone(), None)])?;
        let bytes = iter
            .next()
            .ok_or_else(|| KernelError::FileNotFound(file.location.to_string()))??;
        let builder =
            ParquetRecordBatchReaderBuilder::try_new(bytes).map_err(KernelError::generic_err)?;
        let kernel_schema = arrow_schema_to_kernel(builder.schema().as_ref())?;
        Ok(ParquetFooter {
            schema: Arc::new(kernel_schema),
        })
    }
}

fn inject_file_name_col(
    batch: RecordBatch,
    physical_schema: &KernelSchemaRef,
    location: &Url,
) -> KernelResult<RecordBatch> {
    let num_rows = batch.num_rows();
    let mut cols = batch.columns().to_vec();
    let mut changed = false;
    for (i, kfield) in physical_schema.fields().enumerate() {
        let is_file_name_col = kfield.name() == "_file"
            || kfield
                .get_config_value(&ColumnMetadataKey::ParquetFieldId)
                .is_some_and(|v| matches!(v, MetadataValue::Number(id) if *id == reserved_field_ids::FILE_NAME));
        if is_file_name_col {
            let vals = vec![location.as_str(); num_rows];
            cols[i] = Arc::new(StringArray::from(vals)) as ArrayRef;
            changed = true;
        }
    }
    if !changed {
        return Ok(batch);
    }
    RecordBatch::try_new_with_options(
        batch.schema(),
        cols,
        &RecordBatchOptions::new().with_row_count(Some(num_rows)),
    )
    .map_err(KernelError::generic_err)
}

fn coerce_arrow_array(
    arr: &ArrayRef,
    target_dt: &ArrowDataType,
    _kernel_dt: &delta_kernel::schema::DataType,
) -> KernelResult<ArrayRef> {
    if arr.data_type() == target_dt {
        return Ok(Arc::clone(arr));
    }
    if let (ArrowDataType::Struct(_), ArrowDataType::Struct(dst_fields)) =
        (arr.data_type(), target_dt)
        && let Some(st) = arr.as_any().downcast_ref::<StructArray>()
    {
        let num_rows = st.len();
        let mut out_cols = Vec::with_capacity(dst_fields.len());
        for dst_f in dst_fields {
            if let Some(src_col) = st.column_by_name(dst_f.name()) {
                out_cols.push(coerce_arrow_array(src_col, dst_f.data_type(), _kernel_dt)?);
            } else if dst_f.is_nullable() {
                out_cols.push(arrow_array::new_null_array(dst_f.data_type(), num_rows));
            } else {
                return Err(KernelError::MissingColumn(dst_f.name().clone()));
            }
        }
        let out_st = StructArray::try_new(dst_fields.clone(), out_cols, st.nulls().cloned())
            .map_err(KernelError::generic_err)?;
        return Ok(Arc::new(out_st) as ArrayRef);
    }
    if let (ArrowDataType::Map(_, _), ArrowDataType::Map(dst_entry, sorted)) =
        (arr.data_type(), target_dt)
        && let Some(map_arr) = arr.as_any().downcast_ref::<MapArray>()
        && let ArrowDataType::Struct(dst_kv) = dst_entry.data_type()
    {
        let keys = coerce_arrow_array(map_arr.keys(), dst_kv[0].data_type(), _kernel_dt)?;
        let vals = coerce_arrow_array(map_arr.values(), dst_kv[1].data_type(), _kernel_dt)?;
        let entries = StructArray::try_new(dst_kv.clone(), vec![keys, vals], None)
            .map_err(KernelError::generic_err)?;
        let out_map = MapArray::try_new(
            Arc::clone(dst_entry),
            map_arr.offsets().clone(),
            entries,
            map_arr.nulls().cloned(),
            *sorted,
        )
        .map_err(KernelError::generic_err)?;
        return Ok(Arc::new(out_map) as ArrayRef);
    }
    if let (ArrowDataType::List(_), ArrowDataType::List(dst_elem)) = (arr.data_type(), target_dt)
        && let Some(list_arr) = arr.as_any().downcast_ref::<ListArray>()
    {
        let vals = coerce_arrow_array(list_arr.values(), dst_elem.data_type(), _kernel_dt)?;
        let out_list = ListArray::try_new(
            Arc::clone(dst_elem),
            list_arr.offsets().clone(),
            vals,
            list_arr.nulls().cloned(),
        )
        .map_err(KernelError::generic_err)?;
        return Ok(Arc::new(out_list) as ArrayRef);
    }
    cast(arr.as_ref(), target_dt).map_err(KernelError::generic_err)
}
