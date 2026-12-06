use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::builder::{
    ArrayBuilder, BinaryBuilder, BooleanBuilder, Date32Builder, Decimal128Builder, Float32Builder,
    Float64Builder, Int8Builder, Int16Builder, Int32Builder, Int64Builder, ListBuilder, MapBuilder,
    NullBuilder, StringBuilder, StructBuilder, TimestampMicrosecondBuilder,
};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, LargeStringArray, MapArray, RecordBatch, RecordBatchOptions,
    StringArray, StringViewArray, StructArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{
    DataType as ArrowDataType, Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema,
};
use delta_kernel::arrow::compute::cast;
use delta_kernel::arrow::compute::kernels::{boolean, cmp, numeric};
use delta_kernel::engine_data::EngineData;
use delta_kernel::expressions::{
    ArrayData, BinaryExpressionOp, BinaryPredicateOp, ColumnName, Expression, ExpressionRef,
    JunctionPredicateOp, Predicate, PredicateRef, Scalar, UnaryExpressionOp, UnaryPredicateOp,
    VariadicExpressionOp,
};
use delta_kernel::schema::{
    DataType as KernelDataType, PrimitiveType, SchemaRef as KernelSchemaRef, StructType,
};
use delta_kernel::{
    EvaluationHandler, ExpressionEvaluator, KernelError, KernelResult, PredicateEvaluator,
};
use serde_json::Value as JsonValue;

use super::engine::ArrowBatchData;
use super::schema::{kernel_field_to_arrow, kernel_schema_to_arrow, kernel_type_to_arrow};

pub(crate) struct LakediffEvaluationHandler;

impl EvaluationHandler for LakediffEvaluationHandler {
    fn new_expression_evaluator(
        &self,
        _input_schema: KernelSchemaRef,
        expression: ExpressionRef,
        output_type: KernelDataType,
    ) -> KernelResult<Arc<dyn ExpressionEvaluator>> {
        Ok(Arc::new(LakediffExpressionEvaluator {
            expression,
            output_type,
        }))
    }

    fn new_predicate_evaluator(
        &self,
        _input_schema: KernelSchemaRef,
        predicate: PredicateRef,
    ) -> KernelResult<Arc<dyn PredicateEvaluator>> {
        Ok(Arc::new(LakediffPredicateEvaluator { predicate }))
    }

    fn create_many(
        &self,
        schema: KernelSchemaRef,
        rows: Vec<Vec<Scalar>>,
    ) -> KernelResult<Box<dyn EngineData>> {
        let arrow_schema = Arc::new(kernel_schema_to_arrow(&schema)?);
        let num_rows = rows.len();
        let mut builders: Vec<Box<dyn ArrayBuilder>> = arrow_schema
            .fields()
            .iter()
            .map(|f| make_builder(f.data_type(), num_rows))
            .collect::<KernelResult<Vec<_>>>()?;

        for row in rows {
            if row.len() != schema.num_fields() {
                return Err(KernelError::Generic(format!(
                    "create_many row len {} != schema fields {}",
                    row.len(),
                    schema.num_fields()
                )));
            }
            for (col_idx, scalar) in row.into_iter().enumerate() {
                append_scalar_to_builder(
                    builders[col_idx].as_mut(),
                    &scalar,
                    arrow_schema.field(col_idx).data_type(),
                )?;
            }
        }

        let arrays: Vec<ArrayRef> = builders.into_iter().map(|mut b| b.finish()).collect();
        let batch = RecordBatch::try_new_with_options(
            arrow_schema,
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(num_rows)),
        )
        .map_err(KernelError::generic_err)?;
        Ok(Box::new(ArrowBatchData(batch)))
    }
}

struct LakediffExpressionEvaluator {
    expression: ExpressionRef,
    output_type: KernelDataType,
}

impl ExpressionEvaluator for LakediffExpressionEvaluator {
    fn evaluate(&self, batch: &dyn EngineData) -> KernelResult<Box<dyn EngineData>> {
        let arrow_batch = batch
            .any_ref()
            .downcast_ref::<ArrowBatchData>()
            .ok_or_else(|| KernelError::Generic("expected ArrowBatchData".to_owned()))?;
        let arr = eval_expression(&arrow_batch.0, &self.expression, Some(&self.output_type))?;
        let out_batch = match &self.output_type {
            KernelDataType::Struct(st) => {
                let st_arr = arr.as_any().downcast_ref::<StructArray>().ok_or_else(|| {
                    KernelError::UnexpectedColumnType(format!(
                        "expected StructArray for struct output, got {:?}",
                        arr.data_type()
                    ))
                })?;
                let out_schema = Arc::new(kernel_schema_to_arrow(st)?);
                let cols: Vec<ArrayRef> = (0..out_schema.fields().len())
                    .map(|i| Arc::clone(st_arr.column(i)))
                    .collect();
                RecordBatch::try_new_with_options(
                    out_schema,
                    cols,
                    &RecordBatchOptions::new().with_row_count(Some(arrow_batch.0.num_rows())),
                )
                .map_err(KernelError::generic_err)?
            }
            other => {
                let dt = kernel_type_to_arrow(other)?;
                let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new("output", dt, true)]));
                RecordBatch::try_new_with_options(
                    schema,
                    vec![arr],
                    &RecordBatchOptions::new().with_row_count(Some(arrow_batch.0.num_rows())),
                )
                .map_err(KernelError::generic_err)?
            }
        };
        Ok(Box::new(ArrowBatchData(out_batch)))
    }
}

struct LakediffPredicateEvaluator {
    predicate: PredicateRef,
}

impl PredicateEvaluator for LakediffPredicateEvaluator {
    fn evaluate(&self, batch: &dyn EngineData) -> KernelResult<Box<dyn EngineData>> {
        let arrow_batch = batch
            .any_ref()
            .downcast_ref::<ArrowBatchData>()
            .ok_or_else(|| KernelError::Generic("expected ArrowBatchData".to_owned()))?;
        let bool_arr = eval_predicate(&arrow_batch.0, &self.predicate)?;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "output",
            ArrowDataType::Boolean,
            true,
        )]));
        let out_batch = RecordBatch::try_new_with_options(
            schema,
            vec![Arc::new(bool_arr) as ArrayRef],
            &RecordBatchOptions::new().with_row_count(Some(arrow_batch.0.num_rows())),
        )
        .map_err(KernelError::generic_err)?;
        Ok(Box::new(ArrowBatchData(out_batch)))
    }
}

fn resolve_arrow_col(batch: &RecordBatch, name: &ColumnName) -> KernelResult<ArrayRef> {
    let mut segs = name.path().iter();
    let first = segs
        .next()
        .ok_or_else(|| KernelError::MissingColumn("empty column path".to_owned()))?;
    let mut current = Arc::clone(
        batch
            .column_by_name(first)
            .ok_or_else(|| KernelError::MissingColumn(name.to_string()))?,
    );
    let mut parent_nulls: Vec<NullBuffer> = Vec::new();
    for seg in segs {
        let st = current
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| {
                KernelError::UnexpectedColumnType(format!("expected struct for `{name}`"))
            })?;
        if let Some(nb) = st.nulls() {
            parent_nulls.push(nb.clone());
        }
        current = Arc::clone(
            st.column_by_name(seg)
                .ok_or_else(|| KernelError::MissingColumn(name.to_string()))?,
        );
    }
    if !parent_nulls.is_empty() {
        let mut combined = parent_nulls[0].clone();
        for nb in &parent_nulls[1..] {
            combined =
                NullBuffer::union(Some(&combined), Some(nb)).unwrap_or_else(|| combined.clone());
        }
        let merged = NullBuffer::union(Some(&combined), current.nulls());
        let data = current
            .into_data()
            .into_builder()
            .nulls(merged)
            .build()
            .map_err(KernelError::generic_err)?;
        current = arrow_array::make_array(data);
    }
    Ok(current)
}

fn eval_expression(
    batch: &RecordBatch,
    expr: &Expression,
    expected_type: Option<&KernelDataType>,
) -> KernelResult<ArrayRef> {
    let num_rows = batch.num_rows();
    match expr {
        Expression::Literal(scalar) => {
            let dt = match expected_type {
                Some(kt) => kernel_type_to_arrow(kt)?,
                None => kernel_type_to_arrow(&scalar.data_type())?,
            };
            let mut builder = make_builder(&dt, num_rows)?;
            for _ in 0..num_rows {
                append_scalar_to_builder(builder.as_mut(), scalar, &dt)?;
            }
            Ok(builder.finish())
        }
        Expression::Column(col_name) => {
            let arr = resolve_arrow_col(batch, col_name)?;
            if let Some(kt) = expected_type {
                let target_dt = kernel_type_to_arrow(kt)?;
                if arr.data_type() != &target_dt {
                    return cast(arr.as_ref(), &target_dt).map_err(KernelError::generic_err);
                }
            }
            Ok(arr)
        }
        Expression::Predicate(pred) => {
            let b = eval_predicate(batch, pred)?;
            Ok(Arc::new(b) as ArrayRef)
        }
        Expression::Struct(exprs, keep_pred) => {
            let Some(KernelDataType::Struct(st)) = expected_type else {
                return Err(KernelError::Generic(
                    "Expression::Struct requires Struct output type".to_owned(),
                ));
            };
            if exprs.len() != st.num_fields() {
                return Err(KernelError::Generic(format!(
                    "Struct expr count {} != output fields {}",
                    exprs.len(),
                    st.num_fields()
                )));
            }
            let mut child_fields = Vec::with_capacity(st.num_fields());
            let mut child_arrays = Vec::with_capacity(st.num_fields());
            for (child_expr, kfield) in exprs.iter().zip(st.fields()) {
                let af = kernel_field_to_arrow(kfield)?;
                let arr = eval_expression(batch, child_expr, Some(kfield.data_type()))?;
                child_fields.push(af);
                child_arrays.push(arr);
            }
            let nulls = if let Some(kp) = keep_pred {
                let k_arr = eval_expression(batch, kp, Some(&KernelDataType::BOOLEAN))?;
                let bools = k_arr.as_boolean_opt().ok_or_else(|| {
                    KernelError::UnexpectedColumnType("keep_pred must evaluate to bool".to_owned())
                })?;
                let mut valid = Vec::with_capacity(num_rows);
                for i in 0..num_rows {
                    valid.push(bools.is_valid(i) && bools.value(i));
                }
                Some(NullBuffer::from(valid))
            } else {
                None
            };
            let st_arr = StructArray::try_new(ArrowFields::from(child_fields), child_arrays, nulls)
                .map_err(KernelError::generic_err)?;
            Ok(Arc::new(st_arr) as ArrayRef)
        }
        Expression::Cast(cast_expr) => {
            let child = eval_expression(batch, &cast_expr.expr, None)?;
            let target_dt = kernel_type_to_arrow(&cast_expr.target)?;
            cast(child.as_ref(), &target_dt).map_err(KernelError::generic_err)
        }
        Expression::Variadic(v) => match v.op {
            VariadicExpressionOp::Coalesce => {
                if v.exprs.is_empty() {
                    return Err(KernelError::Generic("COALESCE requires >=1 arg".to_owned()));
                }
                let mut evaluated = Vec::with_capacity(v.exprs.len());
                for e in &v.exprs {
                    evaluated.push(eval_expression(batch, e, expected_type)?);
                }
                let target_dt = evaluated[0].data_type().clone();
                let mut builder = make_builder(&target_dt, num_rows)?;
                for row in 0..num_rows {
                    let chosen = evaluated.iter().find(|a| a.is_valid(row));
                    match chosen {
                        Some(a) => {
                            append_array_elem(builder.as_mut(), a.as_ref(), row, &target_dt)?
                        }
                        None => append_null_to_builder(builder.as_mut(), &target_dt)?,
                    }
                }
                Ok(builder.finish())
            }
            VariadicExpressionOp::Array => {
                let Some(KernelDataType::Array(arr_ty)) = expected_type else {
                    return Err(KernelError::Generic(
                        "ARRAY requires Array output type".to_owned(),
                    ));
                };
                let elem_dt = kernel_type_to_arrow(arr_ty.element_type())?;
                let mut evaluated = Vec::with_capacity(v.exprs.len());
                for e in &v.exprs {
                    evaluated.push(eval_expression(batch, e, Some(arr_ty.element_type()))?);
                }
                let mut lb = ListBuilder::new(make_builder(&elem_dt, num_rows * evaluated.len())?);
                for row in 0..num_rows {
                    for arr in &evaluated {
                        if arr.is_valid(row) {
                            append_array_elem(lb.values().as_mut(), arr.as_ref(), row, &elem_dt)?;
                        } else {
                            append_null_to_builder(lb.values().as_mut(), &elem_dt)?;
                        }
                    }
                    lb.append(true);
                }
                Ok(Arc::new(lb.finish()) as ArrayRef)
            }
        },
        Expression::CaseWhen(cw) => {
            let target_dt = match expected_type {
                Some(kt) => kernel_type_to_arrow(kt)?,
                None => {
                    if let Some(b) = cw.branches.first() {
                        eval_expression(batch, &b.1, None)?.data_type().clone()
                    } else {
                        eval_expression(batch, &cw.else_expr, None)?
                            .data_type()
                            .clone()
                    }
                }
            };
            let mut conds = Vec::with_capacity(cw.branches.len());
            let mut thens = Vec::with_capacity(cw.branches.len());
            for br in &cw.branches {
                conds.push(eval_predicate(batch, &br.0)?);
                thens.push(eval_expression(batch, &br.1, expected_type)?);
            }
            let else_arr = eval_expression(batch, &cw.else_expr, expected_type)?;
            let mut builder = make_builder(&target_dt, num_rows)?;
            for row in 0..num_rows {
                let mut matched = false;
                for (c, t) in conds.iter().zip(thens.iter()) {
                    if c.is_valid(row) && c.value(row) {
                        append_array_elem(builder.as_mut(), t.as_ref(), row, &target_dt)?;
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    append_array_elem(builder.as_mut(), else_arr.as_ref(), row, &target_dt)?;
                }
            }
            Ok(builder.finish())
        }
        Expression::ParseJson(pj) => {
            let json_arr = eval_expression(batch, &pj.json_expr, Some(&KernelDataType::STRING))?;
            let mut parsed = Vec::with_capacity(num_rows);
            for i in 0..num_rows {
                if json_arr.is_null(i) {
                    parsed.push(None);
                } else {
                    let s = extract_str(json_arr.as_ref(), i)?;
                    if s.trim().is_empty() {
                        parsed.push(None);
                    } else {
                        parsed.push(serde_json::from_str::<JsonValue>(s).ok());
                    }
                }
            }
            let rb = json_values_to_record_batch(&parsed, &pj.output_schema)?;
            let fields: Vec<ArrowField> = rb
                .schema()
                .fields()
                .iter()
                .map(|f| f.as_ref().clone())
                .collect();
            let cols: Vec<ArrayRef> = rb.columns().to_vec();
            let st_arr = StructArray::try_new(ArrowFields::from(fields), cols, None)
                .map_err(KernelError::generic_err)?;
            Ok(Arc::new(st_arr) as ArrayRef)
        }
        Expression::MapToStruct(ms) => {
            let Some(KernelDataType::Struct(out_struct_schema)) = expected_type else {
                return Err(KernelError::Generic(
                    "MapToStruct requires Struct expected_type".to_owned(),
                ));
            };
            let map_arr_ref = eval_expression(batch, &ms.map_expr, None)?;
            let map_arr = map_arr_ref
                .as_any()
                .downcast_ref::<MapArray>()
                .ok_or_else(|| KernelError::UnexpectedColumnType("expected MapArray".to_owned()))?;
            let out_arrow_fields: Vec<ArrowField> = out_struct_schema
                .fields()
                .map(kernel_field_to_arrow)
                .collect::<KernelResult<Vec<_>>>()?;
            let mut field_builders: Vec<Box<dyn ArrayBuilder>> = out_arrow_fields
                .iter()
                .map(|f| make_builder(f.data_type(), num_rows))
                .collect::<KernelResult<Vec<_>>>()?;

            let keys = map_arr.keys();
            let vals = map_arr.values();
            let offsets = map_arr.value_offsets();
            let mut struct_nulls = Vec::with_capacity(num_rows);
            for row in 0..num_rows {
                if map_arr.is_null(row) {
                    struct_nulls.push(false);
                    for (fb, af) in field_builders.iter_mut().zip(out_arrow_fields.iter()) {
                        append_null_to_builder(fb.as_mut(), af.data_type())?;
                    }
                    continue;
                }
                struct_nulls.push(true);
                let start = usize::try_from(offsets[row]).unwrap_or(0);
                let end = usize::try_from(offsets[row + 1]).unwrap_or(start);
                let mut kv: HashMap<&str, Option<&str>> = HashMap::with_capacity(end - start);
                for idx in start..end {
                    let k = extract_str(keys.as_ref(), idx)?;
                    let v = if vals.is_null(idx) {
                        None
                    } else {
                        Some(extract_str(vals.as_ref(), idx)?)
                    };
                    kv.insert(k, v);
                }
                for ((fb, kfield), af) in field_builders
                    .iter_mut()
                    .zip(out_struct_schema.fields())
                    .zip(out_arrow_fields.iter())
                {
                    match kv.get(kfield.name().as_str()).copied().flatten() {
                        Some(raw_val) => {
                            let jv = partition_str_to_json(raw_val, kfield.data_type())?;
                            append_json_to_builder(fb.as_mut(), &jv, af.data_type())?;
                        }
                        None => append_null_to_builder(fb.as_mut(), af.data_type())?,
                    }
                }
            }
            let arrays: Vec<ArrayRef> =
                field_builders.into_iter().map(|mut b| b.finish()).collect();
            let st_arr = StructArray::try_new(
                ArrowFields::from(out_arrow_fields),
                arrays,
                Some(NullBuffer::from(struct_nulls)),
            )
            .map_err(KernelError::generic_err)?;
            Ok(Arc::new(st_arr) as ArrayRef)
        }
        Expression::Unary(u) => {
            let child = eval_expression(batch, &u.expr, None)?;
            match u.op {
                UnaryExpressionOp::MapLen => {
                    let map_arr = child.as_any().downcast_ref::<MapArray>().ok_or_else(|| {
                        KernelError::UnexpectedColumnType("expected MapArray".to_owned())
                    })?;
                    let mut b = Int32Builder::with_capacity(num_rows);
                    let offsets = map_arr.value_offsets();
                    for i in 0..num_rows {
                        if map_arr.is_null(i) {
                            b.append_null();
                        } else {
                            let len = offsets[i + 1] - offsets[i];
                            b.append_value(len);
                        }
                    }
                    Ok(Arc::new(b.finish()) as ArrayRef)
                }
                UnaryExpressionOp::UriEncodeFileLocation => {
                    let mut b = StringBuilder::with_capacity(num_rows, num_rows * 16);
                    for i in 0..num_rows {
                        if child.is_null(i) {
                            b.append_null();
                        } else {
                            let s = extract_str(child.as_ref(), i)?;
                            b.append_value(s);
                        }
                    }
                    Ok(Arc::new(b.finish()) as ArrayRef)
                }
                UnaryExpressionOp::ToJson { .. } => Err(KernelError::unsupported(
                    "ToJson expression not supported in read-only engine",
                )),
            }
        }
        Expression::Binary(b) => {
            let l = eval_expression(batch, &b.left, expected_type)?;
            let r = eval_expression(batch, &b.right, expected_type)?;
            match b.op {
                BinaryExpressionOp::Plus => numeric::add(&l, &r),
                BinaryExpressionOp::Minus => numeric::sub(&l, &r),
                BinaryExpressionOp::Multiply => numeric::mul(&l, &r),
                BinaryExpressionOp::Divide => numeric::div(&l, &r),
            }
            .map_err(KernelError::generic_err)
        }
        other => Err(KernelError::unsupported(format!(
            "unsupported expression in LakediffDeltaEngine: {other:?}"
        ))),
    }
}

fn eval_predicate(batch: &RecordBatch, pred: &Predicate) -> KernelResult<BooleanArray> {
    let num_rows = batch.num_rows();
    match pred {
        Predicate::BooleanExpression(expr) => {
            let arr = eval_expression(batch, expr, Some(&KernelDataType::BOOLEAN))?;
            arr.as_boolean_opt().cloned().ok_or_else(|| {
                KernelError::UnexpectedColumnType("expected BooleanArray".to_owned())
            })
        }
        Predicate::Not(inner) => {
            let b = eval_predicate(batch, inner)?;
            boolean::not(&b).map_err(KernelError::generic_err)
        }
        Predicate::Unary(u) => {
            let child = eval_expression(batch, &u.expr, None)?;
            match u.op {
                UnaryPredicateOp::IsNull => {
                    let mut out = BooleanBuilder::with_capacity(num_rows);
                    for i in 0..num_rows {
                        out.append_value(child.is_null(i));
                    }
                    Ok(out.finish())
                }
                UnaryPredicateOp::HasUriScheme => {
                    let mut out = BooleanBuilder::with_capacity(num_rows);
                    for i in 0..num_rows {
                        if child.is_null(i) {
                            out.append_null();
                        } else {
                            let s = extract_str(child.as_ref(), i)?;
                            let has_scheme = s.split_once(':').is_some_and(|(scheme, _)| {
                                let mut chars = scheme.chars();
                                chars.next().is_some_and(|c| c.is_ascii_alphabetic())
                                    && chars.all(|c| {
                                        c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')
                                    })
                            });
                            out.append_value(has_scheme);
                        }
                    }
                    Ok(out.finish())
                }
            }
        }
        Predicate::Binary(b) => {
            let l = eval_expression(batch, &b.left, None)?;
            let r = eval_expression(batch, &b.right, None)?;
            match b.op {
                BinaryPredicateOp::Equal => cmp::eq(&l, &r).map_err(KernelError::generic_err),
                BinaryPredicateOp::Distinct => {
                    cmp::distinct(&l, &r).map_err(KernelError::generic_err)
                }
                BinaryPredicateOp::LessThan => cmp::lt(&l, &r).map_err(KernelError::generic_err),
                BinaryPredicateOp::GreaterThan => cmp::gt(&l, &r).map_err(KernelError::generic_err),
                BinaryPredicateOp::In | BinaryPredicateOp::MapHasKey => {
                    // Conservative: return all-null (unknown) or false? For data skipping predicates,
                    // returning all-null lets kernel keep files conservatively without false pruning.
                    Ok(BooleanArray::new_null(num_rows))
                }
            }
        }
        Predicate::Junction(j) => {
            if j.preds.is_empty() {
                return Ok(BooleanArray::from(vec![
                    matches!(
                        j.op,
                        JunctionPredicateOp::And
                    );
                    num_rows
                ]));
            }
            let mut acc = eval_predicate(batch, &j.preds[0])?;
            for p in &j.preds[1..] {
                let next = eval_predicate(batch, p)?;
                acc = match j.op {
                    JunctionPredicateOp::And => boolean::and_kleene(&acc, &next),
                    JunctionPredicateOp::Or => boolean::or_kleene(&acc, &next),
                }
                .map_err(KernelError::generic_err)?;
            }
            Ok(acc)
        }
        Predicate::Unknown(_) => Ok(BooleanArray::new_null(num_rows)),
        other => Err(KernelError::unsupported(format!(
            "unsupported predicate in LakediffDeltaEngine: {other:?}"
        ))),
    }
}

fn partition_str_to_json(raw: &str, dt: &KernelDataType) -> KernelResult<JsonValue> {
    match dt {
        KernelDataType::Primitive(
            PrimitiveType::String
            | PrimitiveType::Date
            | PrimitiveType::Timestamp
            | PrimitiveType::TimestampNtz,
        ) => Ok(JsonValue::String(raw.to_owned())),
        KernelDataType::Primitive(PrimitiveType::Boolean) => raw
            .parse::<bool>()
            .map(JsonValue::Bool)
            .map_err(|e| KernelError::Generic(format!("invalid bool partition `{raw}`: {e}"))),
        KernelDataType::Primitive(
            PrimitiveType::Byte
            | PrimitiveType::Short
            | PrimitiveType::Integer
            | PrimitiveType::Long,
        ) => raw
            .parse::<i64>()
            .map(|n| JsonValue::Number(n.into()))
            .map_err(|e| KernelError::Generic(format!("invalid int partition `{raw}`: {e}"))),
        KernelDataType::Primitive(PrimitiveType::Float | PrimitiveType::Double) => raw
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(JsonValue::Number)
            .ok_or_else(|| KernelError::Generic(format!("invalid float partition `{raw}`"))),
        _ => Ok(JsonValue::String(raw.to_owned())),
    }
}

fn extract_str(arr: &dyn Array, idx: usize) -> KernelResult<&str> {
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
// JSON -> RecordBatch & Scalar/ArrayData -> Arrow builders
// ============================================================================

pub(crate) fn json_values_to_record_batch(
    rows: &[Option<JsonValue>],
    schema: &StructType,
) -> KernelResult<RecordBatch> {
    let exact_arrow_schema = Arc::new(kernel_schema_to_arrow(schema)?);
    // Use nullable fields during JSON parsing so virtual columns like `_file` (filled after
    // `parse_json` by `read_json_files`) don't fail `RecordBatch::try_new` on null placeholders.
    let nullable_fields: Vec<ArrowField> = exact_arrow_schema
        .fields()
        .iter()
        .map(|f| f.as_ref().clone().with_nullable(true))
        .collect();
    let parse_schema = Arc::new(ArrowSchema::new(nullable_fields));
    let mut builders: Vec<Box<dyn ArrayBuilder>> = parse_schema
        .fields()
        .iter()
        .map(|f| make_builder(f.data_type(), rows.len()))
        .collect::<KernelResult<Vec<_>>>()?;

    for row_opt in rows {
        match row_opt {
            Some(JsonValue::Object(obj)) => {
                for (col_idx, field) in parse_schema.fields().iter().enumerate() {
                    match obj.get(field.name()) {
                        Some(val) => append_json_to_builder(
                            builders[col_idx].as_mut(),
                            val,
                            field.data_type(),
                        )?,
                        None => {
                            append_null_to_builder(builders[col_idx].as_mut(), field.data_type())?
                        }
                    }
                }
            }
            _ => {
                for (col_idx, field) in parse_schema.fields().iter().enumerate() {
                    append_null_to_builder(builders[col_idx].as_mut(), field.data_type())?;
                }
            }
        }
    }

    let arrays: Vec<ArrayRef> = builders.into_iter().map(|mut b| b.finish()).collect();
    RecordBatch::try_new_with_options(
        parse_schema,
        arrays,
        &RecordBatchOptions::new().with_row_count(Some(rows.len())),
    )
    .map_err(KernelError::generic_err)
}

pub(crate) fn array_data_to_arrow(
    arr_data: &ArrayData,
    target_dt: &ArrowDataType,
) -> KernelResult<ArrayRef> {
    let elements = arr_data.array_elements();
    let mut builder = make_builder(target_dt, elements.len())?;
    for elem in elements {
        append_scalar_to_builder(builder.as_mut(), elem, target_dt)?;
    }
    Ok(builder.finish())
}

fn make_builder(dt: &ArrowDataType, capacity: usize) -> KernelResult<Box<dyn ArrayBuilder>> {
    Ok(match dt {
        ArrowDataType::Null => Box::new(NullBuilder::new()),
        ArrowDataType::Boolean => Box::new(BooleanBuilder::with_capacity(capacity)),
        ArrowDataType::Int8 => Box::new(Int8Builder::with_capacity(capacity)),
        ArrowDataType::Int16 => Box::new(Int16Builder::with_capacity(capacity)),
        ArrowDataType::Int32 => Box::new(Int32Builder::with_capacity(capacity)),
        ArrowDataType::Int64 => Box::new(Int64Builder::with_capacity(capacity)),
        ArrowDataType::Float32 => Box::new(Float32Builder::with_capacity(capacity)),
        ArrowDataType::Float64 => Box::new(Float64Builder::with_capacity(capacity)),
        ArrowDataType::Utf8 => Box::new(StringBuilder::with_capacity(capacity, capacity * 16)),
        ArrowDataType::Binary => Box::new(BinaryBuilder::with_capacity(capacity, capacity * 16)),
        ArrowDataType::Date32 => Box::new(Date32Builder::with_capacity(capacity)),
        ArrowDataType::Timestamp(_, Some(tz)) => Box::new(
            TimestampMicrosecondBuilder::with_capacity(capacity).with_timezone(Arc::clone(tz)),
        ),
        ArrowDataType::Timestamp(_, None) => {
            Box::new(TimestampMicrosecondBuilder::with_capacity(capacity))
        }
        ArrowDataType::Decimal128(p, s) => Box::new(
            Decimal128Builder::with_capacity(capacity)
                .with_precision_and_scale(*p, *s)
                .map_err(KernelError::generic_err)?,
        ),
        ArrowDataType::List(elem_field) => {
            let elem_builder = make_builder(elem_field.data_type(), capacity)?;
            Box::new(ListBuilder::new(elem_builder).with_field(Arc::clone(elem_field)))
        }
        ArrowDataType::Struct(fields) => {
            let child_builders = fields
                .iter()
                .map(|f| make_builder(f.data_type(), capacity))
                .collect::<KernelResult<Vec<_>>>()?;
            Box::new(StructBuilder::new(fields.clone(), child_builders))
        }
        ArrowDataType::Map(entry_field, _) => {
            let ArrowDataType::Struct(kv) = entry_field.data_type() else {
                return Err(KernelError::Generic("Map entry must be Struct".to_owned()));
            };
            let key_b = make_builder(kv[0].data_type(), capacity)?;
            let val_b = make_builder(kv[1].data_type(), capacity)?;
            Box::new(
                MapBuilder::new(None, key_b, val_b)
                    .with_keys_field(Arc::clone(&kv[0]))
                    .with_values_field(Arc::clone(&kv[1])),
            )
        }
        other => {
            return Err(KernelError::unsupported(format!(
                "unsupported Arrow builder type: {other:?}"
            )));
        }
    })
}

fn append_null_to_builder(builder: &mut dyn ArrayBuilder, dt: &ArrowDataType) -> KernelResult<()> {
    let any = builder.as_any_mut();
    match dt {
        ArrowDataType::Null => any
            .downcast_mut::<NullBuilder>()
            .ok_or_else(|| KernelError::Generic("NullBuilder".to_owned()))?
            .append_null(),
        ArrowDataType::Boolean => any
            .downcast_mut::<BooleanBuilder>()
            .ok_or_else(|| KernelError::Generic("BooleanBuilder".to_owned()))?
            .append_null(),
        ArrowDataType::Int8 => any
            .downcast_mut::<Int8Builder>()
            .ok_or_else(|| KernelError::Generic("Int8Builder".to_owned()))?
            .append_null(),
        ArrowDataType::Int16 => any
            .downcast_mut::<Int16Builder>()
            .ok_or_else(|| KernelError::Generic("Int16Builder".to_owned()))?
            .append_null(),
        ArrowDataType::Int32 => any
            .downcast_mut::<Int32Builder>()
            .ok_or_else(|| KernelError::Generic("Int32Builder".to_owned()))?
            .append_null(),
        ArrowDataType::Int64 => any
            .downcast_mut::<Int64Builder>()
            .ok_or_else(|| KernelError::Generic("Int64Builder".to_owned()))?
            .append_null(),
        ArrowDataType::Float32 => any
            .downcast_mut::<Float32Builder>()
            .ok_or_else(|| KernelError::Generic("Float32Builder".to_owned()))?
            .append_null(),
        ArrowDataType::Float64 => any
            .downcast_mut::<Float64Builder>()
            .ok_or_else(|| KernelError::Generic("Float64Builder".to_owned()))?
            .append_null(),
        ArrowDataType::Utf8 => any
            .downcast_mut::<StringBuilder>()
            .ok_or_else(|| KernelError::Generic("StringBuilder".to_owned()))?
            .append_null(),
        ArrowDataType::Binary => any
            .downcast_mut::<BinaryBuilder>()
            .ok_or_else(|| KernelError::Generic("BinaryBuilder".to_owned()))?
            .append_null(),
        ArrowDataType::Date32 => any
            .downcast_mut::<Date32Builder>()
            .ok_or_else(|| KernelError::Generic("Date32Builder".to_owned()))?
            .append_null(),
        ArrowDataType::Timestamp(_, _) => any
            .downcast_mut::<TimestampMicrosecondBuilder>()
            .ok_or_else(|| KernelError::Generic("TimestampBuilder".to_owned()))?
            .append_null(),
        ArrowDataType::Decimal128(_, _) => any
            .downcast_mut::<Decimal128Builder>()
            .ok_or_else(|| KernelError::Generic("Decimal128Builder".to_owned()))?
            .append_null(),
        ArrowDataType::List(_) => any
            .downcast_mut::<ListBuilder<Box<dyn ArrayBuilder>>>()
            .ok_or_else(|| KernelError::Generic("ListBuilder".to_owned()))?
            .append(false),
        ArrowDataType::Struct(fields) => {
            let sb = any
                .downcast_mut::<StructBuilder>()
                .ok_or_else(|| KernelError::Generic("StructBuilder".to_owned()))?;
            for (i, f) in fields.iter().enumerate() {
                append_null_to_builder(sb.field_builders_mut()[i].as_mut(), f.data_type())?;
            }
            sb.append(false);
        }
        ArrowDataType::Map(_, _) => {
            let mb = any
                .downcast_mut::<MapBuilder<Box<dyn ArrayBuilder>, Box<dyn ArrayBuilder>>>()
                .ok_or_else(|| KernelError::Generic("MapBuilder".to_owned()))?;
            mb.append(false).map_err(KernelError::generic_err)?;
        }
        other => {
            return Err(KernelError::unsupported(format!(
                "null builder for {other:?}"
            )));
        }
    }
    Ok(())
}

fn append_scalar_to_builder(
    builder: &mut dyn ArrayBuilder,
    scalar: &Scalar,
    dt: &ArrowDataType,
) -> KernelResult<()> {
    if matches!(scalar, Scalar::Null(_)) {
        return append_null_to_builder(builder, dt);
    }
    let any = builder.as_any_mut();
    match (scalar, dt) {
        (Scalar::Boolean(v), ArrowDataType::Boolean) => any
            .downcast_mut::<BooleanBuilder>()
            .ok_or_else(|| KernelError::Generic("BooleanBuilder".to_owned()))?
            .append_value(*v),
        (Scalar::Byte(v), ArrowDataType::Int8) => any
            .downcast_mut::<Int8Builder>()
            .ok_or_else(|| KernelError::Generic("Int8Builder".to_owned()))?
            .append_value(*v),
        (Scalar::Short(v), ArrowDataType::Int16) => any
            .downcast_mut::<Int16Builder>()
            .ok_or_else(|| KernelError::Generic("Int16Builder".to_owned()))?
            .append_value(*v),
        (Scalar::Integer(v), ArrowDataType::Int32) => any
            .downcast_mut::<Int32Builder>()
            .ok_or_else(|| KernelError::Generic("Int32Builder".to_owned()))?
            .append_value(*v),
        (Scalar::Long(v), ArrowDataType::Int64) => any
            .downcast_mut::<Int64Builder>()
            .ok_or_else(|| KernelError::Generic("Int64Builder".to_owned()))?
            .append_value(*v),
        (Scalar::Float(v), ArrowDataType::Float32) => any
            .downcast_mut::<Float32Builder>()
            .ok_or_else(|| KernelError::Generic("Float32Builder".to_owned()))?
            .append_value(*v),
        (Scalar::Double(v), ArrowDataType::Float64) => any
            .downcast_mut::<Float64Builder>()
            .ok_or_else(|| KernelError::Generic("Float64Builder".to_owned()))?
            .append_value(*v),
        (Scalar::String(v), ArrowDataType::Utf8) => any
            .downcast_mut::<StringBuilder>()
            .ok_or_else(|| KernelError::Generic("StringBuilder".to_owned()))?
            .append_value(v),
        (Scalar::Binary(v), ArrowDataType::Binary) => any
            .downcast_mut::<BinaryBuilder>()
            .ok_or_else(|| KernelError::Generic("BinaryBuilder".to_owned()))?
            .append_value(v),
        (Scalar::Date(v), ArrowDataType::Date32) => any
            .downcast_mut::<Date32Builder>()
            .ok_or_else(|| KernelError::Generic("Date32Builder".to_owned()))?
            .append_value(*v),
        (Scalar::Timestamp(v) | Scalar::TimestampNtz(v), ArrowDataType::Timestamp(_, _)) => any
            .downcast_mut::<TimestampMicrosecondBuilder>()
            .ok_or_else(|| KernelError::Generic("TimestampBuilder".to_owned()))?
            .append_value(*v),
        (Scalar::Decimal(d), ArrowDataType::Decimal128(_, _)) => any
            .downcast_mut::<Decimal128Builder>()
            .ok_or_else(|| KernelError::Generic("Decimal128Builder".to_owned()))?
            .append_value(d.bits()),
        (Scalar::Array(arr_data), ArrowDataType::List(elem_field)) => {
            let lb = any
                .downcast_mut::<ListBuilder<Box<dyn ArrayBuilder>>>()
                .ok_or_else(|| KernelError::Generic("ListBuilder".to_owned()))?;
            for elem in arr_data.array_elements() {
                append_scalar_to_builder(lb.values().as_mut(), elem, elem_field.data_type())?;
            }
            lb.append(true);
        }
        (Scalar::Struct(st_data), ArrowDataType::Struct(fields)) => {
            let sb = any
                .downcast_mut::<StructBuilder>()
                .ok_or_else(|| KernelError::Generic("StructBuilder".to_owned()))?;
            for (i, (val, f)) in st_data.values().iter().zip(fields.iter()).enumerate() {
                let fb = sb.field_builders_mut()[i].as_mut();
                append_scalar_to_builder(fb, val, f.data_type())?;
            }
            sb.append(true);
        }
        (Scalar::Map(map_data), ArrowDataType::Map(entry_field, _)) => {
            let ArrowDataType::Struct(kv) = entry_field.data_type() else {
                return Err(KernelError::Generic("Map entry must be Struct".to_owned()));
            };
            let mb = any
                .downcast_mut::<MapBuilder<Box<dyn ArrayBuilder>, Box<dyn ArrayBuilder>>>()
                .ok_or_else(|| KernelError::Generic("MapBuilder".to_owned()))?;
            for (k, v) in map_data.pairs() {
                append_scalar_to_builder(mb.keys().as_mut(), k, kv[0].data_type())?;
                append_scalar_to_builder(mb.values().as_mut(), v, kv[1].data_type())?;
            }
            mb.append(true).map_err(KernelError::generic_err)?;
        }
        _ => {
            return Err(KernelError::UnexpectedColumnType(format!(
                "scalar {scalar:?} does not match Arrow type {dt:?}"
            )));
        }
    }
    Ok(())
}

fn append_json_to_builder(
    builder: &mut dyn ArrayBuilder,
    val: &JsonValue,
    dt: &ArrowDataType,
) -> KernelResult<()> {
    if val.is_null() {
        return append_null_to_builder(builder, dt);
    }
    let any = builder.as_any_mut();
    match dt {
        ArrowDataType::Boolean => {
            let v = val
                .as_bool()
                .ok_or_else(|| KernelError::Generic(format!("expected bool, got {val}")))?;
            any.downcast_mut::<BooleanBuilder>()
                .ok_or_else(|| KernelError::Generic("BooleanBuilder".to_owned()))?
                .append_value(v);
        }
        ArrowDataType::Int8 => {
            let v = val
                .as_i64()
                .and_then(|n| i8::try_from(n).ok())
                .ok_or_else(|| KernelError::Generic(format!("expected i8, got {val}")))?;
            any.downcast_mut::<Int8Builder>()
                .ok_or_else(|| KernelError::Generic("Int8Builder".to_owned()))?
                .append_value(v);
        }
        ArrowDataType::Int16 => {
            let v = val
                .as_i64()
                .and_then(|n| i16::try_from(n).ok())
                .ok_or_else(|| KernelError::Generic(format!("expected i16, got {val}")))?;
            any.downcast_mut::<Int16Builder>()
                .ok_or_else(|| KernelError::Generic("Int16Builder".to_owned()))?
                .append_value(v);
        }
        ArrowDataType::Int32 => {
            let v = val
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| KernelError::Generic(format!("expected i32, got {val}")))?;
            any.downcast_mut::<Int32Builder>()
                .ok_or_else(|| KernelError::Generic("Int32Builder".to_owned()))?
                .append_value(v);
        }
        ArrowDataType::Int64 => {
            let v = val
                .as_i64()
                .ok_or_else(|| KernelError::Generic(format!("expected i64, got {val}")))?;
            any.downcast_mut::<Int64Builder>()
                .ok_or_else(|| KernelError::Generic("Int64Builder".to_owned()))?
                .append_value(v);
        }
        ArrowDataType::Float32 => {
            let v = val
                .as_f64()
                .ok_or_else(|| KernelError::Generic(format!("expected f32, got {val}")))?;
            any.downcast_mut::<Float32Builder>()
                .ok_or_else(|| KernelError::Generic("Float32Builder".to_owned()))?
                .append_value(v as f32);
        }
        ArrowDataType::Float64 => {
            let v = val
                .as_f64()
                .ok_or_else(|| KernelError::Generic(format!("expected f64, got {val}")))?;
            any.downcast_mut::<Float64Builder>()
                .ok_or_else(|| KernelError::Generic("Float64Builder".to_owned()))?
                .append_value(v);
        }
        ArrowDataType::Utf8 => {
            let s = match val {
                JsonValue::String(s) => s.clone(),
                other => other.to_string(),
            };
            any.downcast_mut::<StringBuilder>()
                .ok_or_else(|| KernelError::Generic("StringBuilder".to_owned()))?
                .append_value(s);
        }
        ArrowDataType::List(elem_field) => {
            let arr = val
                .as_array()
                .ok_or_else(|| KernelError::Generic(format!("expected array, got {val}")))?;
            let lb = any
                .downcast_mut::<ListBuilder<Box<dyn ArrayBuilder>>>()
                .ok_or_else(|| KernelError::Generic("ListBuilder".to_owned()))?;
            for item in arr {
                append_json_to_builder(lb.values().as_mut(), item, elem_field.data_type())?;
            }
            lb.append(true);
        }
        ArrowDataType::Struct(fields) => {
            let obj = val
                .as_object()
                .ok_or_else(|| KernelError::Generic(format!("expected object, got {val}")))?;
            let sb = any
                .downcast_mut::<StructBuilder>()
                .ok_or_else(|| KernelError::Generic("StructBuilder".to_owned()))?;
            for (i, f) in fields.iter().enumerate() {
                let fb = sb.field_builders_mut()[i].as_mut();
                match obj.get(f.name()) {
                    Some(child) => append_json_to_builder(fb, child, f.data_type())?,
                    None => append_null_to_builder(fb, f.data_type())?,
                }
            }
            sb.append(true);
        }
        ArrowDataType::Map(entry_field, _) => {
            let obj = val
                .as_object()
                .ok_or_else(|| KernelError::Generic(format!("expected map object, got {val}")))?;
            let ArrowDataType::Struct(kv) = entry_field.data_type() else {
                return Err(KernelError::Generic("Map entry must be Struct".to_owned()));
            };
            let mb = any
                .downcast_mut::<MapBuilder<Box<dyn ArrayBuilder>, Box<dyn ArrayBuilder>>>()
                .ok_or_else(|| KernelError::Generic("MapBuilder".to_owned()))?;
            for (k, v) in obj {
                append_json_to_builder(
                    mb.keys().as_mut(),
                    &JsonValue::String(k.clone()),
                    kv[0].data_type(),
                )?;
                append_json_to_builder(mb.values().as_mut(), v, kv[1].data_type())?;
            }
            mb.append(true).map_err(KernelError::generic_err)?;
        }
        other => {
            return Err(KernelError::unsupported(format!(
                "JSON append for {other:?}"
            )));
        }
    }
    Ok(())
}

fn append_array_elem(
    builder: &mut dyn ArrayBuilder,
    arr: &dyn Array,
    row: usize,
    dt: &ArrowDataType,
) -> KernelResult<()> {
    if arr.is_null(row) {
        return append_null_to_builder(builder, dt);
    }
    let any = builder.as_any_mut();
    match dt {
        ArrowDataType::Boolean => any
            .downcast_mut::<BooleanBuilder>()
            .ok_or_else(|| KernelError::Generic("BooleanBuilder".to_owned()))?
            .append_value(arr.as_boolean().value(row)),
        ArrowDataType::Int8 => any
            .downcast_mut::<Int8Builder>()
            .ok_or_else(|| KernelError::Generic("Int8Builder".to_owned()))?
            .append_value(arr.as_primitive::<Int8Type>().value(row)),
        ArrowDataType::Int16 => any
            .downcast_mut::<Int16Builder>()
            .ok_or_else(|| KernelError::Generic("Int16Builder".to_owned()))?
            .append_value(arr.as_primitive::<Int16Type>().value(row)),
        ArrowDataType::Int32 => any
            .downcast_mut::<Int32Builder>()
            .ok_or_else(|| KernelError::Generic("Int32Builder".to_owned()))?
            .append_value(arr.as_primitive::<Int32Type>().value(row)),
        ArrowDataType::Int64 => any
            .downcast_mut::<Int64Builder>()
            .ok_or_else(|| KernelError::Generic("Int64Builder".to_owned()))?
            .append_value(arr.as_primitive::<Int64Type>().value(row)),
        ArrowDataType::Float32 => any
            .downcast_mut::<Float32Builder>()
            .ok_or_else(|| KernelError::Generic("Float32Builder".to_owned()))?
            .append_value(arr.as_primitive::<Float32Type>().value(row)),
        ArrowDataType::Float64 => any
            .downcast_mut::<Float64Builder>()
            .ok_or_else(|| KernelError::Generic("Float64Builder".to_owned()))?
            .append_value(arr.as_primitive::<Float64Type>().value(row)),
        ArrowDataType::Utf8 => any
            .downcast_mut::<StringBuilder>()
            .ok_or_else(|| KernelError::Generic("StringBuilder".to_owned()))?
            .append_value(extract_str(arr, row)?),
        other => {
            return Err(KernelError::unsupported(format!(
                "append_array_elem for {other:?}"
            )));
        }
    }
    Ok(())
}
