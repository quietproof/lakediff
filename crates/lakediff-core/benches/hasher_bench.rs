use std::sync::Arc;

use arrow_array::{
    ArrayRef, DictionaryArray, Int32Array, Int64Array, RecordBatch, StringArray, StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use divan::Bencher;
use lakediff_core::hasher::ColumnarHasher;

const BATCH_LEN: usize = 8192;

fn main() {
    divan::main();
}

#[divan::bench]
fn hash_int64(bencher: Bencher) {
    let values: Vec<i64> = (0..BATCH_LEN as i64).collect();
    let arr = Arc::new(Int64Array::from(values)) as ArrayRef;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let Ok(batch) = RecordBatch::try_new(schema, vec![arr]) else {
        return;
    };

    let mut hasher = ColumnarHasher::new();
    bencher.bench_local(|| {
        let _ = hasher.hash_columns(&batch, &[0], &["id"]);
    });
}

#[divan::bench]
fn hash_utf8_view(bencher: Bencher) {
    let strings: Vec<String> = (0..BATCH_LEN).map(|i| format!("row_key_{i:08}")).collect();
    let refs: Vec<&str> = strings.iter().map(String::as_str).collect();
    let arr = Arc::new(StringViewArray::from(refs)) as ArrayRef;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "label",
        DataType::Utf8View,
        false,
    )]));
    let Ok(batch) = RecordBatch::try_new(schema, vec![arr]) else {
        return;
    };

    let mut hasher = ColumnarHasher::new();
    bencher.bench_local(|| {
        let _ = hasher.hash_columns(&batch, &[0], &["label"]);
    });
}

#[divan::bench]
fn hash_dictionary_utf8(bencher: Bencher) {
    let keys = Int32Array::from_iter_values((0..BATCH_LEN).map(|i| (i % 64) as i32));
    let dict_vals: Vec<String> = (0..64).map(|i| format!("category_{i:03}")).collect();
    let dict_arr = Arc::new(StringArray::from(dict_vals)) as ArrayRef;
    let Ok(dict) = DictionaryArray::try_new(keys, dict_arr) else {
        return;
    };
    let arr = Arc::new(dict) as ArrayRef;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "cat",
        arr.data_type().clone(),
        false,
    )]));
    let Ok(batch) = RecordBatch::try_new(schema, vec![arr]) else {
        return;
    };

    let mut hasher = ColumnarHasher::new();
    bencher.bench_local(|| {
        let _ = hasher.hash_columns(&batch, &[0], &["cat"]);
    });
}
