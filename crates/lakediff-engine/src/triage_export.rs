use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use lakediff_core::output::StagedFile;
use lakediff_core::{LakeDiffError, Result};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use serde::{Deserialize, Serialize};

/// Default maximum number of triage records retained per reason category.
pub const DEFAULT_TRIAGE_LIMIT: usize = 200;

/// Category of row-level anomaly or change captured in a triage pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) enum TriageReason {
    MaxCosineDistance,
    MaxNumericDelta,
    ValToNull,
    Removed,
    Added,
}

const NUM_REASONS: usize = 5;

impl TriageReason {
    /// Return the stable snake-case identifier for this triage reason.
    #[must_use]
    pub(crate) const fn as_str(&self) -> &'static str {
        match self {
            Self::MaxCosineDistance => "max_cosine_distance",
            Self::MaxNumericDelta => "max_numeric_delta",
            Self::ValToNull => "val_to_null",
            Self::Removed => "removed",
            Self::Added => "added",
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::MaxCosineDistance => 0,
            Self::MaxNumericDelta => 1,
            Self::ValToNull => 2,
            Self::Removed => 3,
            Self::Added => 4,
        }
    }
}

/// Single row-level triage item emitted for human or downstream inspection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct TriageRecord {
    pub reason: TriageReason,
    pub score: f64,
    pub column: Option<String>,
    pub key_json: String,
    pub pk_hash: String,
    pub before: Option<String>,
    pub after: Option<String>,
}

#[derive(Debug, Clone)]
struct HeapEntry(TriageRecord);

impl HeapEntry {
    fn new(mut record: TriageRecord) -> Option<Self> {
        if !record.score.is_finite() {
            return None;
        }
        if record.score == 0.0 {
            record.score = 0.0;
        }
        Some(Self(record))
    }
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Higher score wins; ties go to the record `finish` lists first, so which records survive
        // the cap never depends on the order they were pushed in.
        let (a, b) = (&self.0, &other.0);
        a.score
            .total_cmp(&b.score)
            .then_with(|| b.pk_hash.cmp(&a.pk_hash))
            .then_with(|| b.column.cmp(&a.column))
            .then_with(|| b.key_json.cmp(&a.key_json))
            .then_with(|| b.before.cmp(&a.before))
            .then_with(|| b.after.cmp(&a.after))
    }
}

/// Bounded per-category top-K collector for [`TriageRecord`]s.
///
/// Retains at most `limit` records per [`TriageReason`] using bounded min-heaps
/// over finite scores, keeping memory usage well below 4 MiB at default limits.
#[derive(Debug)]
pub(crate) struct TriageCollector {
    limit: usize,
    heaps: [BinaryHeap<Reverse<HeapEntry>>; NUM_REASONS],
}

impl Default for TriageCollector {
    fn default() -> Self {
        Self::new(DEFAULT_TRIAGE_LIMIT)
    }
}

impl TriageCollector {
    /// Create a collector retaining up to `limit.max(1)` records per category.
    #[must_use]
    pub(crate) fn new(limit: usize) -> Self {
        let limit = limit.max(1);
        let init_cap = limit.min(1024);
        Self {
            limit,
            heaps: std::array::from_fn(|_| BinaryHeap::with_capacity(init_cap)),
        }
    }

    /// Push a record into its category's bounded min-heap.
    ///
    /// Records with non-finite (`NaN` or infinite) scores are ignored.
    pub(crate) fn push(&mut self, record: TriageRecord) {
        let Some(entry) = HeapEntry::new(record) else {
            return;
        };
        let heap = &mut self.heaps[entry.0.reason.index()];
        if heap.len() < self.limit {
            heap.push(Reverse(entry));
        } else if let Some(Reverse(worst)) = heap.peek()
            && entry > *worst
        {
            heap.pop();
            heap.push(Reverse(entry));
        }
    }

    /// Consume the collector and return retained records sorted deterministically
    /// by `(reason, desc score, pk_hash)`.
    #[must_use]
    pub(crate) fn finish(self) -> Vec<TriageRecord> {
        let total: usize = self.heaps.iter().map(BinaryHeap::len).sum();
        let mut out = Vec::with_capacity(total);
        for heap in self.heaps {
            for Reverse(entry) in heap {
                out.push(entry.0);
            }
        }
        out.sort_by(|a, b| {
            a.reason
                .cmp(&b.reason)
                .then_with(|| b.score.total_cmp(&a.score))
                .then_with(|| a.pk_hash.cmp(&b.pk_hash))
                .then_with(|| a.column.cmp(&b.column))
                .then_with(|| a.key_json.cmp(&b.key_json))
                .then_with(|| a.before.cmp(&b.before))
                .then_with(|| a.after.cmp(&b.after))
        });
        out
    }
}

/// Write `records` to `path` as either a ZSTD-compressed Parquet file (when
/// `path` ends with `.parquet`, case-insensitive) or compact newline-delimited
/// JSON otherwise. Returns the total number of rows written.
pub(crate) fn write_triage_pack(path: &Path, records: &[TriageRecord]) -> Result<u64> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let is_parquet = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("parquet"));

    if is_parquet {
        write_parquet(path, records)
    } else {
        write_jsonl(path, records)
    }
}

fn triage_parquet_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("_triage_reason", DataType::Utf8, false),
        Field::new("_triage_score", DataType::Float64, false),
        Field::new("_triage_column", DataType::Utf8, true),
        Field::new("_key_json", DataType::Utf8, false),
        Field::new("_pk_hash", DataType::Utf8, false),
        Field::new("_before", DataType::Utf8, true),
        Field::new("_after", DataType::Utf8, true),
    ]))
}

fn write_parquet(path: &Path, records: &[TriageRecord]) -> Result<u64> {
    let schema = triage_parquet_schema();

    let reasons: ArrayRef = Arc::new(StringArray::from_iter_values(
        records.iter().map(|r| r.reason.as_str()),
    ));
    let scores: ArrayRef = Arc::new(Float64Array::from_iter_values(
        records.iter().map(|r| r.score),
    ));
    let columns: ArrayRef = Arc::new(StringArray::from_iter(
        records.iter().map(|r| r.column.as_deref()),
    ));
    let key_jsons: ArrayRef = Arc::new(StringArray::from_iter_values(
        records.iter().map(|r| r.key_json.as_str()),
    ));
    let pk_hashes: ArrayRef = Arc::new(StringArray::from_iter_values(
        records.iter().map(|r| r.pk_hash.as_str()),
    ));
    let befores: ArrayRef = Arc::new(StringArray::from_iter(
        records.iter().map(|r| r.before.as_deref()),
    ));
    let afters: ArrayRef = Arc::new(StringArray::from_iter(
        records.iter().map(|r| r.after.as_deref()),
    ));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            reasons, scores, columns, key_jsons, pk_hashes, befores, afters,
        ],
    )
    .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;

    let (staged, file) = StagedFile::create(path)?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut writer = ArrowWriter::try_new(BufWriter::new(file), schema, Some(props))
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;

    writer
        .write(&batch)
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    writer
        .close()
        .map_err(|e| LakeDiffError::Parquet(e.to_string()))?;
    staged.commit()?;
    Ok(records.len() as u64)
}

fn write_jsonl(path: &Path, records: &[TriageRecord]) -> Result<u64> {
    let (staged, file) = StagedFile::create(path)?;
    let mut writer = BufWriter::new(file);
    for record in records {
        serde_json::to_writer(&mut writer, record).map_err(|e| {
            LakeDiffError::External(format!("failed to serialize triage record: {e}"))
        })?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    drop(writer);
    staged.commit()?;
    Ok(records.len() as u64)
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};

    use arrow_array::Array;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Float64Type;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::tempdir;

    use super::*;

    fn make_record(reason: TriageReason, score: f64, pk_hash: &str) -> TriageRecord {
        TriageRecord {
            reason,
            score,
            column: Some("col_a".to_owned()),
            key_json: format!(r#"{{"id":"{pk_hash}"}}"#),
            pk_hash: pk_hash.to_owned(),
            before: Some("1".to_owned()),
            after: Some("2".to_owned()),
        }
    }

    #[test]
    fn collector_keeps_the_same_tied_record_in_any_push_order() {
        // Same reason, score and key hash (two columns of one row, or two copies of a key).
        let mut b = make_record(TriageReason::ValToNull, 1.0, "pk");
        b.column = Some("col_b".to_owned());
        let a = make_record(TriageReason::ValToNull, 1.0, "pk");
        let kept = |first: &TriageRecord, second: &TriageRecord| {
            let mut collector = TriageCollector::new(1);
            collector.push(first.clone());
            collector.push(second.clone());
            collector.finish()
        };
        assert_eq!(kept(&a, &b), vec![a.clone()]);
        assert_eq!(kept(&b, &a), vec![a]);
    }

    #[test]
    fn collector_retains_bounded_top_k_per_category() {
        let mut collector = TriageCollector::new(3);
        for i in 0..10 {
            collector.push(make_record(
                TriageReason::MaxNumericDelta,
                f64::from(i),
                &format!("pk_{i:02}"),
            ));
            collector.push(make_record(
                TriageReason::Added,
                f64::from(i * 2),
                &format!("add_{i:02}"),
            ));
        }
        collector.push(make_record(TriageReason::Added, f64::NAN, "nan_pk"));
        collector.push(make_record(TriageReason::Added, f64::INFINITY, "inf_pk"));

        let out = collector.finish();
        assert_eq!(out.len(), 6);

        let num_deltas: Vec<f64> = out
            .iter()
            .filter(|r| r.reason == TriageReason::MaxNumericDelta)
            .map(|r| r.score)
            .collect();
        assert_eq!(num_deltas, vec![9.0, 8.0, 7.0]);

        let added: Vec<f64> = out
            .iter()
            .filter(|r| r.reason == TriageReason::Added)
            .map(|r| r.score)
            .collect();
        assert_eq!(added, vec![18.0, 16.0, 14.0]);
    }

    #[test]
    fn collector_clamps_zero_limit_to_one() {
        let mut collector = TriageCollector::new(0);
        collector.push(make_record(TriageReason::Removed, 1.0, "a"));
        collector.push(make_record(TriageReason::Removed, 5.0, "b"));
        collector.push(make_record(TriageReason::Removed, 3.0, "c"));

        let out = collector.finish();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].pk_hash, "b");
        assert_eq!(out[0].score, 5.0);
    }

    #[test]
    fn collector_orders_deterministically_by_reason_desc_score_and_pk_hash() {
        let mut collector = TriageCollector::new(3);
        collector.push(make_record(TriageReason::ValToNull, 10.0, "pk_d"));
        collector.push(make_record(TriageReason::ValToNull, 10.0, "pk_b"));
        collector.push(make_record(TriageReason::ValToNull, 10.0, "pk_c"));
        collector.push(make_record(TriageReason::ValToNull, 10.0, "pk_a"));
        collector.push(make_record(TriageReason::MaxCosineDistance, 0.5, "pk_z"));
        collector.push(make_record(TriageReason::MaxCosineDistance, 0.9, "pk_y"));

        let out = collector.finish();
        let summary: Vec<(TriageReason, f64, &str)> = out
            .iter()
            .map(|r| (r.reason, r.score, r.pk_hash.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                (TriageReason::MaxCosineDistance, 0.9, "pk_y"),
                (TriageReason::MaxCosineDistance, 0.5, "pk_z"),
                (TriageReason::ValToNull, 10.0, "pk_a"),
                (TriageReason::ValToNull, 10.0, "pk_b"),
                (TriageReason::ValToNull, 10.0, "pk_c"),
            ]
        );
    }

    #[test]
    fn write_triage_pack_jsonl_roundtrip() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("nested/triage.jsonl");

        let records = vec![
            make_record(TriageReason::MaxCosineDistance, 0.75, "pk_1"),
            TriageRecord {
                reason: TriageReason::Removed,
                score: 1.0,
                column: None,
                key_json: r#"{"id":2}"#.to_owned(),
                pk_hash: "pk_2".to_owned(),
                before: Some("old".to_owned()),
                after: None,
            },
        ];

        let written = write_triage_pack(&path, &records).expect("write jsonl");
        assert_eq!(written, 2);

        let file = std::fs::File::open(&path).expect("open jsonl");
        let lines: Vec<String> = BufReader::new(file)
            .lines()
            .map(|l| l.expect("line"))
            .collect();
        assert_eq!(lines.len(), 2);

        let decoded: Vec<TriageRecord> = lines
            .iter()
            .map(|l| serde_json::from_str(l).expect("decode jsonl"))
            .collect();
        assert_eq!(decoded, records);
    }

    #[test]
    fn write_triage_pack_zstd_parquet_roundtrip() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("nested/triage.PARQUET");

        let records = vec![
            make_record(TriageReason::MaxNumericDelta, 42.5, "pk_1"),
            TriageRecord {
                reason: TriageReason::Added,
                score: 1.0,
                column: None,
                key_json: r#"{"id":2}"#.to_owned(),
                pk_hash: "pk_2".to_owned(),
                before: None,
                after: Some("new_val".to_owned()),
            },
        ];

        let written = write_triage_pack(&path, &records).expect("write parquet");
        assert_eq!(written, 2);

        let file = std::fs::File::open(&path).expect("open parquet");
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("parquet builder");
        let metadata = builder.metadata().clone();
        let rows = lakediff_source::row_counts::file_rows(metadata.file_metadata(), path.display())
            .expect("footer row count");
        assert_eq!(rows, 2);
        let compression = metadata.row_group(0).column(0).compression();
        assert!(matches!(compression, parquet::basic::Compression::ZSTD(_)));

        let mut reader = builder.build().expect("parquet reader");
        let batch = reader.next().expect("batch").expect("ok batch");
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.num_columns(), 7);

        let schema = batch.schema();
        assert_eq!(schema.field(0).name(), "_triage_reason");
        assert_eq!(schema.field(1).name(), "_triage_score");
        assert_eq!(schema.field(2).name(), "_triage_column");
        assert_eq!(schema.field(3).name(), "_key_json");
        assert_eq!(schema.field(4).name(), "_pk_hash");
        assert_eq!(schema.field(5).name(), "_before");
        assert_eq!(schema.field(6).name(), "_after");

        let reasons = batch.column(0).as_string::<i32>();
        assert_eq!(reasons.value(0), "max_numeric_delta");
        assert_eq!(reasons.value(1), "added");

        let scores = batch.column(1).as_primitive::<Float64Type>();
        assert_eq!(scores.value(0), 42.5);
        assert_eq!(scores.value(1), 1.0);

        let cols = batch.column(2).as_string::<i32>();
        assert_eq!(cols.value(0), "col_a");
        assert!(cols.is_null(1));

        let befores = batch.column(5).as_string::<i32>();
        assert_eq!(befores.value(0), "1");
        assert!(befores.is_null(1));

        let afters = batch.column(6).as_string::<i32>();
        assert_eq!(afters.value(0), "2");
        assert_eq!(afters.value(1), "new_val");
    }
}
