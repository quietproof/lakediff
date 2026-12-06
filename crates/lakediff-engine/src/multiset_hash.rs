//! `lakediff hash`: canonical order-independent, duplicate-preserving multiset dataset digest.
//!
//! # Construction (`lkdf-multiset-v1`)
//!
//! 1. Take the top-level Arrow schema from `snapshot_meta()`; apply `select_columns`, then
//!    `ignore_columns` (unknown names are `InvalidContract`); sort the surviving columns by
//!    name (byte-wise). Physical column order in files therefore never matters.
//! 2. Each column gets a canonical logical type string (dictionary and run-end encodings are
//!    unwrapped, `Utf8`/`LargeUtf8`/`Utf8View` all become `Utf8`, likewise binary and list
//!    flavours; nullability and field metadata are excluded). `schema_digest` is BLAKE3
//!    derive-key (context `"lakediff lkdf-multiset-v1 schema"`) over, per column,
//!    `u64le len(name) || name || u64le len(type) || type`.
//! 3. One streaming scan projected to the selected columns. Columns are looked up by name in
//!    every batch, and `ColumnarHasher::hash_columns` produces one canonical 128-bit hash
//!    per row. That hash depends only on the row's cell values, the column names and their
//!    canonical ordinals, never on row position or batch boundaries.
//! 4. Each row hash `h` is expanded to a 2048-bit element: the first 256 bytes of the BLAKE3
//!    keyed XOF (key = `derive_key("lakediff lkdf-multiset-v1 row", b"")`) over
//!    `h.to_le_bytes()`. Elements are added into a 2048-bit accumulator (32 little-endian
//!    u64 limbs, wrapping modulo 2^2048). This is the AdHash multiset construction: addition
//!    is commutative (order independent) and, unlike XOR, two identical rows do not cancel.
//!    2048 bits are used because Wagner's generalized birthday attack makes 256-bit additive
//!    multiset hashes practically collidable.
//! 5. `digest_blake3` = BLAKE3 derive-key (context `"lakediff lkdf-multiset-v1 final"`) over
//!    `MULTISET_FORMAT_VERSION || schema_digest (32 raw bytes) || u64le row_count ||
//!    accumulator (256 bytes LE)`.
//!
//! Memory is O(1) beyond the batch in flight: a 256-byte accumulator and a counter.
//!
//! # Security model
//!
//! The per-row canonical hashes are 128-bit XXH3-based (non-cryptographic). The digest
//! therefore detects accidental and pipeline-induced changes (reordering, re-encoding,
//! dropped or duplicated rows, changed cells): two distinct rows collide with probability about
//! 2^-128, so for `n` row hashes the dataset-wide accidental collision probability is about
//! `n(n-1)/2^129` (birthday bound: ~2^64 rows). It is NOT a defence against adversarially crafted
//! collisions: an attacker who can choose row contents can find XXH3-128 collisions. Only the
//! multiset combiner itself (BLAKE3 expansion plus AdHash-2048) is cryptographic.
//!
//! # Canonical value semantics (inherited from the row hasher)
//!
//! `Int64` and `Decimal128` are hashed exactly (no `f64` rounding). All NaN bit patterns hash
//! identically. `-0.0` is canonicalized to `0.0`, so they hash identically (counted in
//! `canonicalized_float_count`). Dictionary-encoded and plain columns hash identically.
//!
//! # What counts as a type change
//!
//! The schema digest covers logical types (integer widths, decimal precision/scale, timestamp
//! unit and timezone, nesting). Physical/writer-specific details are deliberately excluded so the
//! same logical data written by different Parquet writers hashes identically: nullability flags,
//! field metadata, list/map child field names (`item` vs `element`), map `keys_sorted`,
//! dictionary/run-end encoding, `Utf8`/`LargeUtf8`/`Utf8View`, and top-level or nested struct
//! field order.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_schema::{DataType, Field};
use lakediff_core::canonical::is_variant_field;
use lakediff_core::hasher::ColumnarHasher;
use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_source::{LakeSource, ScanOptions};

use crate::report::{ExitOutcome, HashColumn, HashReport};

/// Digest construction version emitted as `format_version`.
pub const MULTISET_FORMAT_VERSION: &str = "lkdf-multiset-v1";

const SCHEMA_CONTEXT: &str = "lakediff lkdf-multiset-v1 schema";
const ROW_CONTEXT: &str = "lakediff lkdf-multiset-v1 row";
const FINAL_CONTEXT: &str = "lakediff lkdf-multiset-v1 final";

const ELEM_BYTES: usize = 256;
const LIMBS: usize = ELEM_BYTES / 8;

/// Options for [`hash_dataset`].
#[derive(Debug, Clone)]
pub struct HashOptions {
    pub budget: Arc<MemoryBudget>,
    pub ignore_columns: Vec<String>,
    pub select_columns: Vec<String>,
}

/// Canonical logical type string for a field (physical encodings normalized away).
fn canonical_type(field: &Field) -> String {
    if is_variant_field(field) {
        return "Variant".to_owned();
    }
    canonical_data_type(field.data_type())
}

fn canonical_data_type(dt: &DataType) -> String {
    match dt {
        DataType::Dictionary(_, v) => canonical_data_type(v),
        DataType::RunEndEncoded(_, v) => canonical_type(v),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => "Utf8".to_owned(),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => "Binary".to_owned(),
        DataType::List(c)
        | DataType::LargeList(c)
        | DataType::ListView(c)
        | DataType::LargeListView(c) => format!("List({})", canonical_type(c)),
        DataType::FixedSizeList(c, n) => format!("FixedSizeList({n}, {})", canonical_type(c)),
        DataType::Struct(fields) => {
            // Name-sorted, matching the row hasher (which hashes struct children in name order),
            // so nested field order is a physical-layout detail exactly like top-level order.
            let mut parts: Vec<(String, String)> = fields
                .iter()
                .map(|f| (format!("{:?}", f.name()), canonical_type(f)))
                .collect();
            parts.sort();
            let parts: Vec<String> = parts
                .into_iter()
                .map(|(name, ty)| format!("{name}: {ty}"))
                .collect();
            format!("Struct({})", parts.join(", "))
        }
        DataType::Map(entries, _) => match entries.data_type() {
            DataType::Struct(kv) if kv.len() == 2 => {
                format!(
                    "Map({}, {})",
                    canonical_type(&kv[0]),
                    canonical_type(&kv[1])
                )
            }
            other => format!("Map({})", canonical_data_type(other)),
        },
        other => format!("{other}"),
    }
}

fn select_columns(fields: &[Arc<Field>], opts: &HashOptions) -> Result<Vec<Arc<Field>>> {
    let mut seen = HashSet::new();
    for f in fields {
        if !seen.insert(f.name().as_str()) {
            return Err(LakeDiffError::SchemaIncompatible(format!(
                "duplicate top-level column name `{}`",
                f.name()
            )));
        }
    }
    let all: HashSet<&str> = fields.iter().map(|f| f.name().as_str()).collect();
    for c in opts.select_columns.iter().chain(opts.ignore_columns.iter()) {
        if !all.contains(c.as_str()) {
            return Err(LakeDiffError::InvalidContract(format!(
                "column `{c}` not found in schema"
            )));
        }
    }
    let select: HashSet<&str> = opts.select_columns.iter().map(String::as_str).collect();
    let ignore: HashSet<&str> = opts.ignore_columns.iter().map(String::as_str).collect();
    for c in &select {
        if ignore.contains(c) {
            return Err(LakeDiffError::InvalidContract(format!(
                "column `{c}` cannot appear in both select_columns and ignore_columns"
            )));
        }
    }
    let mut out: Vec<Arc<Field>> = fields
        .iter()
        .filter(|f| select.is_empty() || select.contains(f.name().as_str()))
        .filter(|f| !ignore.contains(f.name().as_str()))
        .cloned()
        .collect();
    if out.is_empty() {
        return Err(LakeDiffError::InvalidContract(
            "no columns left to hash after select/ignore".to_owned(),
        ));
    }
    out.sort_by(|a, b| a.name().as_bytes().cmp(b.name().as_bytes()));
    Ok(out)
}

fn schema_digest(columns: &[HashColumn]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key(SCHEMA_CONTEXT);
    for c in columns {
        h.update(&(c.name.len() as u64).to_le_bytes());
        h.update(c.name.as_bytes());
        h.update(&(c.canonical_type.len() as u64).to_le_bytes());
        h.update(c.canonical_type.as_bytes());
    }
    *h.finalize().as_bytes()
}

/// 2048-bit AdHash accumulator (wrapping addition modulo 2^2048).
struct Accumulator {
    limbs: [u64; LIMBS],
    row_hasher: blake3::Hasher,
}

impl Accumulator {
    fn new() -> Self {
        let key = blake3::derive_key(ROW_CONTEXT, b"");
        Self {
            limbs: [0; LIMBS],
            row_hasher: blake3::Hasher::new_keyed(&key),
        }
    }

    fn add_row(&mut self, h: u128) {
        let mut hasher = self.row_hasher.clone();
        hasher.update(&h.to_le_bytes());
        let mut e = [[0u8; 8]; LIMBS];
        hasher.finalize_xof().fill(e.as_flattened_mut());
        let mut carry = false;
        for (limb, b) in self.limbs.iter_mut().zip(e) {
            let (s1, c1) = limb.overflowing_add(u64::from_le_bytes(b));
            let (s2, c2) = s1.overflowing_add(u64::from(carry));
            *limb = s2;
            carry = c1 | c2;
        }
    }

    fn to_bytes(&self) -> [[u8; 8]; LIMBS] {
        let mut out = [[0u8; 8]; LIMBS];
        for (b, limb) in out.iter_mut().zip(self.limbs.iter()) {
            *b = limb.to_le_bytes();
        }
        out
    }
}

/// Compute the canonical multiset digest of `source` in one bounded streaming pass.
pub async fn hash_dataset(source: &dyn LakeSource, opts: &HashOptions) -> Result<HashReport> {
    let meta = source.snapshot_meta().await?;
    let schema = meta.arrow_schema.clone().ok_or_else(|| {
        LakeDiffError::Unsupported("source did not expose an Arrow schema; cannot hash".to_owned())
    })?;
    let selected = select_columns(schema.fields(), opts)?;
    let columns: Vec<HashColumn> = selected
        .iter()
        .map(|f| HashColumn {
            name: f.name().clone(),
            canonical_type: canonical_type(f),
        })
        .collect();
    let schema_dig = schema_digest(&columns);
    let names: Vec<&str> = columns.iter().map(|c| c.name.as_str()).collect();

    let mut scan = ScanOptions::with_budget(opts.budget.clone());
    scan.projected_columns = Some(columns.iter().map(|c| c.name.clone()).collect());
    let mut rx = source.open_scan(scan)?;

    let mut hasher = ColumnarHasher::new();
    let mut acc = Accumulator::new();
    let mut row_count: u64 = 0;

    while let Some(batch) = rx.recv().await {
        let batch = batch?;
        let bschema = batch.schema();
        let mut indices = Vec::with_capacity(names.len());
        for n in &names {
            let idx = bschema.index_of(n).map_err(|_| {
                LakeDiffError::SchemaIncompatible(format!(
                    "scanned batch is missing selected column `{n}`"
                ))
            })?;
            indices.push(idx);
        }
        let hashes = hasher.hash_columns(&batch, &indices, &names)?;
        for &h in hashes {
            acc.add_row(h);
        }
        row_count = row_count.saturating_add(hashes.len() as u64);
    }

    let mut fin = blake3::Hasher::new_derive_key(FINAL_CONTEXT);
    fin.update(MULTISET_FORMAT_VERSION.as_bytes());
    fin.update(&schema_dig);
    fin.update(&row_count.to_le_bytes());
    fin.update(acc.to_bytes().as_flattened());

    Ok(HashReport {
        uri: meta.uri.clone(),
        format_version: MULTISET_FORMAT_VERSION.to_owned(),
        digest_blake3: fin.finalize().to_hex().to_string(),
        schema_digest: blake3::Hash::from_bytes(schema_dig).to_hex().to_string(),
        row_count,
        columns,
        files_hashed: meta.total_files,
        canonicalized_float_count: hasher.canonicalized_float_count(),
        memory_limit_resolved_bytes: opts.budget.total_bytes(),
        memory_limit_source: String::new(),
        findings: vec![],
        outcome: ExitOutcome::Clean,
    })
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::fs::File;
    use std::path::Path;

    use arrow_array::types::Int32Type;
    use arrow_array::{
        Array, ArrayRef, Decimal128Array, DictionaryArray, Float64Array, Int32Array, Int64Array,
        RecordBatch, StringArray,
    };
    use arrow_schema::Schema;
    use lakediff_source::open_source;
    use parquet::arrow::ArrowWriter;
    use parquet::basic::Compression;
    use parquet::file::properties::WriterProperties;

    use super::*;

    fn write(path: &Path, batch: &RecordBatch, props: Option<WriterProperties>) {
        let file = File::create(path).unwrap();
        let mut w = ArrowWriter::try_new(file, batch.schema(), props).unwrap();
        w.write(batch).unwrap();
        w.close().unwrap();
    }

    fn opts() -> HashOptions {
        HashOptions {
            budget: Arc::new(MemoryBudget::default()),
            ignore_columns: vec![],
            select_columns: vec![],
        }
    }

    async fn hash_path(p: &Path, o: &HashOptions) -> Result<HashReport> {
        let src = open_source(p.to_str().unwrap()).await?;
        hash_dataset(src.as_ref(), o).await
    }

    async fn hash_batch(batch: &RecordBatch) -> HashReport {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("t.parquet");
        write(&p, batch, None);
        hash_path(&p, &opts()).await.unwrap()
    }

    fn ids_vals(ids: &[i64], vals: &[Option<&str>]) -> RecordBatch {
        RecordBatch::try_from_iter(vec![
            ("id", Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef),
            ("v", Arc::new(StringArray::from(vals.to_vec())) as ArrayRef),
        ])
        .unwrap()
    }

    fn rows(rs: &[(i64, &str)]) -> RecordBatch {
        let ids: Vec<i64> = rs.iter().map(|r| r.0).collect();
        let vals: Vec<Option<&str>> = rs.iter().map(|r| Some(r.1)).collect();
        ids_vals(&ids, &vals)
    }

    #[tokio::test]
    async fn permutation_invariance() {
        let a = hash_batch(&rows(&[(1, "a"), (2, "b"), (3, "c"), (4, "d")])).await;
        let b = hash_batch(&rows(&[(3, "c"), (1, "a"), (4, "d"), (2, "b")])).await;
        assert_eq!(a.digest_blake3, b.digest_blake3);
        assert_eq!(a.row_count, 4);
        assert_eq!(a.format_version, MULTISET_FORMAT_VERSION);
    }

    #[tokio::test]
    async fn layout_compression_and_file_split_invariance() {
        let dir = tempfile::tempdir().unwrap();
        let batch = rows(&[(1, "a"), (2, "b"), (3, "c"), (4, "d"), (5, "e")]);

        let p1 = dir.path().join("one.parquet");
        write(
            &p1,
            &batch,
            Some(
                WriterProperties::builder()
                    .set_max_row_group_row_count(Some(2))
                    .set_compression(Compression::ZSTD(Default::default()))
                    .build(),
            ),
        );
        let p2 = dir.path().join("two.parquet");
        write(
            &p2,
            &batch,
            Some(
                WriterProperties::builder()
                    .set_compression(Compression::UNCOMPRESSED)
                    .build(),
            ),
        );
        let p3 = dir.path().join("three.parquet");
        write(
            &p3,
            &batch,
            Some(
                WriterProperties::builder()
                    .set_compression(Compression::SNAPPY)
                    .build(),
            ),
        );
        let h1 = hash_path(&p1, &opts()).await.unwrap();
        let h2 = hash_path(&p2, &opts()).await.unwrap();
        let h3 = hash_path(&p3, &opts()).await.unwrap();
        assert_eq!(h1.digest_blake3, h2.digest_blake3);
        assert_eq!(h1.digest_blake3, h3.digest_blake3);

        let split = dir.path().join("split");
        std::fs::create_dir(&split).unwrap();
        write(
            &split.join("part-0.parquet"),
            &rows(&[(5, "e"), (2, "b")]),
            None,
        );
        write(
            &split.join("part-1.parquet"),
            &rows(&[(1, "a"), (4, "d"), (3, "c")]),
            None,
        );
        let hs = hash_path(&split, &opts()).await.unwrap();
        assert_eq!(hs.digest_blake3, h1.digest_blake3);
        assert_eq!(h1.files_hashed, 1);
        assert_eq!(hs.files_hashed, 2);
    }

    #[tokio::test]
    async fn physical_column_order_invariance() {
        let ab = rows(&[(1, "a"), (2, "b")]);
        let ba = ab.project(&[1, 0]).unwrap();
        assert_eq!(ba.schema().field(0).name(), "v");
        let h1 = hash_batch(&ab).await;
        let h2 = hash_batch(&ba).await;
        assert_eq!(h1.digest_blake3, h2.digest_blake3);
        assert_eq!(h1.columns[0].name, "id");
    }

    #[tokio::test]
    async fn duplicate_sensitivity() {
        let a = hash_batch(&rows(&[(1, "a")])).await.digest_blake3;
        let aa = hash_batch(&rows(&[(1, "a"), (1, "a")])).await.digest_blake3;
        let aaa = hash_batch(&rows(&[(1, "a"), (1, "a"), (1, "a")]))
            .await
            .digest_blake3;
        assert_ne!(a, aa);
        assert_ne!(a, aaa);
        assert_ne!(aa, aaa);
        let ab = hash_batch(&rows(&[(1, "a"), (2, "b")])).await.digest_blake3;
        let abcc = hash_batch(&rows(&[(1, "a"), (2, "b"), (3, "c"), (3, "c")]))
            .await
            .digest_blake3;
        assert_ne!(ab, abcc);
    }

    #[tokio::test]
    async fn equal_size_multisets_differing_only_in_multiplicity() {
        // A sum that let equal rows cancel (XOR) would map both {a,a,b} and {b,c,c} to {b}; the
        // mixed-in row count cannot tell them apart because both have three rows.
        let aab = hash_batch(&rows(&[(1, "a"), (1, "a"), (2, "b")])).await;
        let bcc = hash_batch(&rows(&[(2, "b"), (3, "c"), (3, "c")])).await;
        assert_eq!(aab.row_count, bcc.row_count);
        assert_ne!(aab.digest_blake3, bcc.digest_blake3);
    }

    #[tokio::test]
    async fn cell_null_type_and_rename_sensitivity() {
        let base = hash_batch(&rows(&[(1, "a"), (2, "b")])).await;
        let changed = hash_batch(&rows(&[(1, "a"), (2, "c")])).await;
        assert_ne!(base.digest_blake3, changed.digest_blake3);

        let with_null = hash_batch(&ids_vals(&[1, 2], &[Some("a"), None])).await;
        let with_empty = hash_batch(&ids_vals(&[1, 2], &[Some("a"), Some("")])).await;
        assert_ne!(with_null.digest_blake3, with_empty.digest_blake3);
        assert_ne!(with_null.digest_blake3, base.digest_blake3);

        let i32b = RecordBatch::try_from_iter(vec![(
            "x",
            Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
        )])
        .unwrap();
        let i64b = RecordBatch::try_from_iter(vec![(
            "x",
            Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
        )])
        .unwrap();
        let h32 = hash_batch(&i32b).await;
        let h64 = hash_batch(&i64b).await;
        assert_ne!(h32.schema_digest, h64.schema_digest);
        assert_ne!(h32.digest_blake3, h64.digest_blake3);

        let renamed = RecordBatch::try_from_iter(vec![
            ("id2", Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef),
            ("v", Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef),
        ])
        .unwrap();
        let hr = hash_batch(&renamed).await;
        assert_ne!(base.digest_blake3, hr.digest_blake3);
        assert_ne!(base.schema_digest, hr.schema_digest);
    }

    #[tokio::test]
    async fn exact_int64_and_decimal() {
        let mk = |v: i64| {
            RecordBatch::try_from_iter(vec![("x", Arc::new(Int64Array::from(vec![v])) as ArrayRef)])
                .unwrap()
        };
        let a = hash_batch(&mk(9_007_199_254_740_993)).await;
        let b = hash_batch(&mk(9_007_199_254_740_992)).await;
        assert_ne!(a.digest_blake3, b.digest_blake3);

        let dec = |v: i128| {
            let arr = Decimal128Array::from(vec![v])
                .with_precision_and_scale(38, 18)
                .unwrap();
            RecordBatch::try_from_iter(vec![("d", Arc::new(arr) as ArrayRef)]).unwrap()
        };
        let one = 10_i128.pow(18);
        let d1 = hash_batch(&dec(one)).await;
        let d2 = hash_batch(&dec(one + 1)).await;
        assert_ne!(d1.digest_blake3, d2.digest_blake3);
    }

    #[tokio::test]
    async fn float_canonicalization() {
        let mk = |v: Vec<f64>| {
            RecordBatch::try_from_iter(vec![("f", Arc::new(Float64Array::from(v)) as ArrayRef)])
                .unwrap()
        };
        let nan1 = f64::from_bits(0x7ff8_0000_0000_0000);
        let nan2 = f64::from_bits(0x7ff8_0000_0000_1234);
        assert!(nan1.is_nan() && nan2.is_nan());
        let a = hash_batch(&mk(vec![nan1, 1.5])).await;
        let b = hash_batch(&mk(vec![nan2, 1.5])).await;
        assert_eq!(a.digest_blake3, b.digest_blake3);

        // Existing canonical semantics: -0.0 is canonicalized to 0.0.
        let z = hash_batch(&mk(vec![0.0])).await;
        let nz = hash_batch(&mk(vec![-0.0])).await;
        assert_eq!(z.digest_blake3, nz.digest_blake3);
        assert!(nz.canonicalized_float_count >= 1);
    }

    #[tokio::test]
    async fn dictionary_equals_plain_utf8() {
        let plain = RecordBatch::try_from_iter(vec![(
            "s",
            Arc::new(StringArray::from(vec![
                Some("x"),
                Some("y"),
                None,
                Some("x"),
            ])) as ArrayRef,
        )])
        .unwrap();
        let dict: DictionaryArray<Int32Type> = vec![Some("x"), Some("y"), None, Some("x")]
            .into_iter()
            .collect();
        let dictb = RecordBatch::try_from_iter(vec![("s", Arc::new(dict) as ArrayRef)]).unwrap();
        assert!(matches!(
            dictb.column(0).data_type(),
            DataType::Dictionary(_, _)
        ));
        let hp = hash_batch(&plain).await;
        let hd = hash_batch(&dictb).await;
        assert_eq!(hp.schema_digest, hd.schema_digest);
        assert_eq!(hp.digest_blake3, hd.digest_blake3);
    }

    #[tokio::test]
    async fn select_ignore_and_empty() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("t.parquet");
        write(&p, &rows(&[(1, "a"), (2, "b")]), None);

        let only_id = HashOptions {
            select_columns: vec!["id".into()],
            ..opts()
        };
        let ign_v = HashOptions {
            ignore_columns: vec!["v".into()],
            ..opts()
        };
        let r1 = hash_path(&p, &only_id).await.unwrap();
        let r2 = hash_path(&p, &ign_v).await.unwrap();
        let full = hash_path(&p, &opts()).await.unwrap();
        assert_eq!(r1.digest_blake3, r2.digest_blake3);
        assert_ne!(r1.digest_blake3, full.digest_blake3);
        assert_eq!(r1.columns.len(), 1);

        // Hashing only `id` equals hashing a file that only has `id`.
        let q = dir.path().join("id_only.parquet");
        write(
            &q,
            &rows(&[(1, "zz"), (2, "yy")]).project(&[0]).unwrap(),
            None,
        );
        assert_eq!(
            hash_path(&q, &opts()).await.unwrap().digest_blake3,
            r1.digest_blake3
        );

        let unknown_sel = HashOptions {
            select_columns: vec!["nope".into()],
            ..opts()
        };
        assert!(matches!(
            hash_path(&p, &unknown_sel).await,
            Err(LakeDiffError::InvalidContract(_))
        ));
        let unknown_ign = HashOptions {
            ignore_columns: vec!["nope".into()],
            ..opts()
        };
        assert!(matches!(
            hash_path(&p, &unknown_ign).await,
            Err(LakeDiffError::InvalidContract(_))
        ));
        let all_ign = HashOptions {
            ignore_columns: vec!["id".into(), "v".into()],
            ..opts()
        };
        assert!(matches!(
            hash_path(&p, &all_ign).await,
            Err(LakeDiffError::InvalidContract(_))
        ));
    }

    #[test]
    fn canonical_type_strings() {
        use arrow_schema::Fields;
        let f = |dt: DataType| Field::new("c", dt, true);
        let dict = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::LargeUtf8));
        assert_eq!(canonical_type(&f(dict)), "Utf8");
        assert_eq!(canonical_type(&f(DataType::BinaryView)), "Binary");
        let list = DataType::LargeList(Arc::new(Field::new("i", DataType::Utf8View, true)));
        assert_eq!(canonical_type(&f(list)), "List(Utf8)");
        let st = DataType::Struct(Fields::from(vec![
            Field::new("b", DataType::Int32, true),
            Field::new("a", DataType::Binary, false),
        ]));
        assert_eq!(
            canonical_type(&f(st)),
            "Struct(\"a\": Binary, \"b\": Int32)"
        );
        assert_eq!(
            canonical_type(&f(DataType::FixedSizeList(
                Arc::new(Field::new("i", DataType::Int64, true)),
                3
            ))),
            "FixedSizeList(3, Int64)"
        );
    }

    #[tokio::test]
    async fn nested_struct_field_order_is_not_content() {
        use arrow_array::{ArrayRef, StructArray};
        use arrow_schema::Fields;
        let mk = |swap: bool| {
            let a: ArrayRef = Arc::new(Int64Array::from(vec![1_i64, 2]));
            let b: ArrayRef = Arc::new(arrow_array::StringArray::from(vec!["x", "y"]));
            let fa = Arc::new(Field::new("a", DataType::Int64, true));
            let fb = Arc::new(Field::new("b", DataType::Utf8, true));
            let parts: Vec<(Arc<Field>, ArrayRef)> = if swap {
                vec![(fb, b), (fa, a)]
            } else {
                vec![(fa, a), (fb, b)]
            };
            let st = StructArray::from(parts);
            let fields: Fields = st.fields().clone();
            let schema = Arc::new(Schema::new(vec![Field::new(
                "s",
                DataType::Struct(fields),
                true,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(st) as ArrayRef]).unwrap()
        };
        let ab = hash_batch(&mk(false)).await;
        let ba = hash_batch(&mk(true)).await;
        assert_eq!(ab.schema_digest, ba.schema_digest);
        assert_eq!(ab.digest_blake3, ba.digest_blake3);
    }

    #[test]
    fn accumulator_order_independent_and_duplicates_add() {
        let mut a = Accumulator::new();
        a.add_row(7);
        let once = a.to_bytes();
        a.add_row(7);
        assert_ne!(a.to_bytes(), [[0u8; 8]; LIMBS]);
        assert_ne!(a.to_bytes(), once);
        let mut x = Accumulator::new();
        let mut y = Accumulator::new();
        for h in [1u128, 2, 3, 99] {
            x.add_row(h);
        }
        for h in [99u128, 3, 1, 2] {
            y.add_row(h);
        }
        assert_eq!(x.to_bytes(), y.to_bytes());
        // Carry propagation across limbs.
        let mut c = Accumulator::new();
        c.limbs = [u64::MAX; LIMBS];
        c.limbs[LIMBS - 1] = 0;
        let before = c.to_bytes();
        c.add_row(5);
        assert_ne!(c.to_bytes(), before);
    }

    #[tokio::test]
    async fn golden_vector() {
        let r = hash_batch(&rows(&[(1, "alpha"), (2, "beta"), (2, "beta")])).await;
        assert_eq!(
            r.schema_digest,
            "5b6a4974b4cb2afc93183c30ff95812930df43d49da769c6d15d1ca70da61ad9"
        );
        assert_eq!(
            r.digest_blake3,
            "375c52e9c88e27c474c1677d17dd64d48c9bbf75199fc09036d730e24d895c1d"
        );
    }

    /// Run with: `cargo test -p lakediff-engine --release -- --ignored throughput --nocapture`
    #[tokio::test]
    #[ignore = "perf measurement"]
    #[allow(clippy::print_stdout)]
    async fn throughput_one_million_rows() {
        let n: i64 = 1_000_000;
        let ids: Vec<i64> = (0..n).collect();
        let strs: Vec<String> = ids.iter().map(|i| format!("name-{}", i % 5000)).collect();
        let f: Vec<f64> = ids.iter().map(|i| *i as f64 * 0.37).collect();
        let g: Vec<i32> = ids.iter().map(|i| (*i % 977) as i32).collect();
        let t: Vec<String> = ids
            .iter()
            .map(|i| format!("{:x}", i * 2_654_435_761))
            .collect();
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("name", DataType::Utf8, false),
                Field::new("f", DataType::Float64, false),
                Field::new("g", DataType::Int32, false),
                Field::new("t", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(Int64Array::from(ids)) as ArrayRef,
                Arc::new(StringArray::from(strs)),
                Arc::new(Float64Array::from(f)),
                Arc::new(Int32Array::from(g)),
                Arc::new(StringArray::from(t)),
            ],
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("big.parquet");
        write(&p, &batch, None);
        let start = std::time::Instant::now();
        let r = hash_path(&p, &opts()).await.unwrap();
        let el = start.elapsed().as_secs_f64();
        assert_eq!(r.row_count, n as u64);
        println!("HASH_THROUGHPUT rows/s = {:.0} ({el:.2}s)", n as f64 / el);
    }
}
