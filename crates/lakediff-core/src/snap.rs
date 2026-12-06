use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::budget::MemoryBudget;
use crate::error::{LakeDiffError, Result};
use crate::spill::{
    BUCKET_BUFFER_BYTES, MAX_FRAME_PAYLOAD_BYTES, NUM_BUCKETS, RecordSpillLocalBatcher,
    RecordSpillWriter, SPILL_FRAME_MAGIC, SpillRecord, read_exact_or_eof, write_raw_spill_frame,
};

/// 8-byte magic header for `.snap` baseline files (`"LKDFSNAP"`).
pub const SNAP_MAGIC: [u8; 8] = *b"LKDFSNAP";
/// Current `.snap` binary format version.
// Conditional 3-file `.snap` version bump procedure:
// If any future change alters hash bits, bump atomically in:
//   1. `crates/lakediff-core/src/snap.rs` (`pub const SNAP_VERSION: u32 = 2;`),
//   2. `crates/lakediff-core/src/snap.rs` (`snap_corruption_matrix`) + golden fixtures, and
//   3. `tests/e2e/e2e_harness.py:507` (`assert_lkdfsnap_header`).
pub const SNAP_VERSION: u32 = 1;
/// `.snap` format version when `VARIANT` columns are present.
pub const SNAP_VERSION_VARIANT: u32 = 2;
/// Fixed header size in bytes.
pub const SNAP_HEADER_BYTES: usize = 64;
/// Fixed 256-entry bucket directory size in bytes (`256 * 16`).
pub const SNAP_DIR_BYTES: usize = NUM_BUCKETS * 16;
/// Byte offset where raw `crc32fast`-framed bucket payloads begin (`64 + 4096 = 4160`).
pub const SNAP_DATA_OFFSET: u64 = (SNAP_HEADER_BYTES + SNAP_DIR_BYTES) as u64;

static SNAP_STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Compact 24-byte record stored inside `.snap` baseline files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapRecord {
    pub pk_hash: u128,
    pub val_hash: u64,
}

impl SnapRecord {
    /// Serialized wire size in bytes.
    pub const BYTE_LEN: usize = 24;

    /// Top 8 bits `[120..128)` selecting the 256-way L1 bucket.
    #[must_use]
    #[inline]
    pub const fn l1_bucket(&self) -> u8 {
        (self.pk_hash >> 120) as u8
    }

    /// Second 8 bits `[112..120)` selecting the 256-way L2 sub-partition bucket.
    #[must_use]
    #[inline]
    pub const fn l2_bucket(&self) -> u8 {
        ((self.pk_hash >> 112) & 0xFF) as u8
    }

    /// Encode into a deterministic 24-byte little-endian array.
    #[must_use]
    #[inline]
    pub const fn to_le_bytes(&self) -> [u8; 24] {
        let pk = self.pk_hash.to_le_bytes();
        let val = self.val_hash.to_le_bytes();
        [
            pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], pk[6], pk[7], pk[8], pk[9], pk[10], pk[11],
            pk[12], pk[13], pk[14], pk[15], val[0], val[1], val[2], val[3], val[4], val[5], val[6],
            val[7],
        ]
    }

    /// Decode a deterministic 24-byte little-endian array into a [`SnapRecord`].
    #[must_use]
    #[inline]
    pub const fn from_le_bytes(bytes: &[u8; 24]) -> Self {
        let pk_hash = u128::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let val_hash = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        Self { pk_hash, val_hash }
    }
}

impl SpillRecord<24> for SnapRecord {
    #[inline]
    fn bucket(&self) -> usize {
        self.l1_bucket() as usize
    }

    #[inline]
    fn sort_key(&self) -> u128 {
        self.pk_hash
    }

    #[inline]
    fn to_le_bytes(&self) -> [u8; 24] {
        SnapRecord::to_le_bytes(self)
    }

    #[inline]
    fn from_le_bytes(bytes: &[u8; 24]) -> Self {
        SnapRecord::from_le_bytes(bytes)
    }
}

/// Decoded 64-byte `LKDFSNAP` v1 file header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapHeader {
    pub version: u32,
    pub flags: u32,
    pub row_count: u64,
    pub schema_fingerprint: u128,
    pub key_fingerprint: u128,
    pub header_crc32: u32,
}

impl SnapHeader {
    fn new_with_version(
        version: u32,
        row_count: u64,
        schema_fingerprint: u128,
        key_fingerprint: u128,
    ) -> Self {
        let mut h = Self {
            version,
            flags: 0,
            row_count,
            schema_fingerprint,
            key_fingerprint,
            header_crc32: 0,
        };
        let raw = h.encode_without_crc();
        h.header_crc32 = crc32fast::hash(&raw[..60]);
        h
    }

    fn encode_without_crc(&self) -> [u8; SNAP_HEADER_BYTES] {
        let mut buf = [0u8; SNAP_HEADER_BYTES];
        buf[0..8].copy_from_slice(&SNAP_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.row_count.to_le_bytes());
        buf[24..40].copy_from_slice(&self.schema_fingerprint.to_le_bytes());
        buf[40..56].copy_from_slice(&self.key_fingerprint.to_le_bytes());
        // [56..60] reserved = [0; 4]
        buf[60..64].copy_from_slice(&self.header_crc32.to_le_bytes());
        buf
    }

    fn to_bytes(self) -> [u8; SNAP_HEADER_BYTES] {
        let mut buf = self.encode_without_crc();
        let crc = crc32fast::hash(&buf[..60]);
        buf[60..64].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    fn decode_for_version(buf: &[u8; SNAP_HEADER_BYTES], expected_version: u32) -> Result<Self> {
        if buf[0..8] != SNAP_MAGIC {
            return Err(LakeDiffError::SpillCorrupt(
                "invalid .snap magic (expected LKDFSNAP)".to_owned(),
            ));
        }
        let version = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let expected_crc = u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]);
        let actual_crc = crc32fast::hash(&buf[..60]);
        if actual_crc != expected_crc {
            if version != expected_version {
                return Err(LakeDiffError::UnsupportedSnapVersion {
                    found: version,
                    expected: expected_version,
                    crc_note: " (header CRC unverifiable)",
                });
            }
            return Err(LakeDiffError::SpillCorrupt(format!(
                ".snap header CRC32 mismatch: expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}"
            )));
        }
        if version != expected_version {
            return Err(LakeDiffError::UnsupportedSnapVersion {
                found: version,
                expected: expected_version,
                crc_note: "",
            });
        }
        let flags = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        if flags != 0 {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "unsupported .snap flags 0x{flags:08X} (expected 0)"
            )));
        }

        let row_count = u64::from_le_bytes([
            buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
        ]);
        let schema_fingerprint = u128::from_le_bytes([
            buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31], buf[32],
            buf[33], buf[34], buf[35], buf[36], buf[37], buf[38], buf[39],
        ]);
        let key_fingerprint = u128::from_le_bytes([
            buf[40], buf[41], buf[42], buf[43], buf[44], buf[45], buf[46], buf[47], buf[48],
            buf[49], buf[50], buf[51], buf[52], buf[53], buf[54], buf[55],
        ]);

        Ok(Self {
            version,
            flags,
            row_count,
            schema_fingerprint,
            key_fingerprint,
            header_crc32: expected_crc,
        })
    }
}

/// Directory entry describing one raw `crc32fast`-framed bucket in a `.snap` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapBucketMeta {
    pub byte_offset: u64,
    pub row_count: u64,
}

struct StagingFileGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Out-of-core 256-bucket `.snap` baseline writer.
///
/// Partitions incoming [`SnapRecord`]s via a temporary [`RecordSpillWriter<24>`], then streams
/// each bucket's raw `crc32fast`-framed `LKSP` frames sequentially into a staging file and atomically
/// renames it onto the target path on [`SnapWriter::finish`].
#[derive(Debug)]
pub struct SnapWriter {
    target_path: PathBuf,
    schema_fingerprint: u128,
    key_fingerprint: u128,
    has_variant: bool,
    spill: RecordSpillWriter<24>,
    bucket_counts: Vec<AtomicU64>,
}

impl SnapWriter {
    /// Creates a new out-of-core `.snap` writer targeting `target_path`.
    pub fn new(
        target_path: impl AsRef<Path>,
        schema_fingerprint: u128,
        key_fingerprint: u128,
        budget: Option<Arc<MemoryBudget>>,
    ) -> Result<Self> {
        let spill = RecordSpillWriter::<24>::new_temp(budget)?;
        let bucket_counts = (0..NUM_BUCKETS).map(|_| AtomicU64::new(0)).collect();
        Ok(Self {
            target_path: target_path.as_ref().to_path_buf(),
            schema_fingerprint,
            key_fingerprint,
            has_variant: false,
            spill,
            bucket_counts,
        })
    }

    /// Marks whether the table contains Parquet `VARIANT` columns (bumps `.snap` version to 2).
    #[must_use]
    pub const fn with_variant(mut self, has_variant: bool) -> Self {
        self.has_variant = has_variant;
        self
    }

    /// Writes a single [`SnapRecord`] into its partition bucket.
    pub fn write_record(&self, record: SnapRecord) -> Result<()> {
        let bucket = record.bucket();
        self.spill.write_record(record)?;
        self.bucket_counts[bucket].fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Creates a thread-local staging batcher bound to this `.snap` writer.
    #[must_use]
    pub fn local_batcher(&self) -> SnapLocalBatcher<'_> {
        SnapLocalBatcher::new(self)
    }

    /// Finalizes the `.snap` file atomically and returns its verified [`SnapHeader`].
    pub fn finish(self) -> Result<SnapHeader> {
        let spill_reader = self.spill.finish()?;

        let parent = match self.target_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => {
                std::fs::create_dir_all(p)?;
                p
            }
            _ => Path::new("."),
        };
        let file_name = self
            .target_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("snapshot");
        let seq = SNAP_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let staging_path = parent.join(format!(".{file_name}.{pid}.{seq}.snap.tmp"));
        let mut guard = StagingFileGuard::new(staging_path.clone());

        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging_path)?;
        let mut writer = BufWriter::new(file);

        // Reserve space for the 64B header + 4096B bucket directory.
        let placeholder = [0u8; SNAP_HEADER_BYTES + SNAP_DIR_BYTES];
        writer.write_all(&placeholder)?;

        let mut cursor = SNAP_DATA_OFFSET;
        let mut total_rows: u64 = 0;
        let mut dir_entries = [SnapBucketMeta {
            byte_offset: SNAP_DATA_OFFSET,
            row_count: 0,
        }; NUM_BUCKETS];

        const SNAP_FRAME_RECORDS: usize = BUCKET_BUFFER_BYTES / SnapRecord::BYTE_LEN;
        let mut bucket_records: Vec<SnapRecord> = Vec::new();
        let mut frame_raw: Vec<u8> = Vec::with_capacity(SNAP_FRAME_RECORDS * SnapRecord::BYTE_LEN);

        for (bucket, entry) in dir_entries.iter_mut().enumerate() {
            let count = self.bucket_counts[bucket].load(Ordering::Acquire);
            entry.byte_offset = cursor;
            entry.row_count = count;
            total_rows = total_rows.checked_add(count).ok_or_else(|| {
                LakeDiffError::SpillCorrupt("snapshot total row_count overflow".to_owned())
            })?;

            bucket_records.clear();
            spill_reader.read_bucket_into(bucket, &mut bucket_records)?;
            let decoded_count = bucket_records.len() as u64;
            if decoded_count != count {
                return Err(LakeDiffError::SpillCorrupt(format!(
                    "snapshot bucket {bucket} count mismatch: expected {count}, got {decoded_count}"
                )));
            }

            // Strictly in-place sort by pk_hash (zero O(N) scratch copy).
            bucket_records.sort_unstable_by_key(|r| r.pk_hash);

            let mut copied: u64 = 0;
            for chunk in bucket_records.chunks(SNAP_FRAME_RECORDS) {
                frame_raw.clear();
                for rec in chunk {
                    frame_raw.extend_from_slice(&rec.to_le_bytes());
                }
                let frame_bytes = write_raw_spill_frame(&mut writer, &frame_raw)?;
                copied = copied.checked_add(frame_bytes).ok_or_else(|| {
                    LakeDiffError::SpillCorrupt("snapshot bucket byte count overflow".to_owned())
                })?;
            }

            if count == 0 && copied != 0 {
                return Err(LakeDiffError::SpillCorrupt(format!(
                    "unexpected {copied} bytes in empty snapshot bucket {bucket}"
                )));
            }
            if count > 0 && copied == 0 {
                return Err(LakeDiffError::SpillCorrupt(format!(
                    "missing payload frames for non-empty snapshot bucket {bucket} ({count} rows)"
                )));
            }
            cursor = cursor.checked_add(copied).ok_or_else(|| {
                LakeDiffError::SpillCorrupt("snapshot byte offset overflow".to_owned())
            })?;
        }

        writer.flush()?;
        let mut file = writer
            .into_inner()
            .map_err(|err| LakeDiffError::Io(err.into_error()))?;
        file.seek(SeekFrom::Start(0))?;

        let version = if self.has_variant {
            SNAP_VERSION_VARIANT
        } else {
            SNAP_VERSION
        };
        let header = SnapHeader::new_with_version(
            version,
            total_rows,
            self.schema_fingerprint,
            self.key_fingerprint,
        );
        file.write_all(&header.to_bytes())?;

        let mut dir_buf = [0u8; SNAP_DIR_BYTES];
        for (i, entry) in dir_entries.iter().enumerate() {
            let base = i * 16;
            dir_buf[base..base + 8].copy_from_slice(&entry.byte_offset.to_le_bytes());
            dir_buf[base + 8..base + 16].copy_from_slice(&entry.row_count.to_le_bytes());
        }
        file.write_all(&dir_buf)?;
        file.flush()?;
        drop(file);

        std::fs::rename(&staging_path, &self.target_path)?;
        guard.disarm();

        Ok(header)
    }
}

/// Thread-local staging batcher for [`SnapWriter`].
#[derive(Debug)]
pub struct SnapLocalBatcher<'a> {
    inner: RecordSpillLocalBatcher<'a, 24>,
    bucket_counts: &'a [AtomicU64],
    local_counts: Vec<u64>,
}

impl<'a> SnapLocalBatcher<'a> {
    /// Creates a new [`SnapLocalBatcher`] bound to `writer`.
    #[must_use]
    pub fn new(writer: &'a SnapWriter) -> Self {
        Self {
            inner: writer.spill.local_batcher(),
            bucket_counts: &writer.bucket_counts,
            local_counts: vec![0; NUM_BUCKETS],
        }
    }

    /// Stages a [`SnapRecord`], flushing its bucket slice to the shared writer when full.
    pub fn push(&mut self, record: SnapRecord) -> Result<()> {
        let bucket = record.bucket();
        self.inner.push(record)?;
        self.local_counts[bucket] += 1;
        Ok(())
    }

    /// Flushes all staged records and updates the parent writer's bucket counts.
    pub fn flush(&mut self) -> Result<()> {
        self.inner.flush()?;
        for (bucket, count) in self.local_counts.iter_mut().enumerate() {
            if *count > 0 {
                self.bucket_counts[bucket].fetch_add(*count, Ordering::Release);
                *count = 0;
            }
        }
        Ok(())
    }
}

impl Drop for SnapLocalBatcher<'_> {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

/// Validated reader for `LKDFSNAP` v1 `.snap` baseline files.
#[derive(Debug)]
pub struct SnapReader {
    path: PathBuf,
    file_len: u64,
    header: SnapHeader,
    directory: Vec<SnapBucketMeta>,
}

/// Streaming O(1)-RAM iterator over sorted [`SnapRecord`]s in a single `.snap` bucket.
#[derive(Debug)]
pub struct SnapBucketIter {
    bucket: usize,
    expected_rows: u64,
    decoded_rows: u64,
    prev_pk_hash: Option<u128>,
    reader: Option<BufReader<std::io::Take<File>>>,
    frame_buf: Vec<u8>,
    cursor: usize,
    finished: bool,
}

impl SnapBucketIter {
    fn next_record_inner(&mut self) -> Result<Option<SnapRecord>> {
        loop {
            if self.cursor + SnapRecord::BYTE_LEN <= self.frame_buf.len() {
                let slice = &self.frame_buf[self.cursor..self.cursor + SnapRecord::BYTE_LEN];
                self.cursor += SnapRecord::BYTE_LEN;
                let bytes: [u8; 24] = slice.try_into().map_err(|_| {
                    LakeDiffError::SpillCorrupt("invalid .snap record chunk".to_owned())
                })?;
                let rec = SnapRecord::from_le_bytes(&bytes);
                if rec.bucket() != self.bucket {
                    return Err(LakeDiffError::SpillCorrupt(format!(
                        ".snap record in bucket {} belongs to bucket {}",
                        self.bucket,
                        rec.bucket()
                    )));
                }
                if let Some(prev) = self.prev_pk_hash
                    && rec.pk_hash < prev
                {
                    return Err(LakeDiffError::SpillCorrupt(format!(
                        ".snap bucket {} has unsorted pk_hash (0x{:032x} < 0x{:032x})",
                        self.bucket, rec.pk_hash, prev
                    )));
                }
                if self.decoded_rows >= self.expected_rows {
                    return Err(LakeDiffError::SpillCorrupt(format!(
                        ".snap bucket {} has more rows than expected {}",
                        self.bucket, self.expected_rows
                    )));
                }
                self.prev_pk_hash = Some(rec.pk_hash);
                self.decoded_rows += 1;
                return Ok(Some(rec));
            }

            let Some(reader) = self.reader.as_mut() else {
                return Ok(None);
            };

            let mut header = [0u8; 12];
            if !read_exact_or_eof(reader, &mut header)? {
                if self.decoded_rows != self.expected_rows {
                    return Err(LakeDiffError::SpillCorrupt(format!(
                        ".snap bucket {} decoded {} rows, expected {}",
                        self.bucket, self.decoded_rows, self.expected_rows
                    )));
                }
                return Ok(None);
            }

            let magic = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
            if magic != SPILL_FRAME_MAGIC {
                return Err(LakeDiffError::SpillCorrupt(format!(
                    "invalid spill frame magic 0x{magic:08X} in bucket {}",
                    self.bucket
                )));
            }
            let expected_crc = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
            let payload_len =
                u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;

            if payload_len > MAX_FRAME_PAYLOAD_BYTES {
                return Err(LakeDiffError::SpillCorrupt(format!(
                    "spill frame payload length {payload_len} exceeds max in bucket {}",
                    self.bucket
                )));
            }
            if !payload_len.is_multiple_of(SnapRecord::BYTE_LEN) {
                return Err(LakeDiffError::SpillCorrupt(format!(
                    ".snap frame payload length {payload_len} is not a multiple of {} in bucket {}",
                    SnapRecord::BYTE_LEN,
                    self.bucket
                )));
            }

            self.frame_buf.resize(payload_len, 0);
            reader.read_exact(&mut self.frame_buf).map_err(|err| {
                LakeDiffError::SpillCorrupt(format!(
                    "truncated .snap payload in bucket {}: {err}",
                    self.bucket
                ))
            })?;

            let actual_crc = crc32fast::hash(&self.frame_buf);
            if actual_crc != expected_crc {
                return Err(LakeDiffError::SpillCorrupt(format!(
                    "CRC32 mismatch in .snap bucket {}: expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}",
                    self.bucket
                )));
            }
            self.cursor = 0;
        }
    }
}

impl Iterator for SnapBucketIter {
    type Item = Result<SnapRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        match self.next_record_inner() {
            Ok(Some(rec)) => Some(Ok(rec)),
            Ok(None) => {
                self.finished = true;
                None
            }
            Err(err) => {
                self.finished = true;
                Some(Err(err))
            }
        }
    }
}

impl std::iter::FusedIterator for SnapBucketIter {}

impl SnapReader {
    /// Opens and strictly validates a `.snap` header and 256-bucket directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_variant(path, false)
    }

    /// Opens and strictly validates a `.snap` file, requiring `SNAP_VERSION_VARIANT` (2) when
    /// `has_variant` is `true` and `SNAP_VERSION` (1) otherwise.
    pub fn open_with_variant(path: impl AsRef<Path>, has_variant: bool) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let mut file = File::open(&path_buf)?;
        let file_len = file.metadata()?.len();
        if file_len < SNAP_DATA_OFFSET {
            return Err(LakeDiffError::SpillCorrupt(format!(
                ".snap file truncated: {file_len} bytes < minimum {SNAP_DATA_OFFSET} bytes"
            )));
        }

        let mut header_buf = [0u8; SNAP_HEADER_BYTES];
        file.read_exact(&mut header_buf).map_err(|err| {
            LakeDiffError::SpillCorrupt(format!("failed to read .snap header: {err}"))
        })?;
        let expected_version = if has_variant {
            SNAP_VERSION_VARIANT
        } else {
            SNAP_VERSION
        };
        let header = SnapHeader::decode_for_version(&header_buf, expected_version)?;

        let mut dir_buf = vec![0u8; SNAP_DIR_BYTES];
        file.read_exact(&mut dir_buf).map_err(|err| {
            LakeDiffError::SpillCorrupt(format!("failed to read .snap directory: {err}"))
        })?;

        let mut directory = Vec::with_capacity(NUM_BUCKETS);
        for chunk in dir_buf.as_chunks::<16>().0 {
            let byte_offset = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let row_count = u64::from_le_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                chunk[15],
            ]);
            directory.push(SnapBucketMeta {
                byte_offset,
                row_count,
            });
        }

        if directory[0].byte_offset != SNAP_DATA_OFFSET {
            return Err(LakeDiffError::SpillCorrupt(format!(
                ".snap directory[0] byte_offset {} != {SNAP_DATA_OFFSET}",
                directory[0].byte_offset
            )));
        }

        let mut row_sum: u64 = 0;
        for bucket in 0..NUM_BUCKETS {
            let start = directory[bucket].byte_offset;
            let end = if bucket + 1 < NUM_BUCKETS {
                directory[bucket + 1].byte_offset
            } else {
                file_len
            };
            if start < SNAP_DATA_OFFSET || end < start || end > file_len {
                return Err(LakeDiffError::SpillCorrupt(format!(
                    ".snap directory bounds invalid at bucket {bucket}: start={start}, end={end}, file_len={file_len}"
                )));
            }
            let span = end - start;
            let rows = directory[bucket].row_count;
            if rows == 0 && span != 0 {
                return Err(LakeDiffError::SpillCorrupt(format!(
                    ".snap empty bucket {bucket} has non-zero byte span {span}"
                )));
            }
            if rows > 0 && span == 0 {
                return Err(LakeDiffError::SpillCorrupt(format!(
                    ".snap non-empty bucket {bucket} ({rows} rows) has zero byte span"
                )));
            }
            row_sum = row_sum.checked_add(rows).ok_or_else(|| {
                LakeDiffError::SpillCorrupt(".snap directory row_count sum overflow".to_owned())
            })?;
        }

        if row_sum != header.row_count {
            return Err(LakeDiffError::SpillCorrupt(format!(
                ".snap header row_count {} != directory sum {row_sum}",
                header.row_count
            )));
        }

        Ok(Self {
            path: path_buf,
            file_len,
            header,
            directory,
        })
    }

    /// Returns the validated [`SnapHeader`].
    #[must_use]
    pub const fn header(&self) -> &SnapHeader {
        &self.header
    }

    /// Returns the directory metadata for `bucket` (`0..256`).
    pub fn bucket_meta(&self, bucket: usize) -> Result<SnapBucketMeta> {
        if bucket >= NUM_BUCKETS {
            return Err(LakeDiffError::SpillCorrupt(format!(
                ".snap bucket index {bucket} out of range 0..{NUM_BUCKETS}"
            )));
        }
        Ok(self.directory[bucket])
    }

    /// Streams validated, sorted [`SnapRecord`]s from `bucket` one frame at a time in O(1) RAM.
    pub fn iter_bucket(&self, bucket: usize) -> Result<SnapBucketIter> {
        if bucket >= NUM_BUCKETS {
            return Err(LakeDiffError::SpillCorrupt(format!(
                ".snap bucket index {bucket} out of range 0..{NUM_BUCKETS}"
            )));
        }
        let meta = self.directory[bucket];
        if meta.row_count == 0 {
            return Ok(SnapBucketIter {
                bucket,
                expected_rows: 0,
                decoded_rows: 0,
                prev_pk_hash: None,
                reader: None,
                frame_buf: Vec::new(),
                cursor: 0,
                finished: true,
            });
        }

        let start = meta.byte_offset;
        let end = if bucket + 1 < NUM_BUCKETS {
            self.directory[bucket + 1].byte_offset
        } else {
            self.file_len
        };
        let span = end - start;

        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(start))?;
        let reader = BufReader::new(file.take(span));

        Ok(SnapBucketIter {
            bucket,
            expected_rows: meta.row_count,
            decoded_rows: 0,
            prev_pk_hash: None,
            reader: Some(reader),
            frame_buf: Vec::new(),
            cursor: 0,
            finished: false,
        })
    }

    /// Reads and validates all [`SnapRecord`]s in `bucket`.
    pub fn read_bucket(&self, bucket: usize) -> Result<Vec<SnapRecord>> {
        let mut out = Vec::new();
        self.read_bucket_into(bucket, &mut out)?;
        Ok(out)
    }

    /// Reads and appends all [`SnapRecord`]s in `bucket` into `out` (reusing allocation).
    pub fn read_bucket_into(&self, bucket: usize, out: &mut Vec<SnapRecord>) -> Result<()> {
        let meta = self.bucket_meta(bucket)?;
        if meta.row_count == 0 {
            return Ok(());
        }
        out.reserve(usize::try_from(meta.row_count).unwrap_or(0));
        for item in self.iter_bucket(bucket)? {
            out.push(item?);
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn snap_layout_64b_header_4096b_dir_empty_and_multi_frame() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Empty 0-row snapshot -> exact 4160 bytes (64B header + 4096B directory)
        let empty_path = dir.path().join("empty.snap");
        let w_empty = SnapWriter::new(&empty_path, 0x1111, 0x2222, None).unwrap();
        let h_empty = w_empty.finish().unwrap();
        assert_eq!(h_empty.row_count, 0);
        assert_eq!(h_empty.schema_fingerprint, 0x1111);
        assert_eq!(h_empty.key_fingerprint, 0x2222);
        assert_eq!(std::fs::metadata(&empty_path).unwrap().len(), 4160);

        let r_empty = SnapReader::open(&empty_path).unwrap();
        assert_eq!(r_empty.header(), &h_empty);
        for b in 0..NUM_BUCKETS {
            assert_eq!(
                r_empty.bucket_meta(b).unwrap(),
                SnapBucketMeta {
                    byte_offset: SNAP_DATA_OFFSET,
                    row_count: 0,
                }
            );
            assert!(r_empty.read_bucket(b).unwrap().is_empty());
        }

        // 2. Multi-frame (>16 KiB in single bucket) + sparse buckets + 1 MiB budget
        let multi_path = dir.path().join("multi.snap");
        let budget = Arc::new(MemoryBudget::new(1024 * 1024));
        let w = SnapWriter::new(&multi_path, 0xABCD, 0xEF01, Some(Arc::clone(&budget))).unwrap();

        let mut expected_b3 = Vec::new();
        let mut expected_b200 = Vec::new();
        {
            let mut batcher = w.local_batcher();
            // > 16 KiB raw in bucket 3 (> 700 * 24 B) -> multiple LKSP frames
            for i in 0..1000u64 {
                let rec = SnapRecord {
                    pk_hash: (3u128 << 120) | u128::from(i),
                    val_hash: i.wrapping_mul(31),
                };
                batcher.push(rec).unwrap();
                expected_b3.push(rec);
            }
            let rec200 = SnapRecord {
                pk_hash: (200u128 << 120) | 77,
                val_hash: 999,
            };
            batcher.push(rec200).unwrap();
            expected_b200.push(rec200);
            batcher.flush().unwrap();
        }
        let header = w.finish().unwrap();
        assert_eq!(budget.state_used(), 0);
        assert_eq!(header.row_count, 1001);

        let reader = SnapReader::open(&multi_path).unwrap();
        assert_eq!(reader.header(), &header);
        assert_eq!(reader.bucket_meta(3).unwrap().row_count, 1000);
        assert_eq!(reader.bucket_meta(200).unwrap().row_count, 1);

        let mut buf = Vec::new();
        reader.read_bucket_into(3, &mut buf).unwrap();
        assert_eq!(buf, expected_b3);
        buf.clear();
        reader.read_bucket_into(200, &mut buf).unwrap();
        assert_eq!(buf, expected_b200);
        buf.clear();
        reader.read_bucket_into(0, &mut buf).unwrap();
        assert!(buf.is_empty());

        // 3. Drop-before-finish leaves no partial .snap file and releases budget
        let aborted_path = dir.path().join("aborted.snap");
        let w_abort = SnapWriter::new(&aborted_path, 1, 2, Some(Arc::clone(&budget))).unwrap();
        w_abort
            .write_record(SnapRecord {
                pk_hash: 1,
                val_hash: 2,
            })
            .unwrap();
        drop(w_abort);
        assert!(!aborted_path.exists());
        assert_eq!(budget.state_used(), 0);
    }

    #[test]
    fn snap_corruption_matrix() {
        let dir = tempfile::tempdir().unwrap();
        let snap_path = dir.path().join("base.snap");
        let w = SnapWriter::new(&snap_path, 0xCAFE, 0xBEEF, None).unwrap();
        w.write_record(SnapRecord {
            pk_hash: (1u128 << 120) | 10,
            val_hash: 100,
        })
        .unwrap();
        w.write_record(SnapRecord {
            pk_hash: (2u128 << 120) | 20,
            val_hash: 200,
        })
        .unwrap();
        w.finish().unwrap();
        let valid = std::fs::read(&snap_path).unwrap();

        let corrupt_path = dir.path().join("corrupt.snap");

        // 1. Truncated file (< 4160 B)
        std::fs::write(&corrupt_path, &valid[..4000]).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 2. Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        std::fs::write(&corrupt_path, &bad_magic).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 3. Unsupported version (2) with valid CRC
        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        let crc = crc32fast::hash(&bad_ver[..60]);
        bad_ver[60..64].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(&corrupt_path, &bad_ver).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::UnsupportedSnapVersion {
                found: 2,
                expected: 1,
                crc_note: "",
            }
        ));

        // 3b. Unsupported version (0) with valid CRC
        let mut bad_ver0 = valid.clone();
        bad_ver0[8..12].copy_from_slice(&0u32.to_le_bytes());
        let crc = crc32fast::hash(&bad_ver0[..60]);
        bad_ver0[60..64].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(&corrupt_path, &bad_ver0).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::UnsupportedSnapVersion {
                found: 0,
                expected: 1,
                crc_note: "",
            }
        ));

        // 3c. Unsupported version (2) with stale/invalid CRC
        let mut bad_ver_stale_crc = valid.clone();
        bad_ver_stale_crc[8..12].copy_from_slice(&2u32.to_le_bytes());
        std::fs::write(&corrupt_path, &bad_ver_stale_crc).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::UnsupportedSnapVersion {
                found: 2,
                expected: 1,
                crc_note: " (header CRC unverifiable)",
            }
        ));

        // 4. Unsupported flags
        let mut bad_flags = valid.clone();
        bad_flags[12..16].copy_from_slice(&1u32.to_le_bytes());
        let crc = crc32fast::hash(&bad_flags[..60]);
        bad_flags[60..64].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(&corrupt_path, &bad_flags).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 5. Header CRC flip
        let mut bad_hcrc = valid.clone();
        bad_hcrc[20] ^= 0x01;
        std::fs::write(&corrupt_path, &bad_hcrc).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 6. Header row_count != sum(dir.row_count)
        let mut bad_rc = valid.clone();
        bad_rc[16..24].copy_from_slice(&999u64.to_le_bytes());
        let crc = crc32fast::hash(&bad_rc[..60]);
        bad_rc[60..64].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(&corrupt_path, &bad_rc).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 7. Bad dir[0].byte_offset (!= 4160)
        let mut bad_dir0 = valid.clone();
        bad_dir0[64..72].copy_from_slice(&4161u64.to_le_bytes());
        std::fs::write(&corrupt_path, &bad_dir0).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 8. Non-monotonic directory offset
        let mut bad_mono = valid.clone();
        let dir2_off = 64 + 2 * 16;
        bad_mono[dir2_off..dir2_off + 8].copy_from_slice(&4160u64.to_le_bytes());
        std::fs::write(&corrupt_path, &bad_mono).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 9. Empty bucket with non-zero byte span
        let mut bad_empty_span = valid.clone();
        let dir0_off = 64;
        let dir1_off = 64 + 16;
        bad_empty_span[dir1_off..dir1_off + 8].copy_from_slice(&4161u64.to_le_bytes());
        let _ = dir0_off;
        std::fs::write(&corrupt_path, &bad_empty_span).unwrap();
        assert!(matches!(
            SnapReader::open(&corrupt_path).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 10. Swapped bucket 1 and bucket 2 frame payloads (wrong l1_bucket on read)
        let mut swapped = valid.clone();
        let d1_start = u64::from_le_bytes(valid[64 + 16..64 + 24].try_into().unwrap()) as usize;
        let d2_start = u64::from_le_bytes(valid[64 + 32..64 + 40].try_into().unwrap()) as usize;
        let d3_start = u64::from_le_bytes(valid[64 + 48..64 + 56].try_into().unwrap()) as usize;
        let b1_slice = valid[d1_start..d2_start].to_vec();
        let b2_slice = valid[d2_start..d3_start].to_vec();
        swapped[d1_start..d1_start + b2_slice.len()].copy_from_slice(&b2_slice);
        swapped[d1_start + b2_slice.len()..d3_start].copy_from_slice(&b1_slice);
        let new_d2_start = (d1_start + b2_slice.len()) as u64;
        swapped[64 + 32..64 + 40].copy_from_slice(&new_d2_start.to_le_bytes());
        std::fs::write(&corrupt_path, &swapped).unwrap();
        let swapped_reader = SnapReader::open(&corrupt_path).unwrap();
        assert!(matches!(
            swapped_reader.read_bucket(1).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 11. Corrupted payload byte inside bucket 1 (CRC32 mismatch)
        let mut bad_payload = valid.clone();
        bad_payload[d2_start - 1] ^= 0xFF;
        std::fs::write(&corrupt_path, &bad_payload).unwrap();
        let bad_payload_reader = SnapReader::open(&corrupt_path).unwrap();
        assert!(matches!(
            bad_payload_reader.read_bucket(1).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 12. Out-of-range bucket index
        assert!(matches!(
            bad_payload_reader.bucket_meta(256).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));
        assert!(matches!(
            bad_payload_reader.read_bucket(256).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));
        assert!(matches!(
            bad_payload_reader.iter_bucket(256).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 13. Unsorted pk_hash inside a valid CRC32 + valid magic frame
        let two_path = dir.path().join("two.snap");
        let w2 = SnapWriter::new(&two_path, 0xCAFE, 0xBEEF, None).unwrap();
        let rec_hi = SnapRecord {
            pk_hash: (1u128 << 120) | 20,
            val_hash: 2,
        };
        let rec_lo = SnapRecord {
            pk_hash: (1u128 << 120) | 10,
            val_hash: 1,
        };
        w2.write_record(rec_lo).unwrap();
        w2.write_record(rec_hi).unwrap();
        w2.finish().unwrap();

        let mut unsorted_bytes = std::fs::read(&two_path).unwrap();
        let b1_off =
            u64::from_le_bytes(unsorted_bytes[64 + 16..64 + 24].try_into().unwrap()) as usize;
        let b2_off =
            u64::from_le_bytes(unsorted_bytes[64 + 32..64 + 40].try_into().unwrap()) as usize;
        // Overwrite bucket 1 frame payload with [rec_hi, rec_lo] (descending!) and recompute CRC32.
        let mut raw_desc = Vec::with_capacity(48);
        raw_desc.extend_from_slice(&rec_hi.to_le_bytes());
        raw_desc.extend_from_slice(&rec_lo.to_le_bytes());
        assert_eq!(b2_off - b1_off, 12 + 48);
        unsorted_bytes[b1_off + 12..b2_off].copy_from_slice(&raw_desc);
        let new_crc = crc32fast::hash(&raw_desc);
        unsorted_bytes[b1_off + 4..b1_off + 8].copy_from_slice(&new_crc.to_le_bytes());
        std::fs::write(&corrupt_path, &unsorted_bytes).unwrap();
        let unsorted_reader = SnapReader::open(&corrupt_path).unwrap();
        assert!(matches!(
            unsorted_reader.read_bucket(1).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));
        let iter_res: Result<Vec<SnapRecord>> = unsorted_reader.iter_bucket(1).unwrap().collect();
        assert!(matches!(
            iter_res.unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 14. Frame payload length not a multiple of 24 (e.g. 25 bytes) with valid magic & CRC32
        let mut bad_mod = valid[..4160].to_vec();
        let bad_payload = [9u8; 25];
        bad_mod.extend_from_slice(&SPILL_FRAME_MAGIC.to_le_bytes());
        bad_mod.extend_from_slice(&crc32fast::hash(&bad_payload).to_le_bytes());
        bad_mod.extend_from_slice(&(bad_payload.len() as u32).to_le_bytes());
        bad_mod.extend_from_slice(&bad_payload);
        // Set header row_count = 1 (only bucket 1 has 1 row), clear bucket 2 row_count, and update directory
        bad_mod[16..24].copy_from_slice(&1u64.to_le_bytes());
        let hdr_crc = crc32fast::hash(&bad_mod[..60]);
        bad_mod[60..64].copy_from_slice(&hdr_crc.to_le_bytes());
        let b2_rc_off = 64 + 2 * 16 + 8;
        bad_mod[b2_rc_off..b2_rc_off + 8].copy_from_slice(&0u64.to_le_bytes());
        let end_off = (bad_mod.len() as u64).to_le_bytes();
        for b in 2..NUM_BUCKETS {
            let off = 64 + b * 16;
            bad_mod[off..off + 8].copy_from_slice(&end_off);
        }
        std::fs::write(&corrupt_path, &bad_mod).unwrap();
        let bad_mod_reader = SnapReader::open(&corrupt_path).unwrap();
        assert!(matches!(
            bad_mod_reader.read_bucket(1).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));
    }

    #[test]
    fn snap_unsorted_input_yields_sorted_output_and_streaming_iter() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("unsorted.snap");
        let w = SnapWriter::new(&path, 0x1, 0x2, None).unwrap();

        let mut expected = Vec::new();
        // Write 1500 records into bucket 7 in descending order with duplicates
        for i in (0..1500u64).rev() {
            let rec = SnapRecord {
                pk_hash: (7u128 << 120) | u128::from(i / 3),
                val_hash: i,
            };
            w.write_record(rec).unwrap();
            expected.push(rec);
        }
        w.finish().unwrap();

        let reader = SnapReader::open(&path).unwrap();
        let streamed: Vec<SnapRecord> = reader
            .iter_bucket(7)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let read = reader.read_bucket(7).unwrap();
        assert_eq!(streamed, read);
        assert_eq!(streamed.len(), 1500);
        assert!(streamed.windows(2).all(|w| w[0].pk_hash <= w[1].pk_hash));

        let mut streamed_norm: Vec<(u128, u64)> =
            streamed.iter().map(|r| (r.pk_hash, r.val_hash)).collect();
        let mut expected_norm: Vec<(u128, u64)> =
            expected.iter().map(|r| (r.pk_hash, r.val_hash)).collect();
        streamed_norm.sort_unstable();
        expected_norm.sort_unstable();
        assert_eq!(streamed_norm, expected_norm);
        assert!(reader.iter_bucket(0).unwrap().next().is_none());
    }

    proptest! {
        #[test]
        fn prop_snap_round_trip(
            items in prop::collection::vec((any::<u128>(), any::<u64>()), 0..3000),
            use_1mib in any::<bool>(),
        ) {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("prop.snap");
            let budget = if use_1mib {
                Some(Arc::new(MemoryBudget::new(1024 * 1024)))
            } else {
                None
            };
            let writer = SnapWriter::new(&path, 0x1234, 0x5678, budget.clone()).unwrap();
            let mut expected: Vec<Vec<SnapRecord>> = vec![Vec::new(); NUM_BUCKETS];
            {
                let mut batcher = writer.local_batcher();
                for &(pk_hash, val_hash) in &items {
                    let rec = SnapRecord { pk_hash, val_hash };
                    batcher.push(rec).unwrap();
                    expected[rec.bucket()].push(rec);
                }
                batcher.flush().unwrap();
            }
            let header = writer.finish().unwrap();
            if let Some(b) = &budget {
                prop_assert_eq!(b.state_used(), 0);
            }
            prop_assert_eq!(header.row_count, items.len() as u64);

            let reader = SnapReader::open(&path).unwrap();
            prop_assert_eq!(reader.header(), &header);
            for (bucket, exp) in expected.iter().enumerate() {
                let actual = reader.read_bucket(bucket).unwrap();
                let streamed = reader
                    .iter_bucket(bucket)
                    .unwrap()
                    .collect::<Result<Vec<_>>>()
                    .unwrap();
                prop_assert_eq!(&streamed, &actual);
                prop_assert!(actual.windows(2).all(|w| w[0].pk_hash <= w[1].pk_hash));
                let mut actual_norm: Vec<(u128, u64)> =
                    actual.iter().map(|r| (r.pk_hash, r.val_hash)).collect();
                let mut exp_norm: Vec<(u128, u64)> =
                    exp.iter().map(|r| (r.pk_hash, r.val_hash)).collect();
                actual_norm.sort_unstable();
                exp_norm.sort_unstable();
                prop_assert_eq!(actual_norm, exp_norm);
            }
        }
    }

    #[test]
    fn snap_v2_variant_and_v1_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let v1_path = dir.path().join("v1.snap");
        let v2_path = dir.path().join("v2.snap");

        let w1 = SnapWriter::new(&v1_path, 0x1111, 0x2222, None).unwrap();
        w1.write_record(SnapRecord {
            pk_hash: 10,
            val_hash: 20,
        })
        .unwrap();
        let h1 = w1.finish().unwrap();
        assert_eq!(h1.version, SNAP_VERSION);

        assert!(matches!(
            SnapReader::open_with_variant(&v1_path, true).unwrap_err(),
            LakeDiffError::UnsupportedSnapVersion {
                found: 1,
                expected: 2,
                ..
            }
        ));

        let w2 = SnapWriter::new(&v2_path, 0x1111, 0x2222, None)
            .unwrap()
            .with_variant(true);
        w2.write_record(SnapRecord {
            pk_hash: 10,
            val_hash: 20,
        })
        .unwrap();
        let h2 = w2.finish().unwrap();
        assert_eq!(h2.version, SNAP_VERSION_VARIANT);

        let r2 = SnapReader::open_with_variant(&v2_path, true).unwrap();
        assert_eq!(r2.header().version, SNAP_VERSION_VARIANT);
        assert_eq!(
            r2.read_bucket(
                SnapRecord {
                    pk_hash: 10,
                    val_hash: 20
                }
                .bucket()
            )
            .unwrap(),
            vec![SnapRecord {
                pk_hash: 10,
                val_hash: 20
            }]
        );
    }
}
