use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::budget::MemoryBudget;
use crate::error::{LakeDiffError, Result};

/// Number of hash-partitioned spill buckets.
pub const NUM_BUCKETS: usize = 256;
/// Shared per-bucket write buffer size (64 KiB).
pub const BUCKET_BUFFER_BYTES: usize = 64 * 1024;
/// Thread-local per-bucket staging capacity (4 KiB).
pub const LOCAL_STAGING_BYTES: usize = 4 * 1024;
/// Frame magic header (`"LKSP"`).
pub const SPILL_FRAME_MAGIC: u32 = 0x4C4B_5350;
/// Bit flag (`0x8000_0000`) tagging synthetic inlined DuckLake row locations in [`RowLoc::file_idx`].
pub const INLINED_FILE_IDX_BIT: u32 = 1 << 31;
/// Maximum allowed raw frame payload (64 MiB sanity cap against corrupt headers).
pub(crate) const MAX_FRAME_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Maps each row in a scanned batch to its 0-based physical file row ordinal
/// (or synthetic inlined-table ordinal).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowOffsetOrigin {
    /// Rows occupy contiguous offsets `[start, start + batch.num_rows())`.
    Contiguous(u32),
    /// Explicit per-row offsets (`len == batch.num_rows()`).
    Explicit(Vec<u32>),
}

impl RowOffsetOrigin {
    /// Return the 0-based row offset for `row_idx` inside the batch.
    #[must_use]
    #[inline]
    pub fn row_offset(&self, row_idx: usize) -> u32 {
        match self {
            Self::Contiguous(start) => {
                start.saturating_add(u32::try_from(row_idx).unwrap_or(u32::MAX))
            }
            Self::Explicit(offsets) => offsets.get(row_idx).copied().unwrap_or(0),
        }
    }
}

/// Physical file and row location for Phase-2 bounded hydration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RowLoc {
    pub file_idx: u32,
    pub row_offset: u32,
}

impl RowLoc {
    /// Pack a 63-bit DuckLake inlined `row_id` across `(file_idx, row_offset)` with
    /// [`INLINED_FILE_IDX_BIT`] set.
    ///
    /// Returns `None` if `row_id >= (1u64 << 63)`.
    #[must_use]
    #[inline]
    pub const fn from_inlined_row_id(row_id: u64) -> Option<Self> {
        if row_id >= (1_u64 << 63) {
            None
        } else {
            Some(Self {
                file_idx: INLINED_FILE_IDX_BIT | ((row_id >> 32) as u32),
                row_offset: (row_id & 0xFFFF_FFFF) as u32,
            })
        }
    }

    /// Return `true` if this location refers to a catalog-inlined DuckLake row.
    #[must_use]
    #[inline]
    pub const fn is_inlined(self) -> bool {
        (self.file_idx & INLINED_FILE_IDX_BIT) != 0
    }

    /// Decode the original 63-bit DuckLake inlined `row_id`, or `None` if not inlined.
    #[must_use]
    #[inline]
    pub const fn inlined_row_id(self) -> Option<u64> {
        if self.is_inlined() {
            Some((((self.file_idx & 0x7FFF_FFFF) as u64) << 32) | (self.row_offset as u64))
        } else {
            None
        }
    }
}

/// Number of bytes required for a 1-bit-per-row visited bitset covering `rows` rows.
#[must_use]
#[inline]
pub const fn visited_bitset_bytes(rows: usize) -> usize {
    rows.div_ceil(8)
}

/// Dynamically compute the maximum number of fixed-width records plus their 1-bit-per-row
/// visited bitset that fit within `state_pool_bytes - fixed_overhead`.
#[must_use]
pub fn max_in_mem_rows(
    state_pool_bytes: usize,
    record_bytes: usize,
    fixed_overhead: usize,
) -> usize {
    if record_bytes == 0 {
        return 0;
    }
    let usable = state_pool_bytes.saturating_sub(fixed_overhead);
    let denom = (record_bytes as u128).saturating_mul(8).saturating_add(1);
    let mut rows =
        usize::try_from((usable as u128).saturating_mul(8) / denom).unwrap_or(usize::MAX);
    while rows > 0
        && rows
            .saturating_mul(record_bytes)
            .saturating_add(visited_bitset_bytes(rows))
            > usable
    {
        rows -= 1;
    }
    rows
}

/// Compact 32-byte (half cache-line) in-flight record for Tier 2 PK diffing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InFlightRecord {
    pub pk_hash: u128,
    pub val_hash: u64,
    pub loc: RowLoc,
}

impl InFlightRecord {
    /// Serialized wire size in bytes.
    pub const BYTE_LEN: usize = 32;

    /// Top 8 bits `[120..128)` selecting the 256-way L1 radix spill bucket.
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

    /// Encode this record into a deterministic 32-byte little-endian array.
    #[must_use]
    #[inline]
    pub const fn to_le_bytes(&self) -> [u8; 32] {
        let pk = self.pk_hash.to_le_bytes();
        let val = self.val_hash.to_le_bytes();
        let fidx = self.loc.file_idx.to_le_bytes();
        let roff = self.loc.row_offset.to_le_bytes();
        [
            pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], pk[6], pk[7], pk[8], pk[9], pk[10], pk[11],
            pk[12], pk[13], pk[14], pk[15], val[0], val[1], val[2], val[3], val[4], val[5], val[6],
            val[7], fidx[0], fidx[1], fidx[2], fidx[3], roff[0], roff[1], roff[2], roff[3],
        ]
    }

    /// Decode a deterministic 32-byte little-endian array into an [`InFlightRecord`].
    #[must_use]
    #[inline]
    pub const fn from_le_bytes(bytes: &[u8; 32]) -> Self {
        let pk_hash = u128::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let val_hash = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let file_idx = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let row_offset = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        Self {
            pk_hash,
            val_hash,
            loc: RowLoc {
                file_idx,
                row_offset,
            },
        }
    }
}

/// Fixed-width `N`-byte record suitable for 256-way external radix spill.
pub trait SpillRecord<const N: usize>: Copy + Send + Sync + 'static {
    /// Target L1 partition bucket in `0..256`.
    fn bucket(&self) -> usize;
    /// Sort key used to order records within a spilled run (`pk_hash`).
    fn sort_key(&self) -> u128;
    /// Deterministic little-endian encoding.
    fn to_le_bytes(&self) -> [u8; N];
    /// Deterministic little-endian decoding.
    fn from_le_bytes(bytes: &[u8; N]) -> Self;
}

impl SpillRecord<16> for u128 {
    #[inline]
    fn bucket(&self) -> usize {
        (*self >> 120) as usize
    }

    #[inline]
    fn sort_key(&self) -> u128 {
        *self
    }

    #[inline]
    fn to_le_bytes(&self) -> [u8; 16] {
        u128::to_le_bytes(*self)
    }

    #[inline]
    fn from_le_bytes(bytes: &[u8; 16]) -> Self {
        u128::from_le_bytes(*bytes)
    }
}

impl SpillRecord<32> for InFlightRecord {
    #[inline]
    fn bucket(&self) -> usize {
        self.l1_bucket() as usize
    }

    #[inline]
    fn sort_key(&self) -> u128 {
        self.pk_hash
    }

    #[inline]
    fn to_le_bytes(&self) -> [u8; 32] {
        InFlightRecord::to_le_bytes(self)
    }

    #[inline]
    fn from_le_bytes(bytes: &[u8; 32]) -> Self {
        InFlightRecord::from_le_bytes(bytes)
    }
}

#[derive(Debug)]
pub struct SpillDir {
    path: PathBuf,
    owned: bool,
}

impl SpillDir {
    pub fn create_temp() -> Result<Self> {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("lakediff-spill-{pid}-{seq}"));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path, owned: true })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn borrowed(path: &Path) -> Result<Self> {
        std::fs::create_dir_all(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            owned: false,
        })
    }

    fn bucket_path(&self, bucket: usize) -> PathBuf {
        self.path.join(format!("bucket_{bucket:03}.spill"))
    }
}

impl Drop for SpillDir {
    fn drop(&mut self) {
        if self.owned {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

#[derive(Debug)]
struct BudgetGuard {
    budget: Arc<MemoryBudget>,
    bytes: usize,
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        self.budget.release_state(self.bytes);
    }
}

/// Writes one raw `crc32fast`-framed `LKSP` block and returns total bytes written (`12 + raw_bytes.len()`).
pub(crate) fn write_raw_spill_frame(out: &mut impl Write, raw_bytes: &[u8]) -> Result<u64> {
    if raw_bytes.len() > MAX_FRAME_PAYLOAD_BYTES {
        return Err(LakeDiffError::SpillCorrupt(format!(
            "spill frame payload length {} exceeds max {MAX_FRAME_PAYLOAD_BYTES}",
            raw_bytes.len()
        )));
    }
    let payload_len = u32::try_from(raw_bytes.len()).map_err(|_| {
        LakeDiffError::SpillCorrupt("spill frame payload exceeds u32::MAX".to_owned())
    })?;
    let crc = crc32fast::hash(raw_bytes);

    out.write_all(&SPILL_FRAME_MAGIC.to_le_bytes())?;
    out.write_all(&crc.to_le_bytes())?;
    out.write_all(&payload_len.to_le_bytes())?;
    out.write_all(raw_bytes)?;
    Ok(12 + raw_bytes.len() as u64)
}

#[derive(Debug)]
struct BucketBuffer<const N: usize> {
    path: PathBuf,
    file: Option<File>,
    buf: Vec<[u8; N]>,
    capacity_records: usize,
}

impl<const N: usize> BucketBuffer<N> {
    fn new(path: PathBuf, capacity_bytes: usize) -> Self {
        let capacity_records = (capacity_bytes / N).max(1);
        Self {
            path,
            file: None,
            buf: Vec::with_capacity(capacity_records),
            capacity_records,
        }
    }

    fn push_record(&mut self, record: [u8; N]) -> Result<()> {
        if self.buf.len() >= self.capacity_records {
            self.flush_frame()?;
        }
        self.buf.push(record);
        Ok(())
    }

    fn push_chunks(&mut self, bytes: &[u8]) -> Result<()> {
        for chunk in bytes.chunks_exact(N) {
            let rec: [u8; N] = chunk.try_into().map_err(|_| {
                LakeDiffError::SpillCorrupt("invalid spill record chunk length".to_owned())
            })?;
            self.push_record(rec)?;
        }
        Ok(())
    }

    fn flush_frame(&mut self) -> Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }

        let raw = self.buf.as_flattened();
        if let Some(file) = self.file.as_mut() {
            write_raw_spill_frame(file, raw)?;
        } else {
            match OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)
            {
                Ok(mut file) => {
                    write_raw_spill_frame(&mut file, raw)?;
                    self.file = Some(file);
                }
                Err(err) if err.raw_os_error() == Some(24) => {
                    let mut file = OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&self.path)?;
                    write_raw_spill_frame(&mut file, raw)?;
                }
                Err(err) => return Err(err.into()),
            }
        }
        self.buf.clear();
        Ok(())
    }
}

/// Shared 256-bucket raw `crc32fast`-framed spill writer for fixed-width `N`-byte records.
#[derive(Debug)]
pub struct RecordSpillWriter<const N: usize> {
    dir: Option<SpillDir>,
    buckets: Vec<Mutex<BucketBuffer<N>>>,
    bucket_buffer_bytes: usize,
    local_staging_records: usize,
    _budget_guard: Option<BudgetGuard>,
}

impl<const N: usize> RecordSpillWriter<N> {
    /// Creates a spill writer in a fresh temporary directory removed when the reader is dropped.
    pub fn new_temp(budget: Option<Arc<MemoryBudget>>) -> Result<Self> {
        let dir = SpillDir::create_temp()?;
        Self::from_spill_dir(dir, budget)
    }

    /// Creates a spill writer inside an existing directory (caller retains ownership of `dir`).
    pub fn new_in(dir: &Path, budget: Option<Arc<MemoryBudget>>) -> Result<Self> {
        let spill_dir = SpillDir::borrowed(dir)?;
        Self::from_spill_dir(spill_dir, budget)
    }

    fn from_spill_dir(dir: SpillDir, budget: Option<Arc<MemoryBudget>>) -> Result<Self> {
        const {
            assert!(N > 0, "SpillRecord width N must be greater than zero");
        }

        let min_total = NUM_BUCKETS * N;
        let full_per_bucket = (BUCKET_BUFFER_BYTES / N).max(1) * N;
        let full_total = NUM_BUCKETS * full_per_bucket;

        let (bucket_buffer_bytes, budget_guard) = match budget {
            Some(b) => loop {
                let avail = b.state_limit().saturating_sub(b.state_used());
                if avail < min_total {
                    return Err(LakeDiffError::BudgetExceeded(format!(
                        "cannot reserve minimum {min_total} bytes for spill buffers ({avail} available)"
                    )));
                }
                let target_total = if avail >= 2 * full_total {
                    full_total
                } else {
                    (avail / 2).max(min_total).min(avail).min(full_total)
                };
                let per_bucket = ((target_total / NUM_BUCKETS) / N).max(1) * N;
                let actual_total = NUM_BUCKETS * per_bucket;
                if b.try_reserve_state(actual_total) {
                    break (
                        per_bucket,
                        Some(BudgetGuard {
                            budget: b,
                            bytes: actual_total,
                        }),
                    );
                }
            },
            None => (full_per_bucket, None),
        };

        let staging_target = (bucket_buffer_bytes / 4).max(N).min(LOCAL_STAGING_BYTES);
        let local_staging_records = (staging_target / N).max(1);

        let mut buckets = Vec::with_capacity(NUM_BUCKETS);
        for bucket in 0..NUM_BUCKETS {
            buckets.push(Mutex::new(BucketBuffer::new(
                dir.bucket_path(bucket),
                bucket_buffer_bytes,
            )));
        }

        Ok(Self {
            dir: Some(dir),
            buckets,
            bucket_buffer_bytes,
            local_staging_records,
            _budget_guard: budget_guard,
        })
    }

    /// Returns the configured per-bucket buffer capacity in bytes.
    #[must_use]
    pub const fn bucket_buffer_bytes(&self) -> usize {
        self.bucket_buffer_bytes
    }

    /// Returns the number of records buffered per bucket in each [`RecordSpillLocalBatcher`].
    #[must_use]
    pub const fn local_staging_records(&self) -> usize {
        self.local_staging_records
    }

    /// Writes a single fixed-width record into its target partition bucket.
    pub fn write_record<T: SpillRecord<N>>(&self, record: T) -> Result<()> {
        let bucket = record.bucket();
        let bytes = record.to_le_bytes();
        self.write_raw(bucket, &bytes)
    }

    /// Writes a raw `N`-byte record into `bucket`.
    pub fn write_raw(&self, bucket: usize, bytes: &[u8; N]) -> Result<()> {
        if bucket >= NUM_BUCKETS {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "bucket index {bucket} out of range 0..{NUM_BUCKETS}"
            )));
        }
        let mut guard = self.buckets[bucket]
            .lock()
            .map_err(|_| LakeDiffError::External("spill bucket mutex poisoned".to_owned()))?;
        guard.push_record(*bytes)
    }

    /// Appends a slice of records belonging to `bucket` under a single lock acquisition.
    pub fn write_bucket_slice<T: SpillRecord<N>>(
        &self,
        bucket: usize,
        records: &[T],
    ) -> Result<()> {
        if bucket >= NUM_BUCKETS {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "bucket index {bucket} out of range 0..{NUM_BUCKETS}"
            )));
        }
        if records.is_empty() {
            return Ok(());
        }
        let mut guard = self.buckets[bucket]
            .lock()
            .map_err(|_| LakeDiffError::External("spill bucket mutex poisoned".to_owned()))?;
        for record in records {
            guard.push_record(record.to_le_bytes())?;
        }
        Ok(())
    }

    /// Appends raw pre-serialized `N`-byte records belonging to `bucket` under a single lock.
    pub fn write_bucket_bytes(&self, bucket: usize, raw_bytes: &[u8]) -> Result<()> {
        if bucket >= NUM_BUCKETS {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "bucket index {bucket} out of range 0..{NUM_BUCKETS}"
            )));
        }
        if raw_bytes.len() % N != 0 {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "raw spill slice length {} is not a multiple of record width {N}",
                raw_bytes.len()
            )));
        }
        if raw_bytes.is_empty() {
            return Ok(());
        }
        let mut guard = self.buckets[bucket]
            .lock()
            .map_err(|_| LakeDiffError::External("spill bucket mutex poisoned".to_owned()))?;
        guard.push_chunks(raw_bytes)
    }

    /// Creates a thread-local per-bucket staging wrapper bound to this writer.
    #[must_use]
    pub fn local_batcher(&self) -> RecordSpillLocalBatcher<'_, N> {
        RecordSpillLocalBatcher::new(self)
    }

    /// Flushes all buffered frames and converts this writer into a [`RecordSpillReader`].
    pub fn finish(mut self) -> Result<RecordSpillReader<N>> {
        for bucket_mutex in &self.buckets {
            let mut guard = bucket_mutex
                .lock()
                .map_err(|_| LakeDiffError::External("spill bucket mutex poisoned".to_owned()))?;
            guard.flush_frame()?;
            guard.file = None;
        }
        let dir = self
            .dir
            .take()
            .ok_or_else(|| LakeDiffError::External("spill writer already finished".to_owned()))?;
        Ok(RecordSpillReader { dir })
    }

    /// Unwraps an `Arc<RecordSpillWriter<N>>` and finishes it into a [`RecordSpillReader`].
    pub fn finish_arc(writer: Arc<Self>) -> Result<RecordSpillReader<N>> {
        let inner = Arc::try_unwrap(writer).map_err(|_| {
            LakeDiffError::External("spill writer still has active references".to_owned())
        })?;
        inner.finish()
    }
}

/// Thread-local per-bucket staging wrapper that batches writes to [`RecordSpillWriter`].
#[derive(Debug)]
pub struct RecordSpillLocalBatcher<'a, const N: usize> {
    writer: &'a RecordSpillWriter<N>,
    staging: Vec<Vec<u8>>,
    staging_bytes_limit: usize,
}

impl<'a, const N: usize> RecordSpillLocalBatcher<'a, N> {
    /// Creates a new [`RecordSpillLocalBatcher`] bound to `writer`.
    #[must_use]
    pub fn new(writer: &'a RecordSpillWriter<N>) -> Self {
        Self {
            writer,
            staging: (0..NUM_BUCKETS).map(|_| Vec::new()).collect(),
            staging_bytes_limit: writer.local_staging_records() * N,
        }
    }

    /// Stages a fixed-width record, flushing its bucket staging slice to the shared writer when full.
    pub fn push<T: SpillRecord<N>>(&mut self, record: T) -> Result<()> {
        let bucket = record.bucket();
        let bytes = record.to_le_bytes();
        self.push_raw(bucket, &bytes)
    }

    /// Stages raw `N`-byte record data for `bucket`.
    pub fn push_raw(&mut self, bucket: usize, bytes: &[u8; N]) -> Result<()> {
        if bucket >= NUM_BUCKETS {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "bucket index {bucket} out of range 0..{NUM_BUCKETS}"
            )));
        }
        let buf = &mut self.staging[bucket];
        buf.extend_from_slice(bytes);
        if buf.len() >= self.staging_bytes_limit {
            self.writer.write_bucket_bytes(bucket, buf)?;
            buf.clear();
        }
        Ok(())
    }

    /// Flushes all staged records to the shared [`RecordSpillWriter`].
    pub fn flush(&mut self) -> Result<()> {
        for (bucket, buf) in self.staging.iter_mut().enumerate() {
            if !buf.is_empty() {
                self.writer.write_bucket_bytes(bucket, buf)?;
                buf.clear();
            }
        }
        Ok(())
    }
}

impl<const N: usize> Drop for RecordSpillLocalBatcher<'_, N> {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

/// Reader for 256-bucket raw `crc32fast`-framed sorted-run spill files of fixed-width `N`-byte records.
#[derive(Debug)]
pub struct RecordSpillReader<const N: usize> {
    dir: SpillDir,
}

impl<const N: usize> RecordSpillReader<N> {
    /// Returns the spill directory path.
    #[must_use]
    pub fn dir_path(&self) -> &Path {
        &self.dir.path
    }

    /// Returns the file path for a specific bucket (`0..256`).
    #[must_use]
    pub fn bucket_path(&self, bucket: usize) -> PathBuf {
        self.dir.bucket_path(bucket)
    }

    /// Reads and CRC32-verifies all frames in `bucket`, returning raw `N`-byte arrays.
    pub fn read_bucket_raw(&self, bucket: usize) -> Result<Vec<[u8; N]>> {
        const {
            assert!(N > 0, "SpillRecord width N must be greater than zero");
        }
        if bucket >= NUM_BUCKETS {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "bucket index {bucket} out of range 0..{NUM_BUCKETS}"
            )));
        }
        let path = self.dir.bucket_path(bucket);
        if !path.exists() {
            return Ok(Vec::new());
        }

        let file = File::open(&path)?;
        let mut reader = BufReader::new(file);
        let mut out = Vec::new();
        decode_spill_frames_into::<N, [u8; N], _>(&mut reader, bucket, &mut out, |chunk| {
            Ok(*chunk)
        })?;
        Ok(out)
    }

    /// Reads and CRC32-verifies all frames in `bucket`, decoding into `T`.
    pub fn read_bucket<T: SpillRecord<N>>(&self, bucket: usize) -> Result<Vec<T>> {
        let mut out = Vec::new();
        self.read_bucket_into(bucket, &mut out)?;
        Ok(out)
    }

    /// Reads and appends all records from `bucket` into `out` (reusing existing allocation).
    pub fn read_bucket_into<T: SpillRecord<N>>(
        &self,
        bucket: usize,
        out: &mut Vec<T>,
    ) -> Result<()> {
        const {
            assert!(N > 0, "SpillRecord width N must be greater than zero");
        }
        if bucket >= NUM_BUCKETS {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "bucket index {bucket} out of range 0..{NUM_BUCKETS}"
            )));
        }
        let path = self.dir.bucket_path(bucket);
        if !path.exists() {
            return Ok(());
        }

        let file = File::open(&path)?;
        let mut reader = BufReader::new(file);
        decode_spill_frames_into::<N, T, _>(&mut reader, bucket, out, |c| Ok(T::from_le_bytes(c)))
    }

    /// Reads, CRC32-verifies, and sorts all records in `bucket` strictly in-place by `sort_key`.
    pub fn read_bucket_sorted<T: SpillRecord<N>>(&self, bucket: usize) -> Result<Vec<T>> {
        let mut out = Vec::new();
        self.read_bucket_sorted_into(bucket, &mut out)?;
        Ok(out)
    }

    /// Reads, CRC32-verifies, and appends records from `bucket` into `out`, sorting the newly
    /// appended slice strictly in-place by `sort_key`.
    pub fn read_bucket_sorted_into<T: SpillRecord<N>>(
        &self,
        bucket: usize,
        out: &mut Vec<T>,
    ) -> Result<()> {
        let start = out.len();
        self.read_bucket_into(bucket, out)?;
        out[start..].sort_unstable_by_key(T::sort_key);
        Ok(())
    }

    /// Streams and CRC32-verifies all records in `bucket` one frame at a time without buffering
    /// the entire bucket in memory (`O(frame_size)` RAM, typically `<= 16 KiB`).
    pub fn for_each_bucket_record<T: SpillRecord<N>, F>(
        &self,
        bucket: usize,
        mut visitor: F,
    ) -> Result<()>
    where
        F: FnMut(T) -> Result<()>,
    {
        const {
            assert!(N > 0, "SpillRecord width N must be greater than zero");
        }
        if bucket >= NUM_BUCKETS {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "bucket index {bucket} out of range 0..{NUM_BUCKETS}"
            )));
        }
        let path = self.dir.bucket_path(bucket);
        if !path.exists() {
            return Ok(());
        }

        let file = File::open(&path)?;
        let mut reader = BufReader::new(file);
        decode_spill_frames_stream::<N, _>(&mut reader, bucket, |frame| {
            for chunk in frame.chunks_exact(N) {
                let bytes: [u8; N] = chunk
                    .try_into()
                    .map_err(|_| LakeDiffError::SpillCorrupt("invalid record chunk".to_owned()))?;
                visitor(T::from_le_bytes(&bytes))?;
            }
            Ok(())
        })
    }
}

/// Decodes raw `crc32fast`-framed `LKSP` blocks from `reader`, appending decoded items into `out`.
pub(crate) fn decode_spill_frames_into<const N: usize, T, F>(
    reader: &mut impl Read,
    bucket: usize,
    out: &mut Vec<T>,
    mut decode: F,
) -> Result<()>
where
    F: FnMut(&[u8; N]) -> Result<T>,
{
    decode_spill_frames_stream::<N, _>(reader, bucket, |frame| {
        out.reserve(frame.len() / N);
        for chunk in frame.chunks_exact(N) {
            let bytes: [u8; N] = chunk
                .try_into()
                .map_err(|_| LakeDiffError::SpillCorrupt("invalid record chunk".to_owned()))?;
            out.push(decode(&bytes)?);
        }
        Ok(())
    })
}

fn decode_spill_frames_stream<const N: usize, F>(
    reader: &mut impl Read,
    bucket: usize,
    mut on_frame: F,
) -> Result<()>
where
    F: FnMut(&[u8]) -> Result<()>,
{
    const {
        assert!(N > 0, "SpillRecord width N must be greater than zero");
    }
    let mut header = [0u8; 12];
    let mut raw_buf: Vec<u8> = Vec::new();

    loop {
        if !read_exact_or_eof(reader, &mut header)? {
            break;
        }

        let magic = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        if magic != SPILL_FRAME_MAGIC {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "invalid spill frame magic 0x{magic:08X} in bucket {bucket}"
            )));
        }
        let expected_crc = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let payload_len =
            u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;

        if payload_len > MAX_FRAME_PAYLOAD_BYTES {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "spill frame payload length {payload_len} exceeds max in bucket {bucket}"
            )));
        }
        if payload_len % N != 0 {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "spill frame payload length {payload_len} is not a multiple of {N} in bucket {bucket}"
            )));
        }

        raw_buf.resize(payload_len, 0);
        reader.read_exact(&mut raw_buf).map_err(|err| {
            LakeDiffError::SpillCorrupt(format!(
                "truncated spill payload in bucket {bucket}: {err}"
            ))
        })?;

        let actual_crc = crc32fast::hash(&raw_buf);
        if actual_crc != expected_crc {
            return Err(LakeDiffError::SpillCorrupt(format!(
                "CRC32 mismatch in bucket {bucket}: expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}"
            )));
        }

        on_frame(&raw_buf)?;
    }

    Ok(())
}

/// Shared 256-bucket raw `crc32fast`-framed sorted-run spill writer for `u128` keys.
#[derive(Debug)]
pub struct U128SpillWriter(RecordSpillWriter<16>);

impl U128SpillWriter {
    /// Creates a spill writer in a fresh temporary directory removed when the reader is dropped.
    pub fn new_temp(budget: Option<Arc<MemoryBudget>>) -> Result<Self> {
        Ok(Self(RecordSpillWriter::new_temp(budget)?))
    }

    /// Creates a spill writer inside an existing directory (caller retains ownership of `dir`).
    pub fn new_in(dir: &Path, budget: Option<Arc<MemoryBudget>>) -> Result<Self> {
        Ok(Self(RecordSpillWriter::new_in(dir, budget)?))
    }

    /// Computes the bucket index (`0..256`) from the top 8 bits of a `u128` key.
    #[must_use]
    pub const fn bucket_for(key: u128) -> usize {
        (key >> 120) as usize
    }

    /// Writes a single `u128` key into its target partition bucket.
    pub fn write_key(&self, key: u128) -> Result<()> {
        self.0.write_record(key)
    }

    /// Appends a slice of keys belonging to `bucket` under a single lock acquisition.
    pub fn write_bucket_slice(&self, bucket: usize, keys: &[u128]) -> Result<()> {
        self.0.write_bucket_slice(bucket, keys)
    }

    /// Creates a thread-local per-bucket staging wrapper for this writer.
    #[must_use]
    pub fn local_batcher(&self) -> U128SpillLocalBatcher<'_> {
        U128SpillLocalBatcher::new(self)
    }

    /// Flushes all buffered frames and converts this writer into a `U128SpillReader`.
    pub fn finish(self) -> Result<U128SpillReader> {
        Ok(U128SpillReader(self.0.finish()?))
    }
}

/// Thread-local per-bucket staging wrapper that batches writes to `U128SpillWriter`.
#[derive(Debug)]
pub struct U128SpillLocalBatcher<'a>(RecordSpillLocalBatcher<'a, 16>);

impl<'a> U128SpillLocalBatcher<'a> {
    /// Creates a new `U128SpillLocalBatcher` bound to `writer`.
    #[must_use]
    pub fn new(writer: &'a U128SpillWriter) -> Self {
        Self(writer.0.local_batcher())
    }

    /// Stages a `u128` key, flushing its bucket buffer to the shared writer when full.
    pub fn push(&mut self, key: u128) -> Result<()> {
        self.0.push(key)
    }

    /// Flushes all staged keys to the shared `U128SpillWriter`.
    pub fn flush(&mut self) -> Result<()> {
        self.0.flush()
    }
}

/// Reader for 256-bucket raw `crc32fast`-framed sorted-run spill files.
#[derive(Debug)]
pub struct U128SpillReader(RecordSpillReader<16>);

impl U128SpillReader {
    /// Returns the spill directory path.
    #[must_use]
    pub fn dir_path(&self) -> &Path {
        self.0.dir_path()
    }

    /// Returns the file path for a specific bucket (`0..256`).
    #[must_use]
    pub fn bucket_path(&self, bucket: usize) -> PathBuf {
        self.0.bucket_path(bucket)
    }

    /// Reads and CRC32-verifies all frames in `bucket`, returning all decoded `u128` keys.
    pub fn read_bucket(&self, bucket: usize) -> Result<Vec<u128>> {
        self.0.read_bucket(bucket)
    }

    /// Reads, CRC32-verifies, and sorts all `u128` keys in `bucket` strictly in-place.
    pub fn read_bucket_sorted(&self, bucket: usize) -> Result<Vec<u128>> {
        self.0.read_bucket_sorted(bucket)
    }
}

/// Sequential `crc32fast`-framed temporary spill log auto-deleted on [`Drop`].
#[derive(Debug)]
pub struct SequentialFrameLog {
    dir: SpillDir,
    writer: BufWriter<File>,
}

impl SequentialFrameLog {
    /// Create a temporary sequential spill log file deleted automatically on drop.
    pub fn new_temp() -> Result<Self> {
        let dir = SpillDir::create_temp()?;
        let path = dir.path.join("seq.spill");
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)?;
        Ok(Self {
            dir,
            writer: BufWriter::new(file),
        })
    }

    /// Append one raw `crc32fast`-framed `LKSP` block.
    pub fn append_frame(&mut self, raw_bytes: &[u8]) -> Result<()> {
        if raw_bytes.is_empty() {
            return Ok(());
        }
        write_raw_spill_frame(&mut self.writer, raw_bytes)?;
        Ok(())
    }

    /// Flush buffered writes and convert into a streaming [`SequentialFrameReader`].
    pub fn into_reader(mut self) -> Result<SequentialFrameReader> {
        self.writer.flush()?;
        drop(self.writer);
        let path = self.dir.path.join("seq.spill");
        let file = File::open(&path)?;
        Ok(SequentialFrameReader {
            _dir: self.dir,
            reader: BufReader::new(file),
            frame_buf: Vec::new(),
            frame_offset: 0,
        })
    }
}

/// Streaming reader for [`SequentialFrameLog`] yielding bounded chunks of `N`-byte records.
#[derive(Debug)]
pub struct SequentialFrameReader {
    _dir: SpillDir,
    reader: BufReader<File>,
    frame_buf: Vec<u8>,
    frame_offset: usize,
}

impl SequentialFrameReader {
    /// Read up to `max_records` fixed-width `N`-byte records into `out`, verifying CRC32 per frame.
    ///
    /// Returns `Ok(true)` if `out` is non-empty, or `Ok(false)` at clean EOF.
    pub fn next_chunk<const N: usize>(
        &mut self,
        max_records: usize,
        out: &mut Vec<[u8; N]>,
    ) -> Result<bool> {
        const {
            assert!(N > 0, "record width N must be greater than zero");
        }
        out.clear();
        if max_records == 0 {
            return Ok(false);
        }

        let mut header = [0u8; 12];
        while out.len() < max_records {
            if self.frame_offset >= self.frame_buf.len() {
                if !read_exact_or_eof(&mut self.reader, &mut header)? {
                    break;
                }
                let magic = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
                if magic != SPILL_FRAME_MAGIC {
                    return Err(LakeDiffError::SpillCorrupt(format!(
                        "invalid sequential spill frame magic 0x{magic:08X}"
                    )));
                }
                let expected_crc = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
                let payload_len =
                    u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
                if payload_len > MAX_FRAME_PAYLOAD_BYTES {
                    return Err(LakeDiffError::SpillCorrupt(format!(
                        "sequential spill payload length {payload_len} exceeds max"
                    )));
                }
                if payload_len % N != 0 {
                    return Err(LakeDiffError::SpillCorrupt(format!(
                        "sequential spill payload length {payload_len} is not a multiple of {N}"
                    )));
                }
                self.frame_buf.resize(payload_len, 0);
                self.reader.read_exact(&mut self.frame_buf).map_err(|err| {
                    LakeDiffError::SpillCorrupt(format!(
                        "truncated sequential spill payload: {err}"
                    ))
                })?;
                let actual_crc = crc32fast::hash(&self.frame_buf);
                if actual_crc != expected_crc {
                    return Err(LakeDiffError::SpillCorrupt(format!(
                        "sequential spill CRC32 mismatch: expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}"
                    )));
                }
                self.frame_offset = 0;
            }

            let avail_records = (self.frame_buf.len() - self.frame_offset) / N;
            let take = avail_records.min(max_records - out.len());
            for _ in 0..take {
                let bytes: [u8; N] = self.frame_buf[self.frame_offset..self.frame_offset + N]
                    .try_into()
                    .map_err(|_| {
                        LakeDiffError::SpillCorrupt("invalid sequential spill slice".to_owned())
                    })?;
                out.push(bytes);
                self.frame_offset += N;
            }
        }

        Ok(!out.is_empty())
    }
}

/// Reads exactly `buf.len()` bytes. Returns `Ok(false)` on clean EOF at byte 0,
/// or `Err(SpillCorrupt)` if EOF occurs mid-header.
pub(crate) fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let mut offset = 0;
    while offset < buf.len() {
        match reader.read(&mut buf[offset..])? {
            0 if offset == 0 => return Ok(false),
            0 => {
                return Err(LakeDiffError::SpillCorrupt(
                    "truncated spill frame header".to_owned(),
                ));
            }
            n => offset += n,
        }
    }
    Ok(true)
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn round_trip_256_buckets_with_batcher() {
        let dir = tempfile::tempdir().unwrap();
        let budget = Arc::new(MemoryBudget::new(64 * 1024 * 1024));
        let writer = U128SpillWriter::new_in(dir.path(), Some(Arc::clone(&budget))).unwrap();
        assert_eq!(budget.state_used(), NUM_BUCKETS * BUCKET_BUFFER_BYTES);

        let mut expected: Vec<Vec<u128>> = vec![Vec::new(); NUM_BUCKETS];
        {
            let mut batcher = writer.local_batcher();
            for (bucket, bucket_keys) in expected.iter_mut().enumerate() {
                for j in 0..10u128 {
                    let key = ((bucket as u128) << 120) | (j * 0xDEAD_BEEF_CAFE_BABEu128);
                    batcher.push(key).unwrap();
                    bucket_keys.push(key);
                }
            }
            batcher.flush().unwrap();
        }

        let reader = writer.finish().unwrap();
        assert_eq!(budget.state_used(), 0);

        for (bucket, exp) in expected.iter().enumerate() {
            let actual = reader.read_bucket(bucket).unwrap();
            assert_eq!(&actual, exp);
        }
    }

    #[test]
    fn detects_crc_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let writer = U128SpillWriter::new_in(dir.path(), None).unwrap();
        let key = (42u128 << 120) | 0x1234_5678_9ABC_DEF0;
        writer.write_key(key).unwrap();
        let reader = writer.finish().unwrap();

        let bucket_file = reader.bucket_path(42);
        let mut bytes = std::fs::read(&bucket_file).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&bucket_file, &bytes).unwrap();

        let err = reader.read_bucket(42).unwrap_err();
        assert!(matches!(err, LakeDiffError::SpillCorrupt(_)));
    }

    #[test]
    fn detects_bad_magic() {
        let dir = tempfile::tempdir().unwrap();
        let writer = U128SpillWriter::new_in(dir.path(), None).unwrap();
        writer.write_key(7u128 << 120).unwrap();
        let reader = writer.finish().unwrap();

        let bucket_file = reader.bucket_path(7);
        let mut bytes = std::fs::read(&bucket_file).unwrap();
        bytes[0] ^= 0x01;
        std::fs::write(&bucket_file, &bytes).unwrap();

        let err = reader.read_bucket(7).unwrap_err();
        assert!(matches!(err, LakeDiffError::SpillCorrupt(_)));
    }

    #[test]
    fn inflight_record_32b_le_and_buckets() {
        let rec = InFlightRecord {
            pk_hash: (0xABu128 << 120) | (0xCDu128 << 112) | 0x0123_4567_89AB_CDEF,
            val_hash: 0xDEAD_BEEF_1234_5678,
            loc: RowLoc {
                file_idx: 42,
                row_offset: 987_654,
            },
        };
        assert_eq!(InFlightRecord::BYTE_LEN, 32);
        assert_eq!(rec.l1_bucket(), 0xAB);
        assert_eq!(rec.l2_bucket(), 0xCD);
        assert_eq!(rec.bucket(), 0xAB);

        let bytes = rec.to_le_bytes();
        assert_eq!(&bytes[0..16], &rec.pk_hash.to_le_bytes());
        assert_eq!(&bytes[16..24], &rec.val_hash.to_le_bytes());
        assert_eq!(&bytes[24..28], &rec.loc.file_idx.to_le_bytes());
        assert_eq!(&bytes[28..32], &rec.loc.row_offset.to_le_bytes());

        let decoded = InFlightRecord::from_le_bytes(&bytes);
        assert_eq!(decoded, rec);
    }

    #[test]
    fn record_spill_concurrent_1mib_budget_and_exhaustion() {
        let budget = Arc::new(MemoryBudget::new(1024 * 1024));
        assert_eq!(budget.state_limit(), 640 * 1024);

        let w1 = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&budget))).unwrap();
        assert!(budget.state_used() > 0);
        assert!(budget.state_used() <= 320 * 1024);
        assert!(w1.bucket_buffer_bytes() <= 1280);

        let w2 = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&budget))).unwrap();
        assert!(budget.state_used() <= 480 * 1024);
        assert!(w2.bucket_buffer_bytes() <= 640);

        // Write and round-trip through both concurrent writers under 1 MiB budget.
        let r1 = InFlightRecord {
            pk_hash: (10u128 << 120) | 1,
            val_hash: 111,
            loc: RowLoc {
                file_idx: 0,
                row_offset: 1,
            },
        };
        let r2 = InFlightRecord {
            pk_hash: (20u128 << 120) | 2,
            val_hash: 222,
            loc: RowLoc {
                file_idx: 1,
                row_offset: 2,
            },
        };
        w1.write_record(r1).unwrap();
        w2.write_record(r2).unwrap();

        let rd1 = w1.finish().unwrap();
        let rd2 = w2.finish().unwrap();
        assert_eq!(budget.state_used(), 0);
        assert_eq!(rd1.read_bucket::<InFlightRecord>(10).unwrap(), vec![r1]);
        assert_eq!(rd2.read_bucket::<InFlightRecord>(20).unwrap(), vec![r2]);

        // Dropping an unfinished writer also releases 100% of reserved state.
        let w_drop = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&budget))).unwrap();
        assert!(budget.state_used() > 0);
        drop(w_drop);
        assert_eq!(budget.state_used(), 0);

        // Exhaust remaining state below NUM_BUCKETS * 32 (8192 B) -> BudgetExceeded.
        let hog = budget.state_limit() - (NUM_BUCKETS * 32 - 1);
        assert!(budget.try_reserve_state(hog));
        let err = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&budget))).unwrap_err();
        assert!(matches!(err, LakeDiffError::BudgetExceeded(_)));
        budget.release_state(hog);
        assert_eq!(budget.state_used(), 0);
    }

    #[test]
    fn record_spill_corruption_matrix() {
        let dir = tempfile::tempdir().unwrap();
        let writer = RecordSpillWriter::<32>::new_in(dir.path(), None).unwrap();
        let rec = InFlightRecord {
            pk_hash: (5u128 << 120) | 0x9999,
            val_hash: 42,
            loc: RowLoc {
                file_idx: 3,
                row_offset: 17,
            },
        };
        writer.write_record(rec).unwrap();
        let reader = writer.finish().unwrap();

        let valid = std::fs::read(reader.bucket_path(5)).unwrap();

        // 1. Out-of-range bucket
        assert!(matches!(
            reader.read_bucket::<InFlightRecord>(256).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 2. Truncated header
        std::fs::write(reader.bucket_path(5), &valid[..6]).unwrap();
        assert!(matches!(
            reader.read_bucket::<InFlightRecord>(5).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 3. Truncated payload
        std::fs::write(reader.bucket_path(5), &valid[..valid.len() - 1]).unwrap();
        assert!(matches!(
            reader.read_bucket::<InFlightRecord>(5).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 4. Oversized payload length (> 64 MiB)
        let mut oversized = valid.clone();
        oversized[8..12].copy_from_slice(&(65u32 * 1024 * 1024).to_le_bytes());
        std::fs::write(reader.bucket_path(5), &oversized).unwrap();
        assert!(matches!(
            reader.read_bucket::<InFlightRecord>(5).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 5. CRC32 mismatch on raw payload
        let mut bad_crc = valid.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xFF;
        std::fs::write(reader.bucket_path(5), &bad_crc).unwrap();
        assert!(matches!(
            reader.read_bucket::<InFlightRecord>(5).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));

        // 6. Raw payload length not a multiple of 32 (e.g. 17 bytes) with valid magic & CRC32
        let bad_len_payload = [7u8; 17];
        let mut bad_len_frame = Vec::new();
        bad_len_frame.extend_from_slice(&SPILL_FRAME_MAGIC.to_le_bytes());
        bad_len_frame.extend_from_slice(&crc32fast::hash(&bad_len_payload).to_le_bytes());
        bad_len_frame.extend_from_slice(&(bad_len_payload.len() as u32).to_le_bytes());
        bad_len_frame.extend_from_slice(&bad_len_payload);
        std::fs::write(reader.bucket_path(5), &bad_len_frame).unwrap();
        assert!(matches!(
            reader.read_bucket::<InFlightRecord>(5).unwrap_err(),
            LakeDiffError::SpillCorrupt(_)
        ));
    }

    #[test]
    fn row_loc_63bit_inlined_round_trip() {
        for rid in [0_u64, 1, 42, (1_u64 << 33) + 42, (1_u64 << 63) - 1] {
            let loc = RowLoc::from_inlined_row_id(rid).expect("valid 63-bit row_id");
            assert!(loc.is_inlined());
            assert_ne!(loc.file_idx & INLINED_FILE_IDX_BIT, 0);
            assert_eq!(loc.inlined_row_id(), Some(rid));
        }

        assert_eq!(RowLoc::from_inlined_row_id(1_u64 << 63), None);
        assert_eq!(RowLoc::from_inlined_row_id(u64::MAX), None);

        let regular = RowLoc {
            file_idx: 42,
            row_offset: 987_654,
        };
        assert!(!regular.is_inlined());
        assert_eq!(regular.inlined_row_id(), None);
    }

    #[test]
    fn max_in_mem_rows_fits_memory_budget() {
        assert_eq!(std::mem::size_of::<InFlightRecord>(), 32);

        for total_mb in [1usize, 4, 32, 128, 512] {
            let budget = MemoryBudget::new(total_mb * 1024 * 1024);
            for overhead in [0usize, 4096, 64 * 1024] {
                let rows = max_in_mem_rows(
                    budget.state_limit(),
                    std::mem::size_of::<InFlightRecord>(),
                    overhead,
                );
                let total_bytes = rows * std::mem::size_of::<InFlightRecord>()
                    + visited_bitset_bytes(rows)
                    + overhead;
                assert!(
                    total_bytes <= budget.state_limit(),
                    "rows={rows} total={total_bytes} > state_limit={}",
                    budget.state_limit()
                );
                let next_rows = rows + 1;
                let next_bytes = next_rows * std::mem::size_of::<InFlightRecord>()
                    + visited_bitset_bytes(next_rows)
                    + overhead;
                assert!(next_bytes > budget.state_limit());
            }
        }

        assert_eq!(max_in_mem_rows(1024, 0, 0), 0);
        assert_eq!(max_in_mem_rows(100, 32, 200), 0);
    }

    #[test]
    fn sorted_runs_across_multiple_frames_and_readers() {
        let budget = Arc::new(MemoryBudget::new(1024 * 1024));
        let writer = RecordSpillWriter::<32>::new_temp(Some(Arc::clone(&budget))).unwrap();

        // Write >1 frame worth of descending keys into bucket 9
        let mut expected = Vec::new();
        for i in (0..500u64).rev() {
            let rec = InFlightRecord {
                pk_hash: (9u128 << 120) | u128::from(i / 2),
                val_hash: i,
                loc: RowLoc {
                    file_idx: 1,
                    row_offset: i as u32,
                },
            };
            writer.write_record(rec).unwrap();
            expected.push(rec);
        }
        let reader = writer.finish().unwrap();

        // Each raw frame on disk is individually sorted, and read_bucket_sorted merges across frames.
        let sorted = reader.read_bucket_sorted::<InFlightRecord>(9).unwrap();
        assert_eq!(sorted.len(), expected.len());
        assert!(sorted.windows(2).all(|w| w[0].pk_hash <= w[1].pk_hash));

        expected.sort_unstable_by_key(|r| r.pk_hash);
        let mut actual_keys: Vec<(u128, u64)> =
            sorted.iter().map(|r| (r.pk_hash, r.val_hash)).collect();
        let mut expected_keys: Vec<(u128, u64)> =
            expected.iter().map(|r| (r.pk_hash, r.val_hash)).collect();
        actual_keys.sort_unstable();
        expected_keys.sort_unstable();
        assert_eq!(actual_keys, expected_keys);

        let u_writer = U128SpillWriter::new_temp(None).unwrap();
        for i in (0..100u128).rev() {
            u_writer.write_key((5u128 << 120) | i).unwrap();
        }
        let u_reader = u_writer.finish().unwrap();
        let u_sorted = u_reader.read_bucket_sorted(5).unwrap();
        let u_expected: Vec<u128> = (0..100u128).map(|i| (5u128 << 120) | i).collect();
        assert_eq!(u_sorted, u_expected);
    }

    proptest! {
        #[test]
        fn prop_spill_round_trip(keys in prop::collection::vec(any::<u128>(), 0..2000)) {
            let writer = U128SpillWriter::new_temp(None).unwrap();
            let mut expected: Vec<Vec<u128>> = vec![Vec::new(); NUM_BUCKETS];
            {
                let mut batcher = writer.local_batcher();
                for &k in &keys {
                    batcher.push(k).unwrap();
                    expected[U128SpillWriter::bucket_for(k)].push(k);
                }
                batcher.flush().unwrap();
            }
            let reader = writer.finish().unwrap();
            for (bucket, exp) in expected.iter_mut().enumerate() {
                exp.sort_unstable();
                let actual = reader.read_bucket_sorted(bucket).unwrap();
                prop_assert_eq!(&actual, exp);
            }
        }

        #[test]
        fn prop_inflight_spill_round_trip(
            items in prop::collection::vec((any::<u128>(), any::<u64>(), any::<u32>(), any::<u32>()), 0..3000),
            use_1mib in any::<bool>(),
        ) {
            let budget = if use_1mib {
                Some(Arc::new(MemoryBudget::new(1024 * 1024)))
            } else {
                Some(Arc::new(MemoryBudget::new(32 * 1024 * 1024)))
            };
            let writer = RecordSpillWriter::<32>::new_temp(budget.clone()).unwrap();
            let mut expected: Vec<Vec<InFlightRecord>> = vec![Vec::new(); NUM_BUCKETS];
            {
                let mut batcher = writer.local_batcher();
                for &(pk_hash, val_hash, file_idx, row_offset) in &items {
                    let rec = InFlightRecord {
                        pk_hash,
                        val_hash,
                        loc: RowLoc { file_idx, row_offset },
                    };
                    batcher.push(rec).unwrap();
                    expected[rec.bucket()].push(rec);
                }
                batcher.flush().unwrap();
            }
            let reader = writer.finish().unwrap();
            if let Some(b) = &budget {
                prop_assert_eq!(b.state_used(), 0);
            }
            let mut reuse: Vec<InFlightRecord> = Vec::new();
            for (bucket, exp) in expected.iter_mut().enumerate() {
                reuse.clear();
                reader.read_bucket_sorted_into(bucket, &mut reuse).unwrap();
                prop_assert!(reuse.windows(2).all(|w| w[0].pk_hash <= w[1].pk_hash));
                let mut actual_norm: Vec<(u128, u64, u32, u32)> = reuse
                    .iter()
                    .map(|r| (r.pk_hash, r.val_hash, r.loc.file_idx, r.loc.row_offset))
                    .collect();
                let mut exp_norm: Vec<(u128, u64, u32, u32)> = exp
                    .iter()
                    .map(|r| (r.pk_hash, r.val_hash, r.loc.file_idx, r.loc.row_offset))
                    .collect();
                actual_norm.sort_unstable();
                exp_norm.sort_unstable();
                prop_assert_eq!(actual_norm, exp_norm);
            }
        }
    }

    #[test]
    fn sequential_frame_log_round_trip_and_chunking() {
        let mut log = SequentialFrameLog::new_temp().unwrap();
        let records: Vec<[u8; 16]> = (0..2500u64)
            .map(|i| {
                let mut b = [0u8; 16];
                b[..8].copy_from_slice(&i.to_le_bytes());
                b[8..].copy_from_slice(&(i * 7).to_le_bytes());
                b
            })
            .collect();
        for chunk in records.chunks(600) {
            log.append_frame(chunk.as_flattened()).unwrap();
        }
        let mut reader = log.into_reader().unwrap();
        let mut got = Vec::new();
        let mut buf: Vec<[u8; 16]> = Vec::new();
        while reader.next_chunk::<16>(1024, &mut buf).unwrap() {
            assert!(buf.len() <= 1024);
            got.extend_from_slice(&buf);
        }
        assert_eq!(got, records);
    }
}
