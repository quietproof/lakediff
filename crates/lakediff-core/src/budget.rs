use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{LakeDiffError, Result};

/// Default total memory budget: 256 MiB.
pub const DEFAULT_LIMIT_BYTES: usize = 256 * 1024 * 1024;
const LOW_MEMORY_WARN_BYTES: usize = 128 * 1024 * 1024;
/// Minimum allowed budget (1 MiB, used in forced-spill tests).
pub const MIN_LIMIT_BYTES: usize = 1024 * 1024;
/// Upper bound for `--memory-limit auto` auto-detection (2 GiB).
pub const MAX_AUTO_LIMIT_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Source that determined the resolved [`MemoryBudget`] limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryLimitSource {
    Explicit,
    CgroupV2,
    CgroupV1,
    ProcMeminfo,
    MacOsSysctl,
    FallbackDefault,
}

impl MemoryLimitSource {
    /// Stable lowercase identifier for CLI reports and warnings.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::CgroupV2 => "cgroup_v2",
            Self::CgroupV1 => "cgroup_v1",
            Self::ProcMeminfo => "proc_meminfo",
            Self::MacOsSysctl => "macos_sysctl",
            Self::FallbackDefault => "fallback_default",
        }
    }
}

/// Resolved memory limit paired with its detection source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedMemoryLimit {
    pub bytes: usize,
    pub source: MemoryLimitSource,
}

/// RAII guard for reservations drawn from [`MemoryBudget::try_reserve_state`].
#[derive(Debug)]
pub struct StateBudgetGuard {
    budget: Arc<MemoryBudget>,
    bytes: usize,
}

impl StateBudgetGuard {
    #[must_use]
    pub fn new(budget: Arc<MemoryBudget>) -> Self {
        Self { budget, bytes: 0 }
    }

    pub fn try_reserve(&mut self, additional: usize) -> bool {
        if additional == 0 {
            return true;
        }
        if self.budget.try_reserve_state(additional) {
            self.bytes = self.bytes.saturating_add(additional);
            true
        } else {
            false
        }
    }

    #[must_use]
    pub const fn reserved_bytes(&self) -> usize {
        self.bytes
    }

    pub fn release_all(&mut self) {
        if self.bytes > 0 {
            self.budget.release_state(self.bytes);
            self.bytes = 0;
        }
    }
}

impl Drop for StateBudgetGuard {
    fn drop(&mut self) {
        self.release_all();
    }
}

/// Upper bound on rows per hydration request. Measured knee (10M x 15 fixture and a real 43M-row
/// pair): 16k-row requests make dirty-key export ~10x faster than 1k-row ones for a few MiB of
/// RSS; 64k-row requests add only ~1.2x more speed for 2-3x the extra memory.
const MAX_HYDRATION_CHUNK_ROWS: usize = 16_384;

/// 3-pool memory budget (`ScanPool` 25%, `StatePool` 62.5%, `Headroom` 12.5%).
#[derive(Debug)]
pub struct MemoryBudget {
    total_bytes: usize,
    scan_limit: usize,
    state_limit: usize,
    headroom: usize,
    state_used: AtomicUsize,
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self::new(DEFAULT_LIMIT_BYTES)
    }
}

impl MemoryBudget {
    #[must_use]
    pub fn new(total_bytes: usize) -> Self {
        let clamped = total_bytes.max(MIN_LIMIT_BYTES);
        let scan_limit = clamped / 4; // 25%
        let state_limit = (clamped * 5) / 8; // 62.5%
        let headroom = clamped.saturating_sub(scan_limit + state_limit); // 12.5%
        Self {
            total_bytes: clamped,
            scan_limit,
            state_limit,
            headroom,
            state_used: AtomicUsize::new(0),
        }
    }

    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[must_use]
    pub const fn scan_limit(&self) -> usize {
        self.scan_limit
    }

    #[must_use]
    pub const fn state_limit(&self) -> usize {
        self.state_limit
    }

    #[must_use]
    pub const fn headroom(&self) -> usize {
        self.headroom
    }

    #[must_use]
    pub fn max_local_readers(&self) -> usize {
        if self.total_bytes >= 512 * 1024 * 1024 {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(4)
                .min(8)
        } else {
            let cpus = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(2);
            cpus.clamp(1, 4)
        }
    }

    #[must_use]
    pub const fn max_remote_readers(&self) -> usize {
        4
    }

    /// Compute an adaptive Arrow batch size bounded to `ScanPool`.
    #[must_use]
    pub fn adaptive_batch_size(&self, est_row_bytes: usize, readers: usize) -> usize {
        let per_reader = self.scan_limit / readers.max(1);
        let batch_budget = per_reader / 8;
        let target = batch_budget / est_row_bytes.max(1);
        let max_batch = if self.scan_limit <= 32 * 1024 * 1024 {
            2048
        } else {
            4096
        };
        target.clamp(1, max_batch)
    }

    /// Channel capacity for buffered batches, bounded for wide rows and tight scan budgets.
    #[must_use]
    pub const fn wide_row_channel_cap(&self, est_row_bytes: usize) -> usize {
        if est_row_bytes >= 4096 {
            1
        } else if self.scan_limit <= 32 * 1024 * 1024 {
            2
        } else {
            4
        }
    }

    /// Compute scan batch size for Path A/B scans, optionally scoped by `scan_budget_override`.
    #[must_use]
    pub fn scan_batch_size(
        &self,
        est_row_bytes: usize,
        readers: usize,
        scan_budget_override: Option<usize>,
    ) -> usize {
        let eff_scan = scan_budget_override.unwrap_or(self.scan_limit);
        let max_batch = if est_row_bytes >= 4096 {
            16
        } else if est_row_bytes <= 512 && eff_scan >= 16 * 1024 * 1024 {
            8192
        } else {
            4096
        };
        let per_reader = eff_scan / readers.max(1);
        let batch_budget = per_reader / 8;
        let target = batch_budget / est_row_bytes.max(1);
        target.clamp(1, max_batch)
    }

    /// Rows per hydration request (exports, Phase-2 attribution, samples): 1/16 of the scan budget,
    /// at most [`MAX_HYDRATION_CHUNK_ROWS`].
    ///
    /// Each request decodes every row group its rows touch, so for scattered rows the total decode
    /// work is roughly `requests x row groups`. The former 1,024-row cap and 64 B/column floor made
    /// `--write-dirty-keys` 37x and `--write-diff` 54x slower than the diff itself.
    #[must_use]
    pub fn adaptive_hydration_chunk_size(
        &self,
        est_row_bytes: usize,
        projected_cols: usize,
    ) -> usize {
        // 16 B/column covers Arrow offsets + validity when the Parquet estimate is tiny.
        let eff_row_bytes = est_row_bytes.max(projected_cols.saturating_mul(16)).max(1);
        let budgeted = (self.scan_limit / 16 / eff_row_bytes).clamp(8, MAX_HYDRATION_CHUNK_ROWS);
        if est_row_bytes >= 4096 {
            budgeted.min(64)
        } else {
            budgeted
        }
    }

    /// Headroom reserved for Path B row-group windows (capped at 2 MiB; scales on tiny budgets).
    #[must_use]
    pub const fn path_b_reserve_bytes(&self) -> usize {
        let share = self.state_limit / 16;
        if share > 2 * 1024 * 1024 {
            2 * 1024 * 1024
        } else {
            share
        }
    }

    /// Minimum Path B window rows derived from [`Self::path_b_reserve_bytes`] at 32 B/row.
    #[must_use]
    pub const fn path_b_floor_rows(&self) -> usize {
        let rows = self.path_b_reserve_bytes() / 32;
        if rows < 16 { 16 } else { rows }
    }

    /// Atomically reserve bytes from `StatePool`. Returns `false` if it would exceed `state_limit`.
    pub fn try_reserve_state(&self, bytes: usize) -> bool {
        let mut current = self.state_used.load(Ordering::Relaxed);
        loop {
            let Some(next) = current.checked_add(bytes) else {
                return false;
            };
            if next > self.state_limit {
                return false;
            }
            match self.state_used.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    pub fn release_state(&self, bytes: usize) {
        let mut current = self.state_used.load(Ordering::Relaxed);
        loop {
            let next = current.saturating_sub(bytes);
            match self.state_used.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    #[must_use]
    pub fn state_used(&self) -> usize {
        self.state_used.load(Ordering::Acquire)
    }

    /// Parse human byte strings such as `128MiB`, `1GiB`, `64MB`, or raw integer bytes.
    pub fn parse_byte_size(input: &str) -> Result<usize> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(LakeDiffError::InvalidContract(
                "memory limit cannot be empty".to_owned(),
            ));
        }
        let split_idx = trimmed
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(trimmed.len());
        let (num_part, unit_part) = trimmed.split_at(split_idx);
        let value: usize = num_part.parse().map_err(|_| {
            LakeDiffError::InvalidContract(format!("invalid memory limit `{input}`"))
        })?;
        let unit = unit_part.trim().to_ascii_lowercase();
        let mult: usize = match unit.as_str() {
            "" | "b" => 1,
            "k" | "kb" => 1_000,
            "ki" | "kib" => 1024,
            "m" | "mb" => 1_000_000,
            "mi" | "mib" => 1024 * 1024,
            "g" | "gb" => 1_000_000_000,
            "gi" | "gib" => 1024 * 1024 * 1024,
            _ => {
                return Err(LakeDiffError::InvalidContract(format!(
                    "unknown memory unit in `{input}`"
                )));
            }
        };
        let bytes = value.checked_mul(mult).ok_or_else(|| {
            LakeDiffError::InvalidContract(format!("memory limit overflow in `{input}`"))
        })?;
        if bytes < MIN_LIMIT_BYTES {
            return Err(LakeDiffError::InvalidContract(format!(
                "memory limit `{input}` is below minimum {MIN_LIMIT_BYTES} bytes"
            )));
        }
        Ok(bytes)
    }

    /// Resolve a CLI `--memory-limit` string (explicit size or `"auto"`) using `detector`
    /// only when `"auto"` is requested.
    pub fn resolve_memory_limit_with_detector<F>(
        input: &str,
        detector: F,
    ) -> Result<ResolvedMemoryLimit>
    where
        F: FnOnce() -> ResolvedMemoryLimit,
    {
        if input.trim().eq_ignore_ascii_case("auto") {
            let res = detector();
            if let Some(warning) = format_low_memory_warning(&res) {
                eprintln!("{warning}");
            }
            return Ok(res);
        }
        Ok(ResolvedMemoryLimit {
            bytes: Self::parse_byte_size(input)?,
            source: MemoryLimitSource::Explicit,
        })
    }

    /// Resolve a CLI `--memory-limit` string (`"auto"` or explicit size), reporting its source.
    pub fn resolve_memory_limit_with_source(input: &str) -> Result<ResolvedMemoryLimit> {
        Self::resolve_memory_limit_with_detector(input, detect_auto_memory_limit)
    }
}

fn format_low_memory_warning(res: &ResolvedMemoryLimit) -> Option<String> {
    if res.bytes < LOW_MEMORY_WARN_BYTES {
        Some(format!(
            "warning: --memory-limit auto resolved to {} MiB (< 128 MiB) from {}",
            res.bytes / (1024 * 1024),
            res.source.as_str()
        ))
    } else {
        None
    }
}

#[inline]
fn clamp_auto_limit(bytes: u64) -> usize {
    let clamped = bytes.clamp(MIN_LIMIT_BYTES as u64, MAX_AUTO_LIMIT_BYTES as u64);
    usize::try_from(clamped).unwrap_or(MAX_AUTO_LIMIT_BYTES)
}

#[inline]
fn scale_half_clamped(total_bytes: u64) -> usize {
    clamp_auto_limit(total_bytes.saturating_mul(50) / 100)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn has_parent_traversal(raw_path: &str) -> bool {
    raw_path.split(['/', '\\']).any(|seg| seg == "..")
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn parse_cgroup_v2_rel_path(proc_self_cgroup: &str) -> Option<&str> {
    for line in proc_self_cgroup.lines() {
        if let Some(raw) = line.strip_prefix("0::") {
            let trimmed = raw.trim();
            if has_parent_traversal(trimmed) {
                return None;
            }
            return Some(trimmed.trim_start_matches('/'));
        }
    }
    None
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn read_cgroup_u64_ignoring_max(path: &Path) -> Option<u64> {
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn read_cgroup_v2_inactive_file(dir: &Path) -> u64 {
    let Ok(raw) = std::fs::read_to_string(dir.join("memory.stat")) else {
        return 0;
    };
    let mut file_fallback = None;
    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let Ok(val) = val_str.parse::<u64>() else {
            continue;
        };
        if key == "inactive_file" {
            return val;
        }
        if key == "file" {
            file_fallback = Some(val);
        }
    }
    file_fallback.unwrap_or(0)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn resolve_cgroup_v2_limit_from_root(
    cgroup_root: &Path,
    rel_path: &str,
) -> Option<usize> {
    if has_parent_traversal(rel_path) {
        return None;
    }
    let rel_trimmed = rel_path.trim_start_matches('/');
    let mut dir = if rel_trimmed.is_empty() {
        cgroup_root.to_path_buf()
    } else {
        cgroup_root.join(rel_trimmed)
    };
    if !dir.starts_with(cgroup_root) {
        return None;
    }

    let mut tightest: Option<(u64, PathBuf)> = None;
    loop {
        for file_name in ["memory.max", "memory.high"] {
            if let Some(val) = read_cgroup_u64_ignoring_max(&dir.join(file_name))
                && tightest.as_ref().is_none_or(|(cur, _)| val < *cur)
            {
                tightest = Some((val, dir.clone()));
            }
        }
        if dir == cgroup_root {
            break;
        }
        let Some(parent) = dir.parent() else {
            break;
        };
        if !parent.starts_with(cgroup_root) {
            break;
        }
        dir = parent.to_path_buf();
    }

    let (tightest_limit, tightest_dir) = tightest?;
    let base = tightest_limit.saturating_mul(65) / 100;
    let mut candidate = base;
    if let Some(current) = read_cgroup_u64_ignoring_max(&tightest_dir.join("memory.current")) {
        let inactive_file = read_cgroup_v2_inactive_file(&tightest_dir);
        let active_anon = current.saturating_sub(inactive_file);
        let pressure_cap = (tightest_limit
            .saturating_sub(active_anon)
            .saturating_mul(80)
            / 100)
            .max(MIN_LIMIT_BYTES as u64);
        candidate = candidate.min(pressure_cap);
    }
    Some(clamp_auto_limit(candidate))
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn parse_cgroup_v1_rel_path(proc_self_cgroup: &str) -> Option<&str> {
    for line in proc_self_cgroup.lines() {
        let mut parts = line.splitn(3, ':');
        let _id = parts.next()?;
        let controllers = parts.next()?;
        let rel = parts.next()?.trim();
        if controllers.split(',').any(|c| c == "memory") {
            if has_parent_traversal(rel) {
                return None;
            }
            return Some(rel.trim_start_matches('/'));
        }
    }
    None
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn resolve_cgroup_v1_limit_from_root(
    cgroup_mem_root: &Path,
    rel_path: &str,
) -> Option<usize> {
    const V1_UNLIMITED_THRESHOLD: u64 = 1_u64 << 60;
    if has_parent_traversal(rel_path) {
        return None;
    }
    let rel_trimmed = rel_path.trim_start_matches('/');
    let mut dir = if rel_trimmed.is_empty() {
        cgroup_mem_root.to_path_buf()
    } else {
        cgroup_mem_root.join(rel_trimmed)
    };
    if !dir.starts_with(cgroup_mem_root) {
        return None;
    }

    let mut tightest: Option<u64> = None;
    loop {
        if let Some(val) = read_cgroup_u64_ignoring_max(&dir.join("memory.limit_in_bytes"))
            && val < V1_UNLIMITED_THRESHOLD
            && tightest.is_none_or(|cur| val < cur)
        {
            tightest = Some(val);
        }
        if dir == cgroup_mem_root {
            break;
        }
        let Some(parent) = dir.parent() else {
            break;
        };
        if !parent.starts_with(cgroup_mem_root) {
            break;
        }
        dir = parent.to_path_buf();
    }

    let limit = tightest?;
    Some(clamp_auto_limit(limit.saturating_mul(65) / 100))
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn parse_proc_meminfo(contents: &str) -> Option<usize> {
    let mut mem_available_bytes: Option<u64> = None;
    let mut mem_total_bytes: Option<u64> = None;

    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb_str) = rest.split_whitespace().next()
                && let Ok(kb) = kb_str.parse::<u64>()
            {
                mem_available_bytes = kb.checked_mul(1024);
            }
        } else if let Some(rest) = line.strip_prefix("MemTotal:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<u64>()
        {
            mem_total_bytes = kb.checked_mul(1024);
        }
    }

    mem_available_bytes
        .or(mem_total_bytes)
        .map(scale_half_clamped)
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn parse_sysctl_hw_memsize(stdout: &str) -> Option<u64> {
    stdout.trim().parse::<u64>().ok().filter(|&v| v > 0)
}

#[cfg(target_os = "linux")]
fn detect_linux_memory_limit() -> Option<ResolvedMemoryLimit> {
    if let Ok(cgroup_txt) = std::fs::read_to_string("/proc/self/cgroup") {
        if let Some(rel) = parse_cgroup_v2_rel_path(&cgroup_txt)
            && let Some(bytes) = resolve_cgroup_v2_limit_from_root(Path::new("/sys/fs/cgroup"), rel)
        {
            return Some(ResolvedMemoryLimit {
                bytes,
                source: MemoryLimitSource::CgroupV2,
            });
        }
        if let Some(rel) = parse_cgroup_v1_rel_path(&cgroup_txt)
            && let Some(bytes) =
                resolve_cgroup_v1_limit_from_root(Path::new("/sys/fs/cgroup/memory"), rel)
        {
            return Some(ResolvedMemoryLimit {
                bytes,
                source: MemoryLimitSource::CgroupV1,
            });
        }
    }
    if let Some(bytes) = resolve_cgroup_v1_limit_from_root(Path::new("/sys/fs/cgroup/memory"), "") {
        return Some(ResolvedMemoryLimit {
            bytes,
            source: MemoryLimitSource::CgroupV1,
        });
    }
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo")
        && let Some(bytes) = parse_proc_meminfo(&meminfo)
    {
        return Some(ResolvedMemoryLimit {
            bytes,
            source: MemoryLimitSource::ProcMeminfo,
        });
    }
    None
}

#[cfg(target_os = "macos")]
fn detect_macos_sysctl() -> Option<usize> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let mut child = Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_millis(250);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut out = String::new();
                if let Some(mut stdout) = child.stdout.take() {
                    let _ = stdout.read_to_string(&mut out);
                }
                return parse_sysctl_hw_memsize(&out).map(scale_half_clamped);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => return None,
        }
    }
}

fn detect_auto_memory_limit() -> ResolvedMemoryLimit {
    #[cfg(target_os = "linux")]
    {
        if let Some(res) = detect_linux_memory_limit() {
            return res;
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(bytes) = detect_macos_sysctl() {
            return ResolvedMemoryLimit {
                bytes,
                source: MemoryLimitSource::MacOsSysctl,
            };
        }
    }
    ResolvedMemoryLimit {
        bytes: LOW_MEMORY_WARN_BYTES,
        source: MemoryLimitSource::FallbackDefault,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_split_and_reserve() {
        let budget = MemoryBudget::default();
        assert_eq!(budget.total_bytes(), 256 * 1024 * 1024);
        assert_eq!(budget.scan_limit(), 64 * 1024 * 1024);
        assert_eq!(budget.state_limit(), 160 * 1024 * 1024);
        assert_eq!(budget.headroom(), 32 * 1024 * 1024);
        assert!(budget.try_reserve_state(1024));
        assert_eq!(budget.state_used(), 1024);
        assert!(!budget.try_reserve_state(160 * 1024 * 1024));
        budget.release_state(1024);
        assert_eq!(budget.state_used(), 0);
    }

    #[test]
    fn parse_byte_sizes() {
        assert_eq!(
            MemoryBudget::parse_byte_size("128MiB").ok(),
            Some(128 * 1024 * 1024)
        );
        assert_eq!(
            MemoryBudget::parse_byte_size("1GiB").ok(),
            Some(1024 * 1024 * 1024)
        );
        assert_eq!(MemoryBudget::parse_byte_size("64MB").ok(), Some(64_000_000));
        assert!(MemoryBudget::parse_byte_size("512KiB").is_err());
    }

    #[test]
    fn adaptive_batch_size_respects_budget_caps() {
        let b128 = MemoryBudget::new(LOW_MEMORY_WARN_BYTES);
        assert_eq!(b128.adaptive_batch_size(110, 1), 2048);
        assert_eq!(b128.adaptive_batch_size(110, 4), 2048);
        assert_eq!(b128.adaptive_batch_size(16 * 1024, 1), 256);
        assert!(b128.adaptive_batch_size(20_000, 1) < 512);
        assert_eq!(b128.adaptive_batch_size(5_000_000, 1), 1);

        let b256 = MemoryBudget::new(DEFAULT_LIMIT_BYTES);
        assert_eq!(b256.adaptive_batch_size(110, 1), 4096);

        let b1 = MemoryBudget::new(MIN_LIMIT_BYTES);
        assert_eq!(b1.adaptive_batch_size(110, 1), 297);
        assert_eq!(b1.adaptive_batch_size(1024, 1), 32);

        let b512 = MemoryBudget::new(512 * 1024 * 1024);
        assert_eq!(b512.adaptive_batch_size(110, 1), 4096);
        assert_eq!(b512.adaptive_batch_size(1024, 4), 4096);
    }

    #[test]
    fn wide_row_channel_cap_bounds() {
        let b128 = MemoryBudget::new(LOW_MEMORY_WARN_BYTES);
        assert_eq!(b128.wide_row_channel_cap(4096), 1);
        assert_eq!(b128.wide_row_channel_cap(8192), 1);
        assert_eq!(b128.wide_row_channel_cap(4095), 2);
        assert_eq!(b128.wide_row_channel_cap(128), 2);

        let b512 = MemoryBudget::new(512 * 1024 * 1024);
        assert_eq!(b512.wide_row_channel_cap(4096), 1);
        assert_eq!(b512.wide_row_channel_cap(4095), 4);
        assert_eq!(b512.wide_row_channel_cap(128), 4);
    }

    #[test]
    fn resolve_explicit_limit_makes_zero_detector_calls() {
        let mut calls = 0usize;
        let res = MemoryBudget::resolve_memory_limit_with_detector("128MiB", || {
            calls += 1;
            ResolvedMemoryLimit {
                bytes: 64 * 1024 * 1024,
                source: MemoryLimitSource::FallbackDefault,
            }
        });
        assert_eq!(calls, 0);
        assert_eq!(
            res.ok(),
            Some(ResolvedMemoryLimit {
                bytes: 128 * 1024 * 1024,
                source: MemoryLimitSource::Explicit,
            })
        );
    }

    #[test]
    fn resolve_auto_invokes_detector_and_warns_under_128_mib() {
        let mut calls = 0usize;
        let low = MemoryBudget::resolve_memory_limit_with_detector("AUTO", || {
            calls += 1;
            ResolvedMemoryLimit {
                bytes: 64 * 1024 * 1024,
                source: MemoryLimitSource::CgroupV2,
            }
        });
        assert_eq!(calls, 1);
        let Ok(resolved) = low else {
            panic!("expected Ok resolved limit");
        };
        assert_eq!(resolved.bytes, 64 * 1024 * 1024);
        assert_eq!(resolved.source, MemoryLimitSource::CgroupV2);
        let warning = format_low_memory_warning(&resolved);
        assert_eq!(
            warning.as_deref(),
            Some("warning: --memory-limit auto resolved to 64 MiB (< 128 MiB) from cgroup_v2")
        );

        let ok_128 = ResolvedMemoryLimit {
            bytes: LOW_MEMORY_WARN_BYTES,
            source: MemoryLimitSource::FallbackDefault,
        };
        assert!(format_low_memory_warning(&ok_128).is_none());
    }

    #[test]
    fn cgroup_v2_resolution_respects_hierarchy_and_pressure_floor() {
        let Ok(tmp) = tempfile::tempdir() else {
            panic!("tempdir");
        };
        let root = tmp.path();
        let child = root.join("user.slice/app.scope");
        assert!(std::fs::create_dir_all(&child).is_ok());

        // Parent has tighter 200 MiB memory.high; child has 500 MiB memory.max -> tightest is parent.
        assert!(std::fs::write(root.join("memory.max"), "max\n").is_ok());
        assert!(
            std::fs::write(
                root.join("user.slice/memory.high"),
                format!("{}\n", 200 * 1024 * 1024)
            )
            .is_ok()
        );
        assert!(
            std::fs::write(child.join("memory.max"), format!("{}\n", 500 * 1024 * 1024)).is_ok()
        );

        let rel = parse_cgroup_v2_rel_path("0::/user.slice/app.scope\n");
        assert_eq!(rel, Some("user.slice/app.scope"));
        assert!(parse_cgroup_v2_rel_path("0::/../escape").is_none());

        let detected = resolve_cgroup_v2_limit_from_root(root, rel.unwrap_or(""));
        // 200 MiB * 65% = 130 MiB
        assert_eq!(detected, Some(200 * 1024 * 1024 * 65 / 100));

        // Now add memory.current and memory.stat to tightest dir (user.slice) creating memory pressure.
        let parent_dir = root.join("user.slice");
        assert!(
            std::fs::write(
                parent_dir.join("memory.current"),
                format!("{}\n", 190 * 1024 * 1024)
            )
            .is_ok()
        );
        assert!(
            std::fs::write(
                parent_dir.join("memory.stat"),
                format!("anon 100\ninactive_file {}\n", 20 * 1024 * 1024)
            )
            .is_ok()
        );
        // active_anon = 190 - 20 = 170 MiB; headroom = 200 - 170 = 30 MiB; 80% = 24 MiB (< 130 MiB)
        let pressured = resolve_cgroup_v2_limit_from_root(root, "user.slice/app.scope");
        assert_eq!(pressured, Some(30 * 1024 * 1024 * 80 / 100));

        // Extreme pressure floors at MIN_LIMIT_BYTES (1 MiB)
        assert!(
            std::fs::write(
                parent_dir.join("memory.current"),
                format!("{}\n", 250 * 1024 * 1024)
            )
            .is_ok()
        );
        assert!(std::fs::write(parent_dir.join("memory.stat"), "inactive_file 0\n").is_ok());
        assert_eq!(
            resolve_cgroup_v2_limit_from_root(root, "user.slice/app.scope"),
            Some(MIN_LIMIT_BYTES)
        );
    }

    #[test]
    fn cgroup_v1_and_proc_meminfo_and_sysctl_clamping() {
        let Ok(tmp) = tempfile::tempdir() else {
            panic!("tempdir");
        };
        let v1_root = tmp.path();
        let pod_dir = v1_root.join("kubepods/pod123");
        assert!(std::fs::create_dir_all(&pod_dir).is_ok());
        assert!(
            std::fs::write(
                v1_root.join("memory.limit_in_bytes"),
                "9223372036854771712\n"
            )
            .is_ok()
        );
        assert!(
            std::fs::write(
                pod_dir.join("memory.limit_in_bytes"),
                format!("{}\n", 1024 * 1024 * 1024)
            )
            .is_ok()
        );
        let rel = parse_cgroup_v1_rel_path("3:cpu:/kubepods\n4:memory:/kubepods/pod123\n");
        assert_eq!(rel, Some("kubepods/pod123"));
        assert!(parse_cgroup_v1_rel_path("4:memory:/../bad").is_none());
        assert_eq!(
            resolve_cgroup_v1_limit_from_root(v1_root, rel.unwrap_or("")),
            Some((1024 * 1024 * 1024 * 65) / 100)
        );

        let meminfo_avail = "MemTotal:       16777216 kB\nMemAvailable:    2097152 kB\n";
        // 2 GiB available * 50% = 1 GiB
        assert_eq!(parse_proc_meminfo(meminfo_avail), Some(1024 * 1024 * 1024));

        let meminfo_total_only = "MemTotal:       67108864 kB\n";
        // 64 GiB * 50% = 32 GiB -> clamped to MAX_AUTO_LIMIT_BYTES (2 GiB)
        assert_eq!(
            parse_proc_meminfo(meminfo_total_only),
            Some(MAX_AUTO_LIMIT_BYTES)
        );

        let memsize_64g = parse_sysctl_hw_memsize("68719476736\n");
        assert_eq!(memsize_64g, Some(64 * 1024 * 1024 * 1024));
        assert_eq!(
            memsize_64g.map(scale_half_clamped),
            Some(MAX_AUTO_LIMIT_BYTES)
        );
        assert!(parse_sysctl_hw_memsize("not_a_num").is_none());
        assert!(parse_sysctl_hw_memsize("0").is_none());
    }

    #[test]
    fn scan_batch_hydration_and_path_b_reserves() {
        let b128 = MemoryBudget::new(LOW_MEMORY_WARN_BYTES);
        assert_eq!(b128.scan_batch_size(128, 1, None), 8192);
        assert_eq!(b128.scan_batch_size(512, 1, None), 8192);
        assert_eq!(b128.scan_batch_size(1024, 1, None), 4096);
        assert_eq!(b128.scan_batch_size(4096, 1, None), 16);
        assert_eq!(b128.scan_batch_size(128, 1, Some(8 * 1024 * 1024)), 4096);
        assert_eq!(b128.path_b_reserve_bytes(), 2 * 1024 * 1024);
        assert_eq!(b128.path_b_floor_rows(), (2 * 1024 * 1024) / 32);

        let b1 = MemoryBudget::new(MIN_LIMIT_BYTES);
        assert_eq!(b1.path_b_reserve_bytes(), (640 * 1024) / 16);
        assert_eq!(b1.path_b_floor_rows(), ((640 * 1024) / 16) / 32);

        // 32 MiB scan / 16 / 128 B per row.
        assert_eq!(b128.adaptive_hydration_chunk_size(128, 1), 16_384);
        assert_eq!(b128.adaptive_hydration_chunk_size(4096, 1), 64);
        assert!(b128.adaptive_hydration_chunk_size(2800, 64) < 1024);

        let mut guard = StateBudgetGuard::new(Arc::new(MemoryBudget::new(MIN_LIMIT_BYTES)));
        assert!(guard.try_reserve(1024));
        assert_eq!(guard.reserved_bytes(), 1024);
        guard.release_all();
        assert_eq!(guard.reserved_bytes(), 0);
    }

    #[test]
    fn max_local_readers_scales_with_high_budget() {
        let b128 = MemoryBudget::new(LOW_MEMORY_WARN_BYTES);
        assert!((1..=4).contains(&b128.max_local_readers()));

        let b256 = MemoryBudget::new(DEFAULT_LIMIT_BYTES);
        assert!((1..=4).contains(&b256.max_local_readers()));

        let b512 = MemoryBudget::new(512 * 1024 * 1024);
        let expected_high = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .min(8);
        assert_eq!(b512.max_local_readers(), expected_high);
        assert!((1..=8).contains(&b512.max_local_readers()));
    }
}
