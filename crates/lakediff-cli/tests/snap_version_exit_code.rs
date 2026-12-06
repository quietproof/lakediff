use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempArtifact {
    path: PathBuf,
}

impl TempArtifact {
    fn new(name: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("lakediff_cli_test_{pid}_{seq}_{name}"));
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempArtifact {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn build_synthetic_v2_snap() -> Vec<u8> {
    // 64-byte header + 256 * 16 = 4096-byte bucket directory.
    let mut buf = vec![0u8; 64 + 4096];
    buf[0..8].copy_from_slice(b"LKDFSNAP");
    buf[8..12].copy_from_slice(&2u32.to_le_bytes());
    let crc = crc32_ieee(&buf[..60]);
    buf[60..64].copy_from_slice(&crc.to_le_bytes());
    buf
}

fn golden_parquet_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../lakediff-engine/tests/fixtures/golden_v1_input.parquet")
}

#[test]
fn diff_against_version_2_snap_exits_2_with_version_mismatch_message() {
    let v2_snap = TempArtifact::new("synthetic_v2.snap");
    std::fs::write(v2_snap.path(), build_synthetic_v2_snap())
        .expect("write synthetic v2 .snap file");

    let output = Command::new(env!("CARGO_BIN_EXE_lakediff"))
        .arg("diff")
        .arg(golden_parquet_path())
        .arg("--against")
        .arg(v2_snap.path())
        .arg("--key")
        .arg("id")
        .output()
        .expect("execute lakediff binary");

    assert_eq!(
        output.status.code(),
        Some(2),
        "expected exit code 2, got {:?}; stderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("incompatible .snap format version 2 (expected 1)"),
        "unexpected stderr: {stderr}"
    );
    assert!(
        stderr.contains("regenerate baseline with `lakediff snapshot`"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn cli_reports_resolved_memory_limit_and_accepts_hidden_no_content_prune() {
    let parquet = golden_parquet_path();
    let snap_out = TempArtifact::new("auto_limit.snap");

    let snap_output = Command::new(env!("CARGO_BIN_EXE_lakediff"))
        .args(["snapshot"])
        .arg(&parquet)
        .args(["--key", "id", "-o"])
        .arg(snap_out.path())
        .args(["--memory-limit", "auto", "--format", "json"])
        .output()
        .expect("execute lakediff snapshot");
    assert_eq!(
        snap_output.status.code(),
        Some(0),
        "snapshot failed: {}",
        String::from_utf8_lossy(&snap_output.stderr)
    );
    let snap_json: serde_json::Value =
        serde_json::from_slice(&snap_output.stdout).expect("parse snapshot json");
    assert!(
        snap_json["memory_limit_resolved_bytes"]
            .as_u64()
            .is_some_and(|b| b > 0),
        "expected positive memory_limit_resolved_bytes in {snap_json}"
    );
    assert!(
        snap_json["memory_limit_source"]
            .as_str()
            .is_some_and(|s| !s.is_empty() && s != "explicit"),
        "expected auto memory_limit_source in {snap_json}"
    );

    let diff_output = Command::new(env!("CARGO_BIN_EXE_lakediff"))
        .args(["diff"])
        .arg(&parquet)
        .arg(&parquet)
        .args([
            "--key",
            "id",
            "--no-content-prune",
            "--memory-limit",
            "64MiB",
            "--format",
            "json",
        ])
        .output()
        .expect("execute lakediff diff");
    assert_eq!(
        diff_output.status.code(),
        Some(0),
        "diff failed: {}",
        String::from_utf8_lossy(&diff_output.stderr)
    );
    let diff_json: serde_json::Value =
        serde_json::from_slice(&diff_output.stdout).expect("parse diff json");
    assert_eq!(diff_json["memory_limit_resolved_bytes"], 64 * 1024 * 1024);
    assert_eq!(diff_json["memory_limit_source"], "explicit");

    let check_output = Command::new(env!("CARGO_BIN_EXE_lakediff"))
        .args(["check"])
        .arg(&parquet)
        .args(["--memory-limit", "auto", "--format", "json"])
        .output()
        .expect("execute lakediff check");
    assert_eq!(
        check_output.status.code(),
        Some(0),
        "check failed: {}",
        String::from_utf8_lossy(&check_output.stderr)
    );
    let check_json: serde_json::Value =
        serde_json::from_slice(&check_output.stdout).expect("parse check json");
    assert!(
        check_json["memory_limit_resolved_bytes"]
            .as_u64()
            .is_some_and(|b| b > 0),
        "expected positive memory_limit_resolved_bytes in {check_json}"
    );
    assert!(
        check_json["memory_limit_source"]
            .as_str()
            .is_some_and(|s| !s.is_empty() && s != "explicit"),
        "expected auto memory_limit_source in {check_json}"
    );
}
