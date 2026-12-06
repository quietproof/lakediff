use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};

use lakediff_core::{LakeDiffError, Result};

/// Snapshot selector parsed from `@<id|timestamp|latest>` on DuckLake URIs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SnapshotSelector {
    #[default]
    Latest,
    Id(i64),
    Timestamp(String),
}

impl fmt::Display for SnapshotSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Latest => write!(f, "latest"),
            Self::Id(id) => write!(f, "{id}"),
            Self::Timestamp(ts) => write!(f, "{ts}"),
        }
    }
}

/// Catalog backend target for a DuckLake source URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DuckLakeCatalogUri {
    LocalFile(PathBuf),
    Sqlite(PathBuf),
    Postgres(String),
}

impl fmt::Display for DuckLakeCatalogUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LocalFile(path) => write!(f, "{}", path.display()),
            Self::Sqlite(path) => write!(f, "sqlite:{}", path.display()),
            Self::Postgres(url) => write!(f, "{url}"),
        }
    }
}

/// Parsed source URI for local, remote, or catalog-backed datasets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceUri {
    LocalPath(PathBuf),
    S3 {
        bucket: String,
        key: String,
        endpoint: Option<String>,
        region: Option<String>,
    },
    R2 {
        bucket: String,
        key: String,
        account_id: Option<String>,
        endpoint: Option<String>,
    },
    Gcs {
        bucket: String,
        key: String,
    },
    Azure {
        container: String,
        key: String,
    },
    Http {
        url: String,
    },
    DuckLake {
        catalog: Box<DuckLakeCatalogUri>,
        snapshot: SnapshotSelector,
        table: Option<String>,
    },
}

impl SourceUri {
    /// Parse a local path, `file://`, `s3://`, `r2://`, `gs://`, `az://`, `http(s)://`,
    /// `ducklake:`, `sqlite:`, or bare `.ducklake`/`.sqlite`/`.sqlite3`/`.db` URI.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(LakeDiffError::InvalidUri {
                uri: raw.to_owned(),
                reason: "URI cannot be empty".to_owned(),
            });
        }

        if let Some(rest) = trimmed.strip_prefix("ducklake:") {
            return parse_ducklake_uri(raw, rest);
        }

        if trimmed.starts_with("sqlite:") {
            return parse_sqlite_uri(raw, trimmed);
        }

        if trimmed.starts_with("postgres://") || trimmed.starts_with("postgresql://") {
            return Err(LakeDiffError::Unsupported(
                "PostgreSQL sources are deferred to Milestone M3".to_owned(),
            ));
        }

        if let Some(rest) = trimmed.strip_prefix("file://") {
            let path_str = rest.strip_prefix("localhost").unwrap_or(rest);
            if path_str.is_empty() {
                return Err(LakeDiffError::InvalidUri {
                    uri: raw.to_owned(),
                    reason: "file:// URI is missing a path".to_owned(),
                });
            }
            return parse_local_or_ducklake_file(raw, path_str);
        }

        if let Some(rest) = trimmed.strip_prefix("s3://") {
            let (bucket, key) = split_bucket_and_key(raw, rest, "bucket")?;
            let endpoint = std::env::var("AWS_ENDPOINT_URL")
                .ok()
                .filter(|v| !v.is_empty());
            let region = std::env::var("AWS_REGION")
                .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
                .ok()
                .filter(|v| !v.is_empty());
            return Ok(Self::S3 {
                bucket,
                key,
                endpoint,
                region,
            });
        }

        if let Some(rest) = trimmed.strip_prefix("r2://") {
            let (bucket, key) = split_bucket_and_key(raw, rest, "bucket")?;
            let account_id = std::env::var("R2_ACCOUNT_ID")
                .ok()
                .filter(|v| !v.is_empty());
            let endpoint = std::env::var("R2_ENDPOINT").ok().filter(|v| !v.is_empty());
            return Ok(Self::R2 {
                bucket,
                key,
                account_id,
                endpoint,
            });
        }

        if let Some(rest) = trimmed.strip_prefix("gs://") {
            let (bucket, key) = split_bucket_and_key(raw, rest, "bucket")?;
            return Ok(Self::Gcs { bucket, key });
        }

        if let Some(rest) = trimmed.strip_prefix("az://") {
            let (container, key) = split_bucket_and_key(raw, rest, "container")?;
            return Ok(Self::Azure { container, key });
        }

        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            return Ok(Self::Http {
                url: trimmed.to_owned(),
            });
        }

        if let Some((scheme, _)) = trimmed.split_once("://")
            && !scheme.is_empty()
            && scheme
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-' || c == '.')
        {
            return Err(LakeDiffError::InvalidUri {
                uri: raw.to_owned(),
                reason: format!("unsupported URI scheme `{scheme}`"),
            });
        }

        parse_local_or_ducklake_file(raw, trimmed)
    }
}

impl fmt::Display for SourceUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LocalPath(path) => write!(f, "{}", path.display()),
            Self::S3 { bucket, key, .. } => {
                if key.is_empty() {
                    write!(f, "s3://{bucket}")
                } else {
                    write!(f, "s3://{bucket}/{key}")
                }
            }
            Self::R2 { bucket, key, .. } => {
                if key.is_empty() {
                    write!(f, "r2://{bucket}")
                } else {
                    write!(f, "r2://{bucket}/{key}")
                }
            }
            Self::Gcs { bucket, key } => {
                if key.is_empty() {
                    write!(f, "gs://{bucket}")
                } else {
                    write!(f, "gs://{bucket}/{key}")
                }
            }
            Self::Azure { container, key } => {
                if key.is_empty() {
                    write!(f, "az://{container}")
                } else {
                    write!(f, "az://{container}/{key}")
                }
            }
            Self::Http { url } => write!(f, "{url}"),
            Self::DuckLake {
                catalog,
                snapshot,
                table,
            } => {
                write!(f, "ducklake:{catalog}")?;
                if let Some(tbl) = table {
                    write!(f, "#{tbl}")?;
                }
                if !matches!(snapshot, SnapshotSelector::Latest) {
                    write!(f, "@{snapshot}")?;
                }
                Ok(())
            }
        }
    }
}

/// Expand a snapshot shorthand such as `@42` against a DuckLake or Delta `base_uri`.
pub fn resolve_snapshot_shorthand(base_uri: &str, right_uri: &str) -> Result<String> {
    let trimmed = right_uri.trim();
    if let Some(snap_raw) = trimmed.strip_prefix('@') {
        if snap_raw.is_empty() {
            return Err(LakeDiffError::InvalidUri {
                uri: right_uri.to_owned(),
                reason: "snapshot shorthand `@` cannot be empty".to_owned(),
            });
        }
        if let Some((delta_target, _)) = parse_delta_uri(base_uri)? {
            return Ok(format!("delta://{delta_target}@{snap_raw}"));
        }
        let parsed = SourceUri::parse(base_uri)?;
        let SourceUri::DuckLake { catalog, table, .. } = parsed else {
            return Err(LakeDiffError::InvalidUri {
                uri: right_uri.to_owned(),
                reason: "snapshot shorthand `@<snap>` requires a DuckLake or Delta left URI"
                    .to_owned(),
            });
        };
        let mut out = format!("ducklake:{catalog}");
        if let Some(tbl) = table {
            out.push('#');
            out.push_str(&tbl);
        }
        out.push('@');
        out.push_str(snap_raw);
        Ok(out)
    } else {
        Ok(trimmed.to_owned())
    }
}

/// Parse an explicit `delta://` URI or auto-detect a local directory containing `_delta_log`
/// (with an optional `@<version>` suffix, e.g. `/path/to/tbl@3`).
///
/// Returns `Ok(Some((target_uri, version)))` when the URI targets a Delta table, or `Ok(None)`
/// when it should be handled by non-Delta URI parsing.
pub fn parse_delta_uri(raw: &str) -> Result<Option<(SourceUri, Option<u64>)>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    if let Some(rest) = trimmed.strip_prefix("delta://") {
        let rest = rest.trim();
        if rest.is_empty() {
            return Err(LakeDiffError::InvalidUri {
                uri: raw.to_owned(),
                reason: "delta:// URI is missing a table path".to_owned(),
            });
        }
        let (base, version) = split_delta_version(raw, rest)?;
        let target = if base.starts_with("s3://")
            || base.starts_with("r2://")
            || base.starts_with("gs://")
            || base.starts_with("az://")
            || base.starts_with("http://")
            || base.starts_with("https://")
            || base.starts_with("file://")
        {
            SourceUri::parse(base)?
        } else {
            let local = base.strip_prefix("localhost/").map_or(base, |_s| {
                // Keep leading slash for `delta://localhost/tmp/tbl`.
                let offset = "localhost".len();
                &base[offset..]
            });
            SourceUri::LocalPath(PathBuf::from(local))
        };
        return Ok(Some((target, version)));
    }

    // Auto-detect local directory (or file://) containing `_delta_log`, with optional `@<version>`.
    let local_str = if let Some(rest) = trimmed.strip_prefix("file://") {
        rest.strip_prefix("localhost").unwrap_or(rest)
    } else if trimmed.contains("://")
        || trimmed.starts_with("ducklake:")
        || trimmed.starts_with("sqlite:")
    {
        return Ok(None);
    } else {
        trimmed
    };

    if local_str.is_empty() {
        return Ok(None);
    }

    let exact_path = Path::new(local_str);
    if exact_path.join("_delta_log").is_dir() {
        return Ok(Some((SourceUri::LocalPath(exact_path.to_path_buf()), None)));
    }

    let (base, version) = split_delta_version(raw, local_str)?;
    if version.is_some() {
        let base_path = Path::new(base);
        if base_path.join("_delta_log").is_dir() {
            return Ok(Some((
                SourceUri::LocalPath(base_path.to_path_buf()),
                version,
            )));
        }
    }

    Ok(None)
}

/// Split an optional `@<u64_version|latest>` suffix from the final path segment.
pub fn split_delta_version<'a>(raw: &str, input: &'a str) -> Result<(&'a str, Option<u64>)> {
    let tail_start = input.rfind('/').map_or(0, |idx| idx + 1);
    let tail = &input[tail_start..];
    let Some(at_pos) = tail.rfind('@') else {
        return Ok((input, None));
    };
    let snap = &tail[at_pos + 1..];
    if snap.is_empty() {
        return Err(LakeDiffError::InvalidUri {
            uri: raw.to_owned(),
            reason: "Delta version selector `@` cannot be empty".to_owned(),
        });
    }
    let base_len = tail_start + at_pos;
    if snap.eq_ignore_ascii_case("latest") {
        return Ok((&input[..base_len], None));
    }
    if snap.bytes().all(|b| b.is_ascii_digit()) {
        let ver = snap.parse::<u64>().map_err(|e| LakeDiffError::InvalidUri {
            uri: raw.to_owned(),
            reason: format!("invalid Delta version `@{snap}`: {e}"),
        })?;
        return Ok((&input[..base_len], Some(ver)));
    }
    // Not a numeric Delta version (e.g. `@v1` in a filename); leave untouched for non-Delta paths.
    if raw.trim().starts_with("delta://") {
        return Err(LakeDiffError::InvalidUri {
            uri: raw.to_owned(),
            reason: format!(
                "invalid Delta version `@{snap}`: expected integer version or `latest`"
            ),
        });
    }
    Ok((input, None))
}

fn parse_ducklake_uri(raw: &str, rest: &str) -> Result<SourceUri> {
    let rest = rest.trim();
    if rest.is_empty() {
        return Err(LakeDiffError::InvalidUri {
            uri: raw.to_owned(),
            reason: "ducklake: URI is missing a catalog path or connection string".to_owned(),
        });
    }

    let (base, snapshot_opt, table) = split_tail_modifiers(raw, rest)?;
    let snapshot = snapshot_opt.unwrap_or_default();

    if let Some(pg) = base
        .strip_prefix("postgres://")
        .or_else(|| base.strip_prefix("postgresql://"))
    {
        if pg.is_empty() {
            return Err(LakeDiffError::InvalidUri {
                uri: raw.to_owned(),
                reason: "PostgreSQL catalog URI is missing connection details".to_owned(),
            });
        }
        return Ok(SourceUri::DuckLake {
            catalog: Box::new(DuckLakeCatalogUri::Postgres(base.to_owned())),
            snapshot,
            table,
        });
    }

    if base.starts_with("sqlite:") {
        let path_str = strip_sqlite_prefix(raw, base)?;
        return Ok(SourceUri::DuckLake {
            catalog: Box::new(DuckLakeCatalogUri::Sqlite(PathBuf::from(path_str))),
            snapshot,
            table,
        });
    }

    for remote_prefix in ["s3://", "r2://", "gs://", "az://", "http://", "https://"] {
        if base.starts_with(remote_prefix) {
            return Err(LakeDiffError::InvalidUri {
                uri: raw.to_owned(),
                reason: format!(
                    "remote object scheme `{remote_prefix}` cannot host a DuckLake catalog file"
                ),
            });
        }
    }

    let local_str = if let Some(file_rest) = base.strip_prefix("file://") {
        let stripped = file_rest.strip_prefix("localhost").unwrap_or(file_rest);
        if stripped.is_empty() {
            return Err(LakeDiffError::InvalidUri {
                uri: raw.to_owned(),
                reason: "ducklake:file:// URI is missing a path".to_owned(),
            });
        }
        stripped
    } else {
        base
    };

    Ok(SourceUri::DuckLake {
        catalog: Box::new(DuckLakeCatalogUri::LocalFile(PathBuf::from(local_str))),
        snapshot,
        table,
    })
}

fn parse_sqlite_uri(raw: &str, trimmed: &str) -> Result<SourceUri> {
    let (base, snapshot_opt, table) = split_tail_modifiers(raw, trimmed)?;
    let path_str = strip_sqlite_prefix(raw, base)?;
    Ok(SourceUri::DuckLake {
        catalog: Box::new(DuckLakeCatalogUri::Sqlite(PathBuf::from(path_str))),
        snapshot: snapshot_opt.unwrap_or_default(),
        table,
    })
}

fn strip_sqlite_prefix<'a>(raw: &str, s: &'a str) -> Result<&'a str> {
    let rest = if let Some(after) = s.strip_prefix("sqlite://") {
        after.strip_prefix("localhost").unwrap_or(after)
    } else if let Some(after) = s.strip_prefix("sqlite:") {
        after
    } else {
        s
    };
    if rest.is_empty() {
        return Err(LakeDiffError::InvalidUri {
            uri: raw.to_owned(),
            reason: "sqlite: URI is missing a database path".to_owned(),
        });
    }
    Ok(rest)
}

fn parse_local_or_ducklake_file(raw: &str, path_str: &str) -> Result<SourceUri> {
    if path_str.starts_with('@') {
        let p = Path::new(path_str);
        if !p.exists() {
            return Err(LakeDiffError::InvalidUri {
                uri: raw.to_owned(),
                reason: "snapshot shorthand `@<snap>` must be paired with a DuckLake catalog URI"
                    .to_owned(),
            });
        }
    }

    let (base, snapshot_opt, table) = split_tail_modifiers(raw, path_str)?;
    let base_path = Path::new(base);
    let is_ducklake_ext = has_ducklake_extension(base_path);
    let is_catalog_magic =
        !base_path.is_dir() && base_path.is_file() && sniffs_as_ducklake_catalog(base_path);

    if (is_ducklake_ext && !base_path.is_dir()) || is_catalog_magic {
        return Ok(SourceUri::DuckLake {
            catalog: Box::new(DuckLakeCatalogUri::LocalFile(base_path.to_path_buf())),
            snapshot: snapshot_opt.unwrap_or_default(),
            table,
        });
    }

    Ok(SourceUri::LocalPath(PathBuf::from(path_str)))
}

fn has_ducklake_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("ducklake")
                || ext.eq_ignore_ascii_case("sqlite")
                || ext.eq_ignore_ascii_case("sqlite3")
                || ext.eq_ignore_ascii_case("db")
        })
}

fn sniffs_as_ducklake_catalog(path: &Path) -> bool {
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut header = [0_u8; 16];
    let Ok(n) = file.read(&mut header) else {
        return false;
    };
    (n == 16 && &header == b"SQLite format 3\0") || (n >= 12 && &header[8..12] == b"DUCK")
}

/// Split optional `#<table>` and `@<snapshot>` modifiers from the tail segment after the last `/`.
fn split_tail_modifiers<'a>(
    raw: &str,
    input: &'a str,
) -> Result<(&'a str, Option<SnapshotSelector>, Option<String>)> {
    let tail_start = input.rfind('/').map_or(0, |idx| idx + 1);
    let prefix = &input[..tail_start];
    let tail = &input[tail_start..];

    let hash_pos = tail.find('#');
    let at_pos = tail.find('@');

    let (base_tail, table_raw, snap_raw) = match (hash_pos, at_pos) {
        (None, None) => (tail, None, None),
        (Some(h), None) => (&tail[..h], Some(&tail[h + 1..]), None),
        (None, Some(a)) => (&tail[..a], None, Some(&tail[a + 1..])),
        (Some(h), Some(a)) if h < a => (&tail[..h], Some(&tail[h + 1..a]), Some(&tail[a + 1..])),
        (Some(h), Some(a)) => (&tail[..a], Some(&tail[h + 1..]), Some(&tail[a + 1..h])),
    };

    if let Some(tbl) = table_raw
        && (tbl.is_empty() || tbl.contains('#') || tbl.contains('@'))
    {
        return Err(LakeDiffError::InvalidUri {
            uri: raw.to_owned(),
            reason: format!("invalid table selector `#{tbl}`"),
        });
    }

    let snapshot = if let Some(snap) = snap_raw {
        if snap.is_empty() || snap.contains('@') || snap.contains('#') {
            return Err(LakeDiffError::InvalidUri {
                uri: raw.to_owned(),
                reason: format!("invalid snapshot selector `@{snap}`"),
            });
        }
        Some(parse_snapshot_selector(raw, snap)?)
    } else {
        None
    };

    let base_len = prefix.len() + base_tail.len();
    Ok((&input[..base_len], snapshot, table_raw.map(str::to_owned)))
}

fn parse_snapshot_selector(raw: &str, snap: &str) -> Result<SnapshotSelector> {
    if snap.eq_ignore_ascii_case("latest") {
        return Ok(SnapshotSelector::Latest);
    }
    if snap.bytes().all(|b| b.is_ascii_digit()) {
        let id = snap.parse::<i64>().map_err(|e| LakeDiffError::InvalidUri {
            uri: raw.to_owned(),
            reason: format!("invalid snapshot id `{snap}`: {e}"),
        })?;
        return Ok(SnapshotSelector::Id(id));
    }
    Ok(SnapshotSelector::Timestamp(snap.to_owned()))
}

fn split_bucket_and_key(raw: &str, rest: &str, kind: &str) -> Result<(String, String)> {
    let trimmed = rest.trim_start_matches('/');
    let (bucket, key) = match trimmed.split_once('/') {
        Some((b, k)) => (b, k.trim_start_matches('/')),
        None => (trimmed, ""),
    };
    if bucket.is_empty() {
        return Err(LakeDiffError::InvalidUri {
            uri: raw.to_owned(),
            reason: format!("missing {kind} name"),
        });
    }
    Ok((bucket.to_owned(), key.to_owned()))
}

/// Resolve a local file or directory into a deterministically sorted list of Parquet files.
///
/// Walks subdirectories recursively, skipping hidden/temp entries starting with `.` or `_`,
/// `*_ $folder$` markers, and non-`.parquet` files.
pub fn resolve_local_parquet_files(path: &Path) -> Result<Vec<PathBuf>> {
    let meta = std::fs::metadata(path)?;
    if meta.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !meta.is_dir() {
        return Err(LakeDiffError::InvalidUri {
            uri: path.display().to_string(),
            reason: "path is neither a file nor a directory".to_owned(),
        });
    }

    let mut files = Vec::new();
    collect_parquet_files_recursive(path, &mut files)?;
    files.sort();

    if files.is_empty() {
        return Err(LakeDiffError::InvalidUri {
            uri: path.display().to_string(),
            reason: "directory contains no .parquet files".to_owned(),
        });
    }
    Ok(files)
}

fn should_skip_dir_entry(name: &str) -> bool {
    name.starts_with('.') || name.starts_with('_') || name.ends_with("_$folder$")
}

fn collect_parquet_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        if let Some(name) = file_name.to_str()
            && should_skip_dir_entry(name)
        {
            continue;
        }
        let entry_path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect_parquet_files_recursive(&entry_path, out)?;
        } else if file_type.is_file()
            && entry_path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("parquet"))
        {
            out.push(entry_path);
        }
    }
    Ok(())
}

/// Extract Hive-style `key=value` partition columns from `file_path` relative to `root_dir`.
///
/// URL-decodes `%XX` sequences and maps `__HIVE_DEFAULT_PARTITION__` to `None`.
#[must_use]
pub fn extract_hive_partitions(root_dir: &Path, file_path: &Path) -> Vec<(String, Option<String>)> {
    let Ok(rel) = file_path.strip_prefix(root_dir) else {
        return Vec::new();
    };
    let Some(parent) = rel.parent() else {
        return Vec::new();
    };

    let mut partitions = Vec::new();
    for component in parent.components() {
        let std::path::Component::Normal(os_str) = component else {
            continue;
        };
        let Some(seg) = os_str.to_str() else {
            continue;
        };
        let Some((key, raw_val)) = seg.split_once('=') else {
            continue;
        };
        if key.is_empty() {
            continue;
        }
        let decoded = percent_decode(raw_val);
        let val = if decoded == "__HIVE_DEFAULT_PARTITION__" {
            None
        } else {
            Some(decoded)
        };
        partitions.push((key.to_owned(), val));
    }
    partitions
}

pub(crate) fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;

    #[test]
    fn parse_local_and_file_uris() {
        assert_eq!(
            SourceUri::parse("/tmp/data.parquet").unwrap(),
            SourceUri::LocalPath(PathBuf::from("/tmp/data.parquet"))
        );
        assert_eq!(
            SourceUri::parse("file:///tmp/data.parquet").unwrap(),
            SourceUri::LocalPath(PathBuf::from("/tmp/data.parquet"))
        );
        assert_eq!(
            SourceUri::parse("file://localhost/tmp/data.parquet").unwrap(),
            SourceUri::LocalPath(PathBuf::from("/tmp/data.parquet"))
        );
        assert_eq!(
            SourceUri::parse("/tmp/dir@v1/data@v2.parquet").unwrap(),
            SourceUri::LocalPath(PathBuf::from("/tmp/dir@v1/data@v2.parquet"))
        );
    }

    #[test]
    fn parse_ducklake_and_sqlite_uris() {
        assert_eq!(
            SourceUri::parse("ducklake:/tmp/lake.ducklake@42").unwrap(),
            SourceUri::DuckLake {
                catalog: Box::new(DuckLakeCatalogUri::LocalFile(PathBuf::from(
                    "/tmp/lake.ducklake"
                ))),
                snapshot: SnapshotSelector::Id(42),
                table: None,
            }
        );

        assert_eq!(
            SourceUri::parse(
                "ducklake:sqlite:///tmp/cat.sqlite#analytics.metrics@2026-01-01T00:00:00Z"
            )
            .unwrap(),
            SourceUri::DuckLake {
                catalog: Box::new(DuckLakeCatalogUri::Sqlite(PathBuf::from("/tmp/cat.sqlite"))),
                snapshot: SnapshotSelector::Timestamp("2026-01-01T00:00:00Z".to_owned()),
                table: Some("analytics.metrics".to_owned()),
            }
        );

        assert_eq!(
            SourceUri::parse("sqlite:/tmp/cat.sqlite@latest#orders").unwrap(),
            SourceUri::DuckLake {
                catalog: Box::new(DuckLakeCatalogUri::Sqlite(PathBuf::from("/tmp/cat.sqlite"))),
                snapshot: SnapshotSelector::Latest,
                table: Some("orders".to_owned()),
            }
        );

        assert_eq!(
            SourceUri::parse("file:///tmp/dir@1/lake.ducklake@7").unwrap(),
            SourceUri::DuckLake {
                catalog: Box::new(DuckLakeCatalogUri::LocalFile(PathBuf::from(
                    "/tmp/dir@1/lake.ducklake"
                ))),
                snapshot: SnapshotSelector::Id(7),
                table: None,
            }
        );

        assert_eq!(
            SourceUri::parse("/tmp/my.db@3").unwrap(),
            SourceUri::DuckLake {
                catalog: Box::new(DuckLakeCatalogUri::LocalFile(PathBuf::from("/tmp/my.db"))),
                snapshot: SnapshotSelector::Id(3),
                table: None,
            }
        );

        assert_eq!(
            SourceUri::parse("ducklake:postgres://user:pass@host:5432/db@9#events").unwrap(),
            SourceUri::DuckLake {
                catalog: Box::new(DuckLakeCatalogUri::Postgres(
                    "postgres://user:pass@host:5432/db".to_owned()
                )),
                snapshot: SnapshotSelector::Id(9),
                table: Some("events".to_owned()),
            }
        );
    }

    #[test]
    fn resolve_shorthand_expands_against_left_ducklake_uri() {
        let expanded =
            resolve_snapshot_shorthand("ducklake:/tmp/lake.ducklake#orders@41", "@42").unwrap();
        assert_eq!(expanded, "ducklake:/tmp/lake.ducklake#orders@42");
    }

    #[test]
    fn parse_cloud_and_http_uris() {
        let s3 = SourceUri::parse("s3://my-bucket/path/to/file.parquet").unwrap();
        assert!(matches!(
            s3,
            SourceUri::S3 { ref bucket, ref key, .. }
                if bucket == "my-bucket" && key == "path/to/file.parquet"
        ));

        let r2 = SourceUri::parse("r2://lake-bucket/prefix/part-0.parquet").unwrap();
        assert!(matches!(
            r2,
            SourceUri::R2 { ref bucket, ref key, .. }
                if bucket == "lake-bucket" && key == "prefix/part-0.parquet"
        ));

        assert_eq!(
            SourceUri::parse("gs://gcs-bucket/dir/a.parquet").unwrap(),
            SourceUri::Gcs {
                bucket: "gcs-bucket".to_owned(),
                key: "dir/a.parquet".to_owned(),
            }
        );

        assert_eq!(
            SourceUri::parse("az://my-container/dir/a.parquet").unwrap(),
            SourceUri::Azure {
                container: "my-container".to_owned(),
                key: "dir/a.parquet".to_owned(),
            }
        );

        assert_eq!(
            SourceUri::parse("https://example.com/data.parquet").unwrap(),
            SourceUri::Http {
                url: "https://example.com/data.parquet".to_owned(),
            }
        );
    }

    #[test]
    fn parse_invalid_uris() {
        assert!(SourceUri::parse("").is_err());
        assert!(SourceUri::parse("s3://").is_err());
        assert!(SourceUri::parse("r2://").is_err());
        assert!(SourceUri::parse("ftp://host/file.parquet").is_err());
        assert!(SourceUri::parse("ducklake:").is_err());
        assert!(SourceUri::parse("ducklake:/tmp/a.ducklake@").is_err());
        assert!(SourceUri::parse("ducklake:/tmp/a.ducklake#").is_err());
        assert!(matches!(
            SourceUri::parse("postgres://localhost/db"),
            Err(LakeDiffError::Unsupported(_))
        ));
    }

    #[test]
    fn resolve_directory_sorted() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("b.parquet"), b"x").unwrap();
        std::fs::write(dir.path().join("a.parquet"), b"x").unwrap();
        std::fs::write(dir.path().join("ignore.txt"), b"x").unwrap();

        let files = resolve_local_parquet_files(dir.path()).unwrap();
        assert_eq!(
            files,
            vec![dir.path().join("a.parquet"), dir.path().join("b.parquet")]
        );
    }

    #[test]
    fn resolve_directory_recursive_skips_hidden_and_markers() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("year=2026");
        let sub_m1 = sub.join("month=01");
        let sub_m2 = sub.join("month=02");
        let hidden = dir.path().join(".hidden");
        let temp_dir = dir.path().join("_temporary");
        let delta_log = dir.path().join("_delta_log");
        let marker_dir = dir.path().join("sub_$folder$");
        std::fs::create_dir_all(&sub_m1).unwrap();
        std::fs::create_dir_all(&sub_m2).unwrap();
        std::fs::create_dir_all(&hidden).unwrap();
        std::fs::create_dir_all(&temp_dir).unwrap();
        std::fs::create_dir_all(&delta_log).unwrap();
        std::fs::create_dir_all(&marker_dir).unwrap();

        std::fs::write(dir.path().join("_SUCCESS"), b"").unwrap();
        std::fs::write(dir.path().join("_committed_123"), b"").unwrap();
        std::fs::write(dir.path().join("_metadata.parquet"), b"x").unwrap();
        std::fs::write(dir.path().join(".DS_Store"), b"").unwrap();
        std::fs::write(hidden.join("skip.parquet"), b"x").unwrap();
        std::fs::write(temp_dir.join("skip_tmp.parquet"), b"x").unwrap();
        std::fs::write(delta_log.join("0000.checkpoint.parquet"), b"x").unwrap();
        std::fs::write(marker_dir.join("skip2.parquet"), b"x").unwrap();
        std::fs::write(sub_m2.join("part-0.parquet"), b"x").unwrap();
        std::fs::write(sub_m1.join("part-1.parquet"), b"x").unwrap();

        let files = resolve_local_parquet_files(dir.path()).unwrap();
        assert_eq!(
            files,
            vec![sub_m1.join("part-1.parquet"), sub_m2.join("part-0.parquet")]
        );
    }

    #[test]
    fn extract_hive_partitions_decodes_and_handles_default() {
        let root = Path::new("/data/lake/events");
        let file = Path::new(
            "/data/lake/events/year=2026/region=us%2Deast/bucket=__HIVE_DEFAULT_PARTITION__/part-0.parquet",
        );
        let parts = extract_hive_partitions(root, file);
        assert_eq!(
            parts,
            vec![
                ("year".to_owned(), Some("2026".to_owned())),
                ("region".to_owned(), Some("us-east".to_owned())),
                ("bucket".to_owned(), None),
            ]
        );
    }

    #[test]
    fn parse_delta_uris_and_auto_detect() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("_delta_log")).unwrap();

        let (target, ver) = parse_delta_uri(dir.path().to_str().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(target, SourceUri::LocalPath(dir.path().to_path_buf()));
        assert_eq!(ver, None);

        let with_ver = format!("{}@3", dir.path().display());
        let (target, ver) = parse_delta_uri(&with_ver).unwrap().unwrap();
        assert_eq!(target, SourceUri::LocalPath(dir.path().to_path_buf()));
        assert_eq!(ver, Some(3));

        let (target, ver) = parse_delta_uri("delta:///tmp/my_tbl@7").unwrap().unwrap();
        assert_eq!(target, SourceUri::LocalPath(PathBuf::from("/tmp/my_tbl")));
        assert_eq!(ver, Some(7));

        let (target, ver) = parse_delta_uri("delta://s3://my-bucket/delta/tbl@12")
            .unwrap()
            .unwrap();
        assert!(matches!(
            target,
            SourceUri::S3 { ref bucket, ref key, .. } if bucket == "my-bucket" && key == "delta/tbl"
        ));
        assert_eq!(ver, Some(12));

        let expanded = resolve_snapshot_shorthand("delta:///tmp/my_tbl@0", "@1").unwrap();
        assert_eq!(expanded, "delta:///tmp/my_tbl@1");
    }
}
