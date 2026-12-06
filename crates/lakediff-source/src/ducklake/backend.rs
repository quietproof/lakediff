use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use lakediff_core::{LakeDiffError, Result};
use rusqlite::{Connection, OpenFlags, types::ValueRef};

use crate::uri::DuckLakeCatalogUri;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CatalogKind {
    Sqlite,
    DuckDb,
}

/// Typed cell returned from a SQLite (`rusqlite`) DuckLake catalog query.
#[derive(Debug, Clone)]
pub(crate) enum CatalogCell {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Blob(Vec<u8>),
}

impl CatalogCell {
    pub(crate) fn as_i64(&self) -> Result<Option<i64>> {
        match self {
            Self::Null => Ok(None),
            Self::Int(v) => Ok(Some(*v)),
            Self::Text(s) => {
                let t = s.trim();
                if t.is_empty() {
                    return Ok(None);
                }
                t.parse::<i64>()
                    .map(Some)
                    .map_err(|e| LakeDiffError::External(format!("expected i64, got `{s}`: {e}")))
            }
            other => Err(LakeDiffError::External(format!(
                "expected integer catalog cell, got {other:?}"
            ))),
        }
    }

    pub(crate) fn as_u64(&self) -> Result<Option<u64>> {
        match self {
            Self::Null => Ok(None),
            Self::Int(v) => u64::try_from(*v)
                .map(Some)
                .map_err(|_| LakeDiffError::External(format!("negative integer {v} for u64"))),
            Self::Text(s) => s
                .trim()
                .parse::<u64>()
                .map(Some)
                .map_err(|e| LakeDiffError::External(format!("expected u64, got `{s}`: {e}"))),
            other => Err(LakeDiffError::External(format!(
                "expected unsigned integer catalog cell, got {other:?}"
            ))),
        }
    }

    pub(crate) fn as_bool(&self) -> Result<Option<bool>> {
        match self {
            Self::Null => Ok(None),
            Self::Int(v) => Ok(Some(*v != 0)),
            Self::Text(s) => parse_bool_str(s).map(Some),
            other => Err(LakeDiffError::External(format!(
                "expected boolean catalog cell, got {other:?}"
            ))),
        }
    }

    /// Reads a column the DuckLake spec always populates; NULL is a corrupt catalog.
    pub(crate) fn req_i64(&self, at: RowAt<'_>, column: &str) -> Result<i64> {
        self.as_i64()?.ok_or_else(|| at.null_error(column))
    }

    /// Like [`Self::req_i64`] for non-negative counts.
    pub(crate) fn req_u64(&self, at: RowAt<'_>, column: &str) -> Result<u64> {
        self.as_u64()?.ok_or_else(|| at.null_error(column))
    }

    /// Like [`Self::req_i64`] for names and paths.
    pub(crate) fn req_string(&self, at: RowAt<'_>, column: &str) -> Result<String> {
        self.to_opt_string()?.ok_or_else(|| at.null_error(column))
    }

    pub(crate) fn to_opt_string(&self) -> Result<Option<String>> {
        match self {
            Self::Null => Ok(None),
            Self::Text(s) => Ok(Some(s.clone())),
            Self::Int(v) => Ok(Some(v.to_string())),
            Self::Float(v) => Ok(Some(v.to_string())),
            Self::Blob(bytes) => String::from_utf8(bytes.clone())
                .map(Some)
                .map_err(|e| LakeDiffError::External(format!("non-UTF8 blob as string: {e}"))),
        }
    }
}

/// Locates a catalog result row (`table`, 0-based `row` in query order) for error messages.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowAt<'a> {
    pub(crate) table: &'a str,
    pub(crate) row: usize,
}

impl RowAt<'_> {
    fn null_error(self, column: &str) -> LakeDiffError {
        LakeDiffError::External(format!(
            "corrupt DuckLake catalog: {}.{column} is NULL (result row {}); the spec requires a value",
            self.table, self.row
        ))
    }
}

fn parse_bool_str(raw: &str) -> Result<bool> {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("true") || t == "1" || t.eq_ignore_ascii_case("t") {
        Ok(true)
    } else if t.eq_ignore_ascii_case("false") || t == "0" || t.eq_ignore_ascii_case("f") {
        Ok(false)
    } else {
        Err(LakeDiffError::External(format!(
            "invalid boolean value `{raw}`"
        )))
    }
}

/// Sniff the first 16 bytes of a local catalog file to distinguish SQLite vs `.ducklake` (`DUCK`).
pub(crate) fn sniff_catalog_kind(path: &Path, uri_display: &str) -> Result<CatalogKind> {
    let meta = std::fs::metadata(path).map_err(|e| LakeDiffError::InvalidUri {
        uri: uri_display.to_owned(),
        reason: format!("cannot open catalog `{}`: {e}", path.display()),
    })?;
    if !meta.is_file() {
        return Err(LakeDiffError::InvalidUri {
            uri: uri_display.to_owned(),
            reason: format!("catalog path `{}` is not a file", path.display()),
        });
    }

    let mut file = std::fs::File::open(path)?;
    let mut buf = [0_u8; 16];
    let n = file.read(&mut buf)?;

    if n == 16 && &buf == b"SQLite format 3\0" {
        return Ok(CatalogKind::Sqlite);
    }
    if n >= 12 && &buf[8..12] == b"DUCK" {
        return Ok(CatalogKind::DuckDb);
    }

    Err(LakeDiffError::InvalidUri {
        uri: uri_display.to_owned(),
        reason: format!(
            "unrecognized DuckLake catalog header in `{}` (expected SQLite DuckLake catalog)",
            path.display()
        ),
    })
}

/// Read-only SQLite DuckLake catalog backend (`rusqlite`).
#[derive(Clone)]
pub(crate) struct CatalogBackend {
    path: PathBuf,
    conn: Arc<Mutex<Connection>>,
}

impl CatalogBackend {
    pub(crate) fn open(uri: &DuckLakeCatalogUri, uri_display: &str) -> Result<Self> {
        match uri {
            DuckLakeCatalogUri::Postgres(_) => Err(LakeDiffError::Unsupported(
                "PostgreSQL DuckLake catalogs are deferred to Milestone M3".to_owned(),
            )),
            DuckLakeCatalogUri::Sqlite(path) => {
                let kind = sniff_catalog_kind(path, uri_display)?;
                match kind {
                    CatalogKind::Sqlite => open_sqlite_backend(path),
                    CatalogKind::DuckDb => Err(LakeDiffError::Unsupported(format!(
                        "native DuckDB-format `.ducklake` catalog `{}` is not supported; use a SQLite DuckLake catalog (or PostgreSQL in M3)",
                        path.display()
                    ))),
                }
            }
            DuckLakeCatalogUri::LocalFile(path) => match sniff_catalog_kind(path, uri_display)? {
                CatalogKind::Sqlite => open_sqlite_backend(path),
                CatalogKind::DuckDb => Err(LakeDiffError::Unsupported(format!(
                    "native DuckDB-format `.ducklake` catalog `{}` is not supported; use a SQLite DuckLake catalog (or PostgreSQL in M3)",
                    path.display()
                ))),
            },
        }
    }

    pub(crate) fn catalog_path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn table_exists(&self, table: &str) -> Result<bool> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| LakeDiffError::External("sqlite connection mutex poisoned".to_owned()))?;
        let mut stmt = guard
            .prepare(
                "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?1 LIMIT 1",
            )
            .map_err(|e| LakeDiffError::External(format!("sqlite prepare failed: {e}")))?;
        let exists = stmt
            .query_row([table], |_| Ok(true))
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other),
            })
            .map_err(|e| LakeDiffError::External(format!("sqlite query failed: {e}")))?
            .is_some();
        Ok(exists)
    }

    pub(crate) fn table_columns(&self, table: &str) -> Result<Vec<(String, String)>> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| LakeDiffError::External("sqlite connection mutex poisoned".to_owned()))?;
        let sql = format!("PRAGMA table_info({})", quote_ident(table));
        let mut stmt = guard
            .prepare(&sql)
            .map_err(|e| LakeDiffError::External(format!("sqlite PRAGMA failed: {e}")))?;
        let mapped = stmt
            .query_map([], |row| {
                let name: String = row.get(1)?;
                let ty: String = row.get(2)?;
                Ok((name, ty))
            })
            .map_err(|e| LakeDiffError::External(format!("sqlite PRAGMA map failed: {e}")))?;
        let mut out = Vec::new();
        for item in mapped {
            out.push(
                item.map_err(|e| {
                    LakeDiffError::External(format!("sqlite PRAGMA row failed: {e}"))
                })?,
            );
        }
        Ok(out)
    }

    pub(crate) fn query_named(
        &self,
        sql: &str,
        col_names: &[&str],
    ) -> Result<Vec<Vec<CatalogCell>>> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| LakeDiffError::External("sqlite connection mutex poisoned".to_owned()))?;
        let mut stmt = guard
            .prepare(sql)
            .map_err(|e| LakeDiffError::External(format!("sqlite prepare `{sql}`: {e}")))?;
        let mut rows = stmt
            .query([])
            .map_err(|e| LakeDiffError::External(format!("sqlite query `{sql}`: {e}")))?;
        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|e| LakeDiffError::External(format!("sqlite row `{sql}`: {e}")))?
        {
            let mut cells = Vec::with_capacity(col_names.len());
            for idx in 0..col_names.len() {
                let val_ref = row.get_ref(idx).map_err(|e| {
                    LakeDiffError::External(format!("sqlite cell {idx} `{sql}`: {e}"))
                })?;
                cells.push(sqlite_value_to_cell(val_ref));
            }
            out.push(cells);
        }
        Ok(out)
    }
}

fn open_sqlite_backend(path: &Path) -> Result<CatalogBackend> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags).map_err(|e| {
        LakeDiffError::External(format!(
            "failed to open SQLite DuckLake catalog `{}`: {e}",
            path.display()
        ))
    })?;
    Ok(CatalogBackend {
        path: path.to_path_buf(),
        conn: Arc::new(Mutex::new(conn)),
    })
}

fn sqlite_value_to_cell(val: ValueRef<'_>) -> CatalogCell {
    match val {
        ValueRef::Null => CatalogCell::Null,
        ValueRef::Integer(i) => CatalogCell::Int(i),
        ValueRef::Real(f) => CatalogCell::Float(f),
        ValueRef::Text(bytes) => CatalogCell::Text(String::from_utf8_lossy(bytes).into_owned()),
        ValueRef::Blob(bytes) => CatalogCell::Blob(bytes.to_vec()),
    }
}

pub(crate) fn quote_ident(ident: &str) -> String {
    format!("\"{}\"", ident.replace('"', "\"\""))
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;

    #[test]
    fn sniff_invalid_header_returns_invalid_uri() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("bad.ducklake");
        std::fs::write(&p, b"not a valid catalog header").unwrap();
        let err = sniff_catalog_kind(&p, "bad.ducklake").unwrap_err();
        assert!(matches!(err, LakeDiffError::InvalidUri { .. }));
    }

    #[test]
    fn native_duckdb_header_returns_unsupported() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("native.ducklake");
        let mut header = [0_u8; 16];
        header[8..12].copy_from_slice(b"DUCK");
        std::fs::write(&p, header).unwrap();

        let err = match CatalogBackend::open(
            &DuckLakeCatalogUri::LocalFile(p.clone()),
            "native.ducklake",
        ) {
            Ok(_) => panic!("expected Unsupported error for DUCK header"),
            Err(e) => e,
        };
        assert!(matches!(err, LakeDiffError::Unsupported(_)));
    }
}
