use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_buffer::i256;
use arrow_schema::{DataType, Field, Fields, IntervalUnit, Schema, SchemaRef, TimeUnit};
use lakediff_core::canonical::TzKind;
use lakediff_core::hasher::DefaultScalar;
use lakediff_core::{LakeDiffError, Result};

use crate::ducklake::backend::{CatalogBackend, RowAt};
use crate::traits::DuckLakeFileColumnStat;
use crate::uri::SnapshotSelector;

pub(crate) const PARQUET_FIELD_ID_KEY: &str = "PARQUET:field_id";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DuckLakeVersion {
    V1_0,
    V1_1,
}

impl DuckLakeVersion {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::V1_0 => "1.0",
            Self::V1_1 => "1.1",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CatalogMetadata {
    pub(crate) version: DuckLakeVersion,
    pub(crate) data_path: String,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedSnapshot {
    pub(crate) snapshot_id: i64,
    pub(crate) schema_version: i64,
    pub(crate) next_file_id: i64,
    pub(crate) is_latest: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct DuckLakeColumn {
    pub(crate) column_id: i64,
    pub(crate) column_name: String,
    pub(crate) column_type: String,
    pub(crate) initial_default: Option<String>,
    pub(crate) nulls_allowed: bool,
    pub(crate) parent_column: Option<i64>,
}

#[derive(Debug, Clone)]
pub(crate) struct DuckLakeDataFile {
    pub(crate) data_file_id: i64,
    pub(crate) resolved_path: String,
    pub(crate) record_count: u64,
    pub(crate) file_size_bytes: Option<u64>,
    pub(crate) row_id_start: Option<i64>,
    pub(crate) mapping_id: Option<i64>,
    pub(crate) partial_max: Option<i64>,
}

#[derive(Debug, Clone)]
pub(crate) struct DuckLakeDeleteFile {
    pub(crate) delete_file_id: i64,
    pub(crate) data_file_id: i64,
    pub(crate) begin_snapshot: i64,
    pub(crate) resolved_path: String,
    pub(crate) format: String,
    pub(crate) partial_max: Option<i64>,
}

#[derive(Debug, Clone)]
pub(crate) struct DuckLakeNameMappingEntry {
    pub(crate) mapping_id: i64,
    pub(crate) source_name: String,
    pub(crate) target_field_id: i64,
    pub(crate) parent_column: Option<i64>,
}

#[derive(Debug, Clone)]
pub(crate) struct DuckLakeInlinedTableRef {
    pub(crate) table_name: String,
    pub(crate) schema_version: i64,
}

#[derive(Debug, Clone)]
pub(crate) struct DuckLakeInlinedDelete {
    pub(crate) file_id: i64,
    pub(crate) row_id: i64,
}

pub(crate) struct LoadedCatalog {
    pub(crate) metadata: CatalogMetadata,
    pub(crate) snapshot: ResolvedSnapshot,
    pub(crate) schema_name: String,
    pub(crate) table_name: String,
    pub(crate) table_id: i64,
    pub(crate) top_columns: Vec<DuckLakeColumn>,
    pub(crate) children_by_parent: HashMap<i64, Vec<DuckLakeColumn>>,
    pub(crate) arrow_schema: SchemaRef,
    pub(crate) initial_defaults: BTreeMap<String, DefaultScalar>,
    pub(crate) column_ids: BTreeMap<String, i64>,
    pub(crate) data_files: Vec<DuckLakeDataFile>,
    pub(crate) delete_files: Vec<DuckLakeDeleteFile>,
    pub(crate) name_mappings: Vec<DuckLakeNameMappingEntry>,
    pub(crate) inlined_tables: Vec<DuckLakeInlinedTableRef>,
    pub(crate) inlined_deletes: Vec<DuckLakeInlinedDelete>,
    pub(crate) file_column_stats: Vec<DuckLakeFileColumnStat>,
    pub(crate) schema_versions: HashMap<i64, i64>,
}

pub(crate) fn load_catalog(
    backend: &CatalogBackend,
    uri_display: &str,
    snapshot_selector: &SnapshotSelector,
    table_selector: Option<&str>,
) -> Result<LoadedCatalog> {
    let metadata = load_catalog_metadata(backend, uri_display)?;
    let snapshot = resolve_snapshot(backend, uri_display, snapshot_selector)?;
    let s = snapshot.snapshot_id;

    let (schema_id, schema_name, schema_base, table_id, table_name, table_base) =
        resolve_schema_and_table(backend, uri_display, s, &metadata.data_path, table_selector)?;

    let (top_columns, children_by_parent) = load_columns(backend, table_id, s)?;

    let mut fields = Vec::with_capacity(top_columns.len());
    let mut initial_defaults = BTreeMap::new();
    let mut column_ids = BTreeMap::new();
    for col in &top_columns {
        let field = column_to_arrow_field(col, &children_by_parent)?;
        let default_scalar = parse_initial_default_scalar(col, &children_by_parent)?;
        initial_defaults.insert(col.column_name.clone(), default_scalar);
        column_ids.insert(col.column_name.clone(), col.column_id);
        fields.push(Arc::new(field));
    }
    let arrow_schema = Arc::new(Schema::new(fields));

    let _ = schema_id;
    let _ = schema_base;

    let data_files = load_data_files(backend, table_id, s, &table_base)?;
    let delete_files = load_delete_files(backend, table_id, s, &table_base)?;
    let name_mappings = load_name_mappings(backend, &data_files)?;
    let inlined_tables = load_inlined_tables(backend, table_id)?;
    let inlined_deletes = load_inlined_deletes(backend, table_id, s)?;
    let file_column_stats = load_file_column_stats(backend, table_id, &data_files)?;
    let schema_versions = load_schema_versions(backend, table_id)?;

    Ok(LoadedCatalog {
        metadata,
        snapshot,
        schema_name,
        table_name,
        table_id,
        top_columns,
        children_by_parent,
        arrow_schema,
        initial_defaults,
        column_ids,
        data_files,
        delete_files,
        name_mappings,
        inlined_tables,
        inlined_deletes,
        file_column_stats,
        schema_versions,
    })
}

fn load_catalog_metadata(backend: &CatalogBackend, uri_display: &str) -> Result<CatalogMetadata> {
    let rows = backend.query_named(
        "SELECT \"key\", \"value\", \"scope\", \"scope_id\" FROM ducklake_metadata",
        &["key", "value", "scope", "scope_id"],
    )?;

    let mut version_str: Option<String> = None;
    let mut raw_data_path: Option<String> = None;
    let mut encrypted = false;

    for row in rows {
        let key = row[0].to_opt_string()?.unwrap_or_default();
        let value = row[1].to_opt_string()?.unwrap_or_default();
        let scope = row[2].to_opt_string()?;
        let is_global = scope.as_deref().is_none_or(|s| s.trim().is_empty());
        if !is_global {
            continue;
        }
        match key.as_str() {
            "version" => version_str = Some(value),
            "data_path" => raw_data_path = Some(value),
            "encrypted" if value.trim().eq_ignore_ascii_case("true") || value.trim() == "1" => {
                encrypted = true;
            }
            _ => {}
        }
    }

    if encrypted {
        return Err(LakeDiffError::Unsupported(
            "encrypted DuckLake catalogs (`encrypted = 'true'`) are not supported".to_owned(),
        ));
    }

    let version = match version_str.as_deref().map(str::trim) {
        Some("1.0") => DuckLakeVersion::V1_0,
        Some("1.1") => DuckLakeVersion::V1_1,
        Some(other) => {
            return Err(LakeDiffError::Unsupported(format!(
                "unsupported DuckLake catalog version `{other}` (expected 1.0 or 1.1)"
            )));
        }
        None => {
            return Err(LakeDiffError::InvalidUri {
                uri: uri_display.to_owned(),
                reason: "missing `version` key in ducklake_metadata".to_owned(),
            });
        }
    };

    let data_path = resolve_catalog_data_path(
        backend.catalog_path(),
        raw_data_path.as_deref().unwrap_or(""),
    );

    Ok(CatalogMetadata { version, data_path })
}

fn resolve_catalog_data_path(catalog_path: &Path, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return catalog_path
            .parent()
            .map(|p| ensure_trailing_slash(&p.to_string_lossy()))
            .unwrap_or_default();
    }

    if is_remote_uri(trimmed) {
        return ensure_trailing_slash(trimmed);
    }

    let local_raw = if let Some(after) = trimmed.strip_prefix("file://") {
        after.strip_prefix("localhost").unwrap_or(after)
    } else {
        trimmed
    };

    let p = Path::new(local_raw);
    if p.is_absolute() {
        return ensure_trailing_slash(local_raw);
    }

    if let Some(parent) = catalog_path.parent() {
        let joined = parent.join(p);
        if joined.exists() {
            return ensure_trailing_slash(&joined.to_string_lossy());
        }
    }
    if p.exists() {
        return ensure_trailing_slash(&p.to_string_lossy());
    }
    catalog_path
        .parent()
        .map(|parent| ensure_trailing_slash(&parent.join(p).to_string_lossy()))
        .unwrap_or_else(|| ensure_trailing_slash(local_raw))
}

fn resolve_snapshot(
    backend: &CatalogBackend,
    uri_display: &str,
    selector: &SnapshotSelector,
) -> Result<ResolvedSnapshot> {
    let sql = "SELECT snapshot_id, snapshot_time, schema_version, next_catalog_id, next_file_id FROM ducklake_snapshot ORDER BY snapshot_id DESC";
    let rows = backend.query_named(
        sql,
        &[
            "snapshot_id",
            "snapshot_time",
            "schema_version",
            "next_catalog_id",
            "next_file_id",
        ],
    )?;

    if rows.is_empty() {
        return Err(LakeDiffError::InvalidUri {
            uri: uri_display.to_owned(),
            reason: "DuckLake catalog contains no snapshots".to_owned(),
        });
    }

    let mut snapshots = Vec::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        let at = RowAt {
            table: "ducklake_snapshot",
            row: i,
        };
        let snapshot_id = row[0].req_i64(at, "snapshot_id")?;
        let snapshot_time = row[1].to_opt_string()?.unwrap_or_default();
        let schema_version = row[2].req_i64(at, "schema_version")?;
        let next_file_id = row[4].req_i64(at, "next_file_id")?;
        snapshots.push((snapshot_id, snapshot_time, schema_version, next_file_id));
    }

    let max_snapshot_id = snapshots[0].0;

    let chosen = match selector {
        SnapshotSelector::Latest => &snapshots[0],
        SnapshotSelector::Id(target_id) => snapshots
            .iter()
            .find(|(id, _, _, _)| id == target_id)
            .ok_or_else(|| LakeDiffError::InvalidUri {
            uri: uri_display.to_owned(),
            reason: format!("snapshot id `{target_id}` not found in ducklake_snapshot"),
        })?,
        SnapshotSelector::Timestamp(ts_raw) => {
            let target_ns =
                parse_timestamp_to_utc_ns(ts_raw).map_err(|reason| LakeDiffError::InvalidUri {
                    uri: uri_display.to_owned(),
                    reason: format!("invalid snapshot timestamp `@{ts_raw}`: {reason}"),
                })?;
            let mut found = None;
            for snap in &snapshots {
                let snap_ns = parse_timestamp_to_utc_ns(&snap.1).map_err(|e| {
                    LakeDiffError::External(format!(
                        "invalid ducklake_snapshot.snapshot_time `{}`: {e}",
                        snap.1
                    ))
                })?;
                if snap_ns <= target_ns {
                    found = Some(snap);
                    break;
                }
            }
            found.ok_or_else(|| LakeDiffError::InvalidUri {
                uri: uri_display.to_owned(),
                reason: format!("no snapshot exists at or before `{ts_raw}`"),
            })?
        }
    };

    Ok(ResolvedSnapshot {
        snapshot_id: chosen.0,
        schema_version: chosen.2,
        next_file_id: chosen.3,
        is_latest: chosen.0 == max_snapshot_id,
    })
}

fn resolve_schema_and_table(
    backend: &CatalogBackend,
    uri_display: &str,
    s: i64,
    data_path: &str,
    table_selector: Option<&str>,
) -> Result<(i64, String, String, i64, String, String)> {
    let schema_sql = format!(
        "SELECT schema_id, schema_name, path, path_is_relative FROM ducklake_schema WHERE {s} >= begin_snapshot AND ({s} < end_snapshot OR end_snapshot IS NULL) ORDER BY schema_id ASC"
    );
    let schema_rows = backend.query_named(
        &schema_sql,
        &["schema_id", "schema_name", "path", "path_is_relative"],
    )?;

    let mut schemas_by_id: HashMap<i64, (String, String)> = HashMap::new();
    for (i, row) in schema_rows.into_iter().enumerate() {
        let at = RowAt {
            table: "ducklake_schema",
            row: i,
        };
        let schema_id = row[0].req_i64(at, "schema_id")?;
        let schema_name = row[1].req_string(at, "schema_name")?;
        let path_opt = row[2].to_opt_string()?;
        let is_rel = row[3].as_bool()?.unwrap_or(true);
        let resolved_schema_path =
            match path_opt.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
                Some(p) if is_rel => join_path_or_uri(data_path, p),
                Some(p) => ensure_trailing_slash(p),
                None => data_path.to_owned(),
            };
        schemas_by_id.insert(schema_id, (schema_name, resolved_schema_path));
    }

    let table_sql = format!(
        "SELECT table_id, schema_id, table_name, path, path_is_relative FROM ducklake_table WHERE {s} >= begin_snapshot AND ({s} < end_snapshot OR end_snapshot IS NULL) ORDER BY table_id ASC"
    );
    let table_rows = backend.query_named(
        &table_sql,
        &[
            "table_id",
            "schema_id",
            "table_name",
            "path",
            "path_is_relative",
        ],
    )?;

    struct ActiveTable {
        schema_id: i64,
        schema_name: String,
        schema_base: String,
        table_id: i64,
        table_name: String,
        table_base: String,
    }

    let mut active_tables = Vec::new();
    for (i, row) in table_rows.into_iter().enumerate() {
        let at = RowAt {
            table: "ducklake_table",
            row: i,
        };
        let table_id = row[0].req_i64(at, "table_id")?;
        let schema_id = row[1].req_i64(at, "schema_id")?;
        let Some((schema_name, schema_base)) = schemas_by_id.get(&schema_id) else {
            continue;
        };
        let table_name = row[2].req_string(at, "table_name")?;
        let path_opt = row[3].to_opt_string()?;
        let is_rel = row[4].as_bool()?.unwrap_or(true);
        let table_base = match path_opt.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
            Some(p) if is_rel => join_path_or_uri(schema_base, p),
            Some(p) => ensure_trailing_slash(p),
            None => schema_base.clone(),
        };
        active_tables.push(ActiveTable {
            schema_id,
            schema_name: schema_name.clone(),
            schema_base: schema_base.clone(),
            table_id,
            table_name,
            table_base,
        });
    }

    let available_list = || -> String {
        if active_tables.is_empty() {
            "none".to_owned()
        } else {
            active_tables
                .iter()
                .map(|t| format!("{}.{}", t.schema_name, t.table_name))
                .collect::<Vec<_>>()
                .join(", ")
        }
    };

    let selected = match table_selector {
        None => {
            if active_tables.len() == 1 {
                &active_tables[0]
            } else if active_tables.is_empty() {
                return Err(LakeDiffError::InvalidUri {
                    uri: uri_display.to_owned(),
                    reason: format!("no active tables found at snapshot {s}"),
                });
            } else {
                return Err(LakeDiffError::InvalidUri {
                    uri: uri_display.to_owned(),
                    reason: format!(
                        "multiple active tables at snapshot {s} ({}); select one with `#<schema>.<table>`",
                        available_list()
                    ),
                });
            }
        }
        Some(sel) => {
            if let Some((sch_sel, tbl_sel)) = sel.split_once('.') {
                active_tables
                    .iter()
                    .find(|t| t.schema_name == sch_sel && t.table_name == tbl_sel)
                    .or_else(|| {
                        active_tables.iter().find(|t| {
                            t.schema_name.eq_ignore_ascii_case(sch_sel)
                                && t.table_name.eq_ignore_ascii_case(tbl_sel)
                        })
                    })
                    .ok_or_else(|| LakeDiffError::InvalidUri {
                        uri: uri_display.to_owned(),
                        reason: format!(
                            "table `{sel}` not found at snapshot {s} (available: {})",
                            available_list()
                        ),
                    })?
            } else {
                let exact: Vec<&ActiveTable> = active_tables
                    .iter()
                    .filter(|t| t.table_name == sel)
                    .collect();
                let candidates: Vec<&ActiveTable> = if exact.is_empty() {
                    active_tables
                        .iter()
                        .filter(|t| t.table_name.eq_ignore_ascii_case(sel))
                        .collect()
                } else {
                    exact
                };
                if candidates.is_empty() {
                    return Err(LakeDiffError::InvalidUri {
                        uri: uri_display.to_owned(),
                        reason: format!(
                            "table `{sel}` not found at snapshot {s} (available: {})",
                            available_list()
                        ),
                    });
                } else if candidates.len() == 1 {
                    candidates[0]
                } else if let Some(in_main) = candidates.iter().find(|t| t.schema_name == "main") {
                    in_main
                } else {
                    let choices = candidates
                        .iter()
                        .map(|t| format!("{}.{}", t.schema_name, t.table_name))
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(LakeDiffError::InvalidUri {
                        uri: uri_display.to_owned(),
                        reason: format!(
                            "table `{sel}` is ambiguous across schemas ({choices}); qualify with `#<schema>.<table>`"
                        ),
                    });
                }
            }
        }
    };

    Ok((
        selected.schema_id,
        selected.schema_name.clone(),
        selected.schema_base.clone(),
        selected.table_id,
        selected.table_name.clone(),
        selected.table_base.clone(),
    ))
}

pub(crate) type LoadedColumns = (Vec<DuckLakeColumn>, HashMap<i64, Vec<DuckLakeColumn>>);

fn load_columns(backend: &CatalogBackend, table_id: i64, s: i64) -> Result<LoadedColumns> {
    let sql = format!(
        "SELECT column_id, column_order, column_name, column_type, initial_default, nulls_allowed, parent_column \
         FROM ducklake_column \
         WHERE table_id = {table_id} AND {s} >= begin_snapshot AND ({s} < end_snapshot OR end_snapshot IS NULL) \
         ORDER BY (parent_column IS NOT NULL) ASC, column_order ASC, column_id ASC"
    );
    let rows = backend.query_named(
        &sql,
        &[
            "column_id",
            "column_order",
            "column_name",
            "column_type",
            "initial_default",
            "nulls_allowed",
            "parent_column",
        ],
    )?;

    let mut top = Vec::new();
    let mut children: HashMap<i64, Vec<DuckLakeColumn>> = HashMap::new();

    for (i, row) in rows.into_iter().enumerate() {
        let at = RowAt {
            table: "ducklake_column",
            row: i,
        };
        let col = DuckLakeColumn {
            column_id: row[0].req_i64(at, "column_id")?,
            column_name: row[2].req_string(at, "column_name")?,
            column_type: row[3].req_string(at, "column_type")?,
            initial_default: row[4].to_opt_string()?,
            nulls_allowed: row[5].as_bool()?.unwrap_or(true),
            parent_column: row[6].as_i64()?,
        };
        if let Some(parent_id) = col.parent_column {
            children.entry(parent_id).or_default().push(col);
        } else {
            top.push(col);
        }
    }

    Ok((top, children))
}

pub(crate) fn load_columns_at_snapshot(
    backend: &CatalogBackend,
    table_id: i64,
    s: i64,
) -> Result<LoadedColumns> {
    load_columns(backend, table_id, s)
}

fn load_data_files(
    backend: &CatalogBackend,
    table_id: i64,
    s: i64,
    table_base: &str,
) -> Result<Vec<DuckLakeDataFile>> {
    let sql = format!(
        "SELECT data_file_id, path, path_is_relative, file_format, record_count, file_size_bytes, row_id_start, encryption_key, mapping_id, partial_max \
         FROM ducklake_data_file \
         WHERE table_id = {table_id} AND {s} >= begin_snapshot AND ({s} < end_snapshot OR end_snapshot IS NULL) \
         ORDER BY file_order ASC, data_file_id ASC"
    );
    let rows = backend.query_named(
        &sql,
        &[
            "data_file_id",
            "path",
            "path_is_relative",
            "file_format",
            "record_count",
            "file_size_bytes",
            "row_id_start",
            "encryption_key",
            "mapping_id",
            "partial_max",
        ],
    )?;

    let mut out = Vec::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        let at = RowAt {
            table: "ducklake_data_file",
            row: i,
        };
        let data_file_id = row[0].req_i64(at, "data_file_id")?;
        let raw_path = row[1].req_string(at, "path")?;
        let is_rel = row[2].as_bool()?.unwrap_or(true);
        let resolved_path = if is_rel {
            join_file_path(table_base, &raw_path)
        } else {
            raw_path
        };

        if let Some(enc_key) = row[7].to_opt_string()?
            && !enc_key.is_empty()
        {
            return Err(LakeDiffError::EncryptedParquet {
                path: PathBuf::from(resolved_path),
            });
        }

        let format = row[3]
            .to_opt_string()?
            .unwrap_or_else(|| "parquet".to_owned());
        if !format.eq_ignore_ascii_case("parquet") {
            return Err(LakeDiffError::Unsupported(format!(
                "unsupported DuckLake data file format `{format}` for `{resolved_path}`"
            )));
        }

        out.push(DuckLakeDataFile {
            data_file_id,
            resolved_path,
            record_count: row[4].req_u64(at, "record_count")?,
            file_size_bytes: row[5].as_u64()?,
            row_id_start: row[6].as_i64()?,
            mapping_id: row[8].as_i64()?,
            partial_max: row[9].as_i64()?,
        });
    }

    Ok(out)
}

fn load_delete_files(
    backend: &CatalogBackend,
    table_id: i64,
    s: i64,
    table_base: &str,
) -> Result<Vec<DuckLakeDeleteFile>> {
    let sql = format!(
        "SELECT delete_file_id, data_file_id, begin_snapshot, path, path_is_relative, format, encryption_key, partial_max \
         FROM ducklake_delete_file \
         WHERE table_id = {table_id} AND {s} >= begin_snapshot AND ({s} < end_snapshot OR end_snapshot IS NULL) \
         ORDER BY delete_file_id ASC"
    );
    let rows = backend.query_named(
        &sql,
        &[
            "delete_file_id",
            "data_file_id",
            "begin_snapshot",
            "path",
            "path_is_relative",
            "format",
            "encryption_key",
            "partial_max",
        ],
    )?;

    let mut out = Vec::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        let at = RowAt {
            table: "ducklake_delete_file",
            row: i,
        };
        let delete_file_id = row[0].req_i64(at, "delete_file_id")?;
        let data_file_id = row[1].req_i64(at, "data_file_id")?;
        let begin_snapshot = row[2].req_i64(at, "begin_snapshot")?;
        let raw_path = row[3].req_string(at, "path")?;
        let is_rel = row[4].as_bool()?.unwrap_or(true);
        let resolved_path = if is_rel {
            join_file_path(table_base, &raw_path)
        } else {
            raw_path
        };

        if let Some(enc_key) = row[6].to_opt_string()?
            && !enc_key.is_empty()
        {
            return Err(LakeDiffError::EncryptedParquet {
                path: PathBuf::from(resolved_path),
            });
        }

        let format = row[5]
            .to_opt_string()?
            .unwrap_or_else(|| "parquet".to_owned());
        if !format.eq_ignore_ascii_case("parquet") && !format.eq_ignore_ascii_case("puffin") {
            return Err(LakeDiffError::Unsupported(format!(
                "unsupported DuckLake delete file format `{format}` for `{resolved_path}`"
            )));
        }

        out.push(DuckLakeDeleteFile {
            delete_file_id,
            data_file_id,
            begin_snapshot,
            resolved_path,
            format: format.to_ascii_lowercase(),
            partial_max: row[7].as_i64()?,
        });
    }

    Ok(out)
}

fn load_name_mappings(
    backend: &CatalogBackend,
    data_files: &[DuckLakeDataFile],
) -> Result<Vec<DuckLakeNameMappingEntry>> {
    if data_files.iter().all(|f| f.mapping_id.is_none()) {
        return Ok(Vec::new());
    }
    if !backend.table_exists("ducklake_name_mapping")? {
        return Ok(Vec::new());
    }
    let rows = backend.query_named(
        "SELECT mapping_id, source_name, target_field_id, parent_column FROM ducklake_name_mapping ORDER BY mapping_id ASC, column_id ASC",
        &["mapping_id", "source_name", "target_field_id", "parent_column"],
    )?;

    let mut out = Vec::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        let at = RowAt {
            table: "ducklake_name_mapping",
            row: i,
        };
        out.push(DuckLakeNameMappingEntry {
            mapping_id: row[0].req_i64(at, "mapping_id")?,
            source_name: row[1].req_string(at, "source_name")?,
            target_field_id: row[2].req_i64(at, "target_field_id")?,
            parent_column: row[3].as_i64()?,
        });
    }
    Ok(out)
}

fn load_inlined_tables(
    backend: &CatalogBackend,
    table_id: i64,
) -> Result<Vec<DuckLakeInlinedTableRef>> {
    if !backend.table_exists("ducklake_inlined_data_tables")? {
        return Ok(Vec::new());
    }
    let sql = format!(
        "SELECT table_name, schema_version FROM ducklake_inlined_data_tables WHERE table_id = {table_id} ORDER BY schema_version ASC"
    );
    let rows = backend.query_named(&sql, &["table_name", "schema_version"])?;
    let mut out = Vec::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        let at = RowAt {
            table: "ducklake_inlined_data_tables",
            row: i,
        };
        let table_name = row[0].req_string(at, "table_name")?;
        let schema_version = row[1].req_i64(at, "schema_version")?;
        if backend.table_exists(&table_name)? {
            out.push(DuckLakeInlinedTableRef {
                table_name,
                schema_version,
            });
        }
    }
    Ok(out)
}

fn load_inlined_deletes(
    backend: &CatalogBackend,
    table_id: i64,
    s: i64,
) -> Result<Vec<DuckLakeInlinedDelete>> {
    let tbl_name = format!("ducklake_inlined_delete_{table_id}");
    if !backend.table_exists(&tbl_name)? {
        return Ok(Vec::new());
    }
    let sql = format!(
        "SELECT file_id, row_id FROM \"{tbl_name}\" WHERE begin_snapshot <= {s} ORDER BY file_id ASC, row_id ASC"
    );
    let rows = backend.query_named(&sql, &["file_id", "row_id"])?;
    let mut out = Vec::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        let at = RowAt {
            table: &tbl_name,
            row: i,
        };
        out.push(DuckLakeInlinedDelete {
            file_id: row[0].req_i64(at, "file_id")?,
            row_id: row[1].req_i64(at, "row_id")?,
        });
    }
    Ok(out)
}

fn load_file_column_stats(
    backend: &CatalogBackend,
    table_id: i64,
    data_files: &[DuckLakeDataFile],
) -> Result<Vec<DuckLakeFileColumnStat>> {
    if data_files.is_empty() || !backend.table_exists("ducklake_file_column_stats")? {
        return Ok(Vec::new());
    }
    let cols = backend.table_columns("ducklake_file_column_stats")?;
    let has_exact_flags = cols
        .iter()
        .any(|(name, _)| name.eq_ignore_ascii_case("min_is_exact"));
    let active_ids: std::collections::HashSet<i64> =
        data_files.iter().map(|f| f.data_file_id).collect();

    let sql = if has_exact_flags {
        format!(
            "SELECT data_file_id, column_id, value_count, null_count, min_value, max_value, contains_nan, min_is_exact, max_is_exact \
             FROM ducklake_file_column_stats WHERE table_id = {table_id} ORDER BY data_file_id ASC, column_id ASC"
        )
    } else {
        format!(
            "SELECT data_file_id, column_id, value_count, null_count, min_value, max_value, contains_nan, NULL AS min_is_exact, NULL AS max_is_exact \
             FROM ducklake_file_column_stats WHERE table_id = {table_id} ORDER BY data_file_id ASC, column_id ASC"
        )
    };
    let rows = backend.query_named(
        &sql,
        &[
            "data_file_id",
            "column_id",
            "value_count",
            "null_count",
            "min_value",
            "max_value",
            "contains_nan",
            "min_is_exact",
            "max_is_exact",
        ],
    )?;

    let mut out = Vec::new();
    for (i, row) in rows.into_iter().enumerate() {
        let at = RowAt {
            table: "ducklake_file_column_stats",
            row: i,
        };
        let data_file_id = row[0].req_i64(at, "data_file_id")?;
        if !active_ids.contains(&data_file_id) {
            continue;
        }
        out.push(DuckLakeFileColumnStat {
            data_file_id,
            column_id: row[1].req_i64(at, "column_id")?,
            value_count: row[2].as_u64()?,
            null_count: row[3].as_u64()?,
            min_value: row[4].to_opt_string()?,
            max_value: row[5].to_opt_string()?,
            contains_nan: row[6].as_bool()?,
            min_is_exact: row[7].as_bool()?,
            max_is_exact: row[8].as_bool()?,
        });
    }
    Ok(out)
}

fn load_schema_versions(backend: &CatalogBackend, table_id: i64) -> Result<HashMap<i64, i64>> {
    if !backend.table_exists("ducklake_schema_versions")? {
        return Ok(HashMap::new());
    }
    let sql = format!(
        "SELECT schema_version, begin_snapshot FROM ducklake_schema_versions WHERE table_id = {table_id}"
    );
    let rows = backend.query_named(&sql, &["schema_version", "begin_snapshot"])?;
    let mut map = HashMap::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        let at = RowAt {
            table: "ducklake_schema_versions",
            row: i,
        };
        let ver = row[0].req_i64(at, "schema_version")?;
        let snap = row[1].req_i64(at, "begin_snapshot")?;
        map.insert(ver, snap);
    }
    Ok(map)
}

pub(crate) fn is_remote_uri(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower.starts_with("s3://")
        || lower.starts_with("r2://")
        || lower.starts_with("gs://")
        || lower.starts_with("az://")
        || lower.starts_with("http://")
        || lower.starts_with("https://")
}

fn ensure_trailing_slash(s: &str) -> String {
    if s.is_empty() || s.ends_with('/') {
        s.to_owned()
    } else {
        format!("{s}/")
    }
}

fn join_path_or_uri(base: &str, rel: &str) -> String {
    ensure_trailing_slash(&join_file_path(base, rel))
}

fn join_file_path(base: &str, rel: &str) -> String {
    let base_trimmed = base.trim_end_matches('/');
    let rel_trimmed = rel.trim_start_matches('/');
    if base_trimmed.is_empty() {
        rel_trimmed.to_owned()
    } else if rel_trimmed.is_empty() {
        base_trimmed.to_owned()
    } else {
        format!("{base_trimmed}/{rel_trimmed}")
    }
}

pub(crate) fn normalize_type_name(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

pub(crate) fn parse_decimal_params(ty: &str) -> Option<(u8, i8)> {
    let lower = normalize_type_name(ty);
    let inner = lower
        .strip_prefix("decimal(")
        .or_else(|| lower.strip_prefix("numeric("))?
        .strip_suffix(')')?;
    let (p_str, s_str) = inner.split_once(',')?;
    let p = p_str.trim().parse::<u8>().ok()?;
    let s = s_str.trim().parse::<i8>().ok()?;
    Some((p, s))
}

pub(crate) fn column_to_arrow_field(
    col: &DuckLakeColumn,
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
) -> Result<Field> {
    let dt = column_type_to_arrow(&col.column_type, col.column_id, children_by_parent)?;
    let mut meta = HashMap::with_capacity(1);
    meta.insert(PARQUET_FIELD_ID_KEY.to_owned(), col.column_id.to_string());
    Ok(Field::new(&col.column_name, dt, col.nulls_allowed).with_metadata(meta))
}

pub(crate) fn column_type_to_arrow(
    raw_type: &str,
    column_id: i64,
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
) -> Result<DataType> {
    let lower = normalize_type_name(raw_type);
    if let Some((p, s)) = parse_decimal_params(&lower) {
        return Ok(if p <= 38 {
            DataType::Decimal128(p, s)
        } else {
            DataType::Decimal256(p, s)
        });
    }

    match lower.as_str() {
        "null" => Ok(DataType::Null),
        "boolean" | "bool" => Ok(DataType::Boolean),
        "int8" | "tinyint" => Ok(DataType::Int8),
        "int16" | "smallint" => Ok(DataType::Int16),
        "int32" | "int" | "integer" => Ok(DataType::Int32),
        "int64" | "bigint" => Ok(DataType::Int64),
        "uint8" | "utinyint" => Ok(DataType::UInt8),
        "uint16" | "usmallint" => Ok(DataType::UInt16),
        "uint32" | "uint" | "uinteger" => Ok(DataType::UInt32),
        "uint64" | "ubigint" => Ok(DataType::UInt64),
        "int128" | "hugeint" | "uint128" | "uhugeint" => Ok(DataType::Decimal256(39, 0)),
        "float32" | "float" | "real" => Ok(DataType::Float32),
        "float64" | "double" => Ok(DataType::Float64),
        "varchar" | "text" | "string" | "char" => Ok(DataType::Utf8),
        "blob" | "bytea" | "varbinary" => Ok(DataType::Binary),
        "uuid" => Ok(DataType::FixedSizeBinary(16)),
        "date" => Ok(DataType::Date32),
        "time" | "timetz" => Ok(DataType::Time64(TimeUnit::Microsecond)),
        "timestamp" | "timestamp_us" => Ok(DataType::Timestamp(TimeUnit::Microsecond, None)),
        "timestamp_s" => Ok(DataType::Timestamp(TimeUnit::Second, None)),
        "timestamp_ms" => Ok(DataType::Timestamp(TimeUnit::Millisecond, None)),
        "timestamp_ns" => Ok(DataType::Timestamp(TimeUnit::Nanosecond, None)),
        "timestamptz" => Ok(DataType::Timestamp(
            TimeUnit::Microsecond,
            Some("UTC".into()),
        )),
        "interval" => Ok(DataType::Interval(IntervalUnit::MonthDayNano)),
        "variant" => Ok(DataType::Utf8),
        "list" => {
            let child = children_by_parent
                .get(&column_id)
                .and_then(|v| v.first())
                .map(|c| column_to_arrow_field(c, children_by_parent))
                .transpose()?
                .unwrap_or_else(|| Field::new("element", DataType::Utf8, true));
            Ok(DataType::List(Arc::new(child)))
        }
        "struct" => {
            let children = children_by_parent
                .get(&column_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut fields = Vec::with_capacity(children.len());
            for c in children {
                fields.push(Arc::new(column_to_arrow_field(c, children_by_parent)?));
            }
            Ok(DataType::Struct(Fields::from(fields)))
        }
        "map" => {
            let children = children_by_parent
                .get(&column_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let key_field = children
                .iter()
                .find(|c| c.column_name == "key")
                .or_else(|| children.first())
                .map(|c| {
                    let mut f = column_to_arrow_field(c, children_by_parent)?;
                    // Arrow Map keys must be non-nullable.
                    f = f.with_nullable(false);
                    Ok::<Field, LakeDiffError>(f)
                })
                .transpose()?
                .unwrap_or_else(|| Field::new("key", DataType::Utf8, false));
            let val_field = children
                .iter()
                .find(|c| c.column_name == "value")
                .or_else(|| children.get(1))
                .map(|c| column_to_arrow_field(c, children_by_parent))
                .transpose()?
                .unwrap_or_else(|| Field::new("value", DataType::Utf8, true));
            let entries = Field::new(
                "entries",
                DataType::Struct(Fields::from(vec![Arc::new(key_field), Arc::new(val_field)])),
                false,
            );
            Ok(DataType::Map(Arc::new(entries), false))
        }
        other => Err(LakeDiffError::Unsupported(format!(
            "unsupported DuckLake column_type `{other}`"
        ))),
    }
}

pub(crate) fn parse_initial_default_scalar(
    col: &DuckLakeColumn,
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
) -> Result<DefaultScalar> {
    let Some(raw) = col.initial_default.as_deref() else {
        return Ok(DefaultScalar::Null);
    };
    parse_scalar_for_type(raw, &col.column_type, col.column_id, children_by_parent)
}

pub(crate) fn parse_scalar_for_type(
    raw: &str,
    raw_type: &str,
    column_id: i64,
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
) -> Result<DefaultScalar> {
    let lower = normalize_type_name(raw_type);
    if let Some((_, scale)) = parse_decimal_params(&lower) {
        let unscaled = parse_decimal_i256(raw, scale)?;
        return Ok(DefaultScalar::Decimal { unscaled, scale });
    }

    match lower.as_str() {
        "null" => Ok(DefaultScalar::Null),
        "boolean" | "bool" => Ok(DefaultScalar::Bool(parse_bool_str_literal(raw)?)),
        "int8" | "tinyint" | "int16" | "smallint" | "int32" | "int" | "integer" | "int64"
        | "bigint" | "int128" | "hugeint" => {
            let v = raw.trim().parse::<i128>().map_err(|e| {
                LakeDiffError::External(format!("invalid integer default `{raw}`: {e}"))
            })?;
            if lower == "int128" || lower == "hugeint" {
                Ok(DefaultScalar::Decimal {
                    unscaled: i256::from_i128(v),
                    scale: 0,
                })
            } else {
                Ok(DefaultScalar::Int(v))
            }
        }
        "uint8" | "utinyint" | "uint16" | "usmallint" | "uint32" | "uint" | "uinteger"
        | "uint64" | "ubigint" | "uint128" | "uhugeint" => {
            let v = raw.trim().parse::<u128>().map_err(|e| {
                LakeDiffError::External(format!("invalid uint default `{raw}`: {e}"))
            })?;
            if lower == "uint128" || lower == "uhugeint" {
                let unscaled = i256::from_string(raw.trim()).ok_or_else(|| {
                    LakeDiffError::External(format!("invalid uint128 default `{raw}`"))
                })?;
                Ok(DefaultScalar::Decimal { unscaled, scale: 0 })
            } else {
                Ok(DefaultScalar::UInt(v))
            }
        }
        "float32" | "float" | "real" => {
            let v = parse_f32_str(raw)?;
            Ok(DefaultScalar::Float32(v))
        }
        "float64" | "double" => {
            let v = parse_f64_str(raw)?;
            Ok(DefaultScalar::Float64(v))
        }
        "varchar" | "text" | "string" | "char" | "variant" => {
            Ok(DefaultScalar::String(raw.to_owned()))
        }
        "blob" | "bytea" | "varbinary" => Ok(DefaultScalar::Binary(parse_blob_str(raw)?)),
        "uuid" => Ok(DefaultScalar::Binary(parse_uuid_bytes(raw)?.to_vec())),
        "date" => Ok(DefaultScalar::DateDays(i64::from(parse_date_days(raw)?))),
        "timestamp" | "timestamp_us" | "timestamp_s" | "timestamp_ms" | "timestamp_ns" => {
            let nanos = parse_timestamp_to_utc_ns(raw)
                .map_err(|e| LakeDiffError::External(format!("invalid timestamp `{raw}`: {e}")))?;
            Ok(DefaultScalar::TimestampNs {
                nanos,
                tz: TzKind::LocalNaive,
            })
        }
        "timestamptz" => {
            let nanos = parse_timestamp_to_utc_ns(raw).map_err(|e| {
                LakeDiffError::External(format!("invalid timestamptz `{raw}`: {e}"))
            })?;
            Ok(DefaultScalar::TimestampNs {
                nanos,
                tz: TzKind::UtcInstant,
            })
        }
        "time" | "timetz" => {
            let us = parse_time_us(raw)?;
            Ok(DefaultScalar::Int(i128::from(us)))
        }
        "interval" => Ok(DefaultScalar::String(raw.to_owned())),
        "list" => {
            let val = parse_duckdb_text_value(raw)?;
            let DuckVal::List(items) = val else {
                return Err(LakeDiffError::External(format!(
                    "expected list literal, got `{raw}`"
                )));
            };
            let child = children_by_parent.get(&column_id).and_then(|v| v.first());
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(match item {
                    DuckVal::Null => DefaultScalar::Null,
                    other => {
                        if let Some(c) = child {
                            duck_val_to_scalar(
                                &other,
                                &c.column_type,
                                c.column_id,
                                children_by_parent,
                            )?
                        } else {
                            DefaultScalar::String(other.into_scalar_str())
                        }
                    }
                });
            }
            Ok(DefaultScalar::List(out))
        }
        "struct" => {
            let val = parse_duckdb_text_value(raw)?;
            let DuckVal::Struct(entries) = val else {
                return Err(LakeDiffError::External(format!(
                    "expected struct literal, got `{raw}`"
                )));
            };
            let children = children_by_parent
                .get(&column_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut out = Vec::with_capacity(children.len());
            for c in children {
                let found = entries
                    .iter()
                    .find(|(k, _)| k == &c.column_name)
                    .map(|(_, v)| v);
                let scalar = match found {
                    None | Some(DuckVal::Null) => DefaultScalar::Null,
                    Some(v) => {
                        duck_val_to_scalar(v, &c.column_type, c.column_id, children_by_parent)?
                    }
                };
                out.push((c.column_name.clone(), scalar));
            }
            Ok(DefaultScalar::Struct(out))
        }
        "map" => {
            let val = parse_duckdb_text_value(raw)?;
            let DuckVal::Map(entries) = val else {
                return Err(LakeDiffError::External(format!(
                    "expected map literal, got `{raw}`"
                )));
            };
            let children = children_by_parent
                .get(&column_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let key_col = children
                .iter()
                .find(|c| c.column_name == "key")
                .or_else(|| children.first());
            let val_col = children
                .iter()
                .find(|c| c.column_name == "value")
                .or_else(|| children.get(1));
            let mut out = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                let ks = if let Some(kc) = key_col {
                    duck_val_to_scalar(&k, &kc.column_type, kc.column_id, children_by_parent)?
                } else {
                    DefaultScalar::String(k.into_scalar_str())
                };
                let vs = match v {
                    DuckVal::Null => DefaultScalar::Null,
                    other => {
                        if let Some(vc) = val_col {
                            duck_val_to_scalar(
                                &other,
                                &vc.column_type,
                                vc.column_id,
                                children_by_parent,
                            )?
                        } else {
                            DefaultScalar::String(other.into_scalar_str())
                        }
                    }
                };
                out.push((ks, vs));
            }
            Ok(DefaultScalar::Map(out))
        }
        other => Err(LakeDiffError::Unsupported(format!(
            "unsupported DuckLake default scalar type `{other}`"
        ))),
    }
}

fn duck_val_to_scalar(
    val: &DuckVal,
    raw_type: &str,
    column_id: i64,
    children_by_parent: &HashMap<i64, Vec<DuckLakeColumn>>,
) -> Result<DefaultScalar> {
    match val {
        DuckVal::Null => Ok(DefaultScalar::Null),
        DuckVal::Scalar(s) => parse_scalar_for_type(s, raw_type, column_id, children_by_parent),
        DuckVal::List(_) | DuckVal::Struct(_) | DuckVal::Map(_) => {
            // Re-serialize or handle directly
            let raw = val.to_text_repr();
            parse_scalar_for_type(&raw, raw_type, column_id, children_by_parent)
        }
    }
}

pub(crate) fn parse_bool_str_literal(raw: &str) -> Result<bool> {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("true") || t == "1" || t.eq_ignore_ascii_case("t") {
        Ok(true)
    } else if t.eq_ignore_ascii_case("false") || t == "0" || t.eq_ignore_ascii_case("f") {
        Ok(false)
    } else {
        Err(LakeDiffError::External(format!(
            "invalid boolean literal `{raw}`"
        )))
    }
}

pub(crate) fn parse_f32_str(raw: &str) -> Result<f32> {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("nan") {
        Ok(f32::NAN)
    } else if t.eq_ignore_ascii_case("inf") || t.eq_ignore_ascii_case("infinity") {
        Ok(f32::INFINITY)
    } else if t.eq_ignore_ascii_case("-inf") || t.eq_ignore_ascii_case("-infinity") {
        Ok(f32::NEG_INFINITY)
    } else {
        t.parse::<f32>()
            .map_err(|e| LakeDiffError::External(format!("invalid f32 `{raw}`: {e}")))
    }
}

pub(crate) fn parse_f64_str(raw: &str) -> Result<f64> {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("nan") {
        Ok(f64::NAN)
    } else if t.eq_ignore_ascii_case("inf") || t.eq_ignore_ascii_case("infinity") {
        Ok(f64::INFINITY)
    } else if t.eq_ignore_ascii_case("-inf") || t.eq_ignore_ascii_case("-infinity") {
        Ok(f64::NEG_INFINITY)
    } else {
        t.parse::<f64>()
            .map_err(|e| LakeDiffError::External(format!("invalid f64 `{raw}`: {e}")))
    }
}

pub(crate) fn parse_decimal_i256(raw: &str, target_scale: i8) -> Result<i256> {
    let trimmed = raw.trim();
    let (neg, unsigned) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };

    let (int_part, frac_part) = match unsigned.split_once('.') {
        Some((i, f)) => (i, f),
        None => (unsigned, ""),
    };

    if !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
        || (int_part.is_empty() && frac_part.is_empty())
    {
        return Err(LakeDiffError::External(format!(
            "invalid decimal literal `{raw}`"
        )));
    }

    let scale_usize = usize::try_from(target_scale).map_err(|_| {
        LakeDiffError::Unsupported(format!(
            "negative decimal scale {target_scale} not supported"
        ))
    })?;

    let mut digits = String::with_capacity(int_part.len() + scale_usize);
    digits.push_str(if int_part.is_empty() { "0" } else { int_part });
    if frac_part.len() > scale_usize {
        let extra = &frac_part[scale_usize..];
        if extra.bytes().any(|b| b != b'0') {
            return Err(LakeDiffError::External(format!(
                "decimal literal `{raw}` exceeds scale {target_scale}"
            )));
        }
        digits.push_str(&frac_part[..scale_usize]);
    } else {
        digits.push_str(frac_part);
        for _ in 0..(scale_usize - frac_part.len()) {
            digits.push('0');
        }
    }

    let trimmed_digits = digits.trim_start_matches('0');
    let canonical = if trimmed_digits.is_empty() {
        "0".to_owned()
    } else if neg {
        format!("-{trimmed_digits}")
    } else {
        trimmed_digits.to_owned()
    };

    i256::from_string(&canonical)
        .ok_or_else(|| LakeDiffError::External(format!("decimal `{raw}` out of i256 range")))
}

pub(crate) fn parse_uuid_bytes(raw: &str) -> Result<[u8; 16]> {
    let hex_only: String = raw.trim().chars().filter(|&c| c != '-').collect();
    if hex_only.len() != 32 {
        return Err(LakeDiffError::External(format!(
            "invalid UUID `{raw}` (expected 32 hex chars)"
        )));
    }
    let mut out = [0_u8; 16];
    for (idx, chunk) in hex_only.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let pair = std::str::from_utf8(chunk)
            .map_err(|e| LakeDiffError::External(format!("invalid UTF-8 in UUID: {e}")))?;
        out[idx] = u8::from_str_radix(pair, 16)
            .map_err(|e| LakeDiffError::External(format!("invalid hex in UUID `{raw}`: {e}")))?;
    }
    Ok(out)
}

pub(crate) fn parse_blob_str(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    if let Some(hex_body) = trimmed
        .strip_prefix("\\x")
        .or_else(|| trimmed.strip_prefix("0x"))
    {
        return decode_hex_str(hex_body);
    }
    if trimmed.len().is_multiple_of(2) && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return decode_hex_str(trimmed);
    }
    Ok(raw.as_bytes().to_vec())
}

pub(crate) fn decode_hex_str(hex: &str) -> Result<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return Err(LakeDiffError::External(format!(
            "odd-length hex blob `{hex}`"
        )));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for chunk in hex.as_bytes().as_chunks::<2>().0 {
        let pair = std::str::from_utf8(chunk)
            .map_err(|e| LakeDiffError::External(format!("invalid UTF-8 hex: {e}")))?;
        out.push(
            u8::from_str_radix(pair, 16)
                .map_err(|e| LakeDiffError::External(format!("invalid hex `{hex}`: {e}")))?,
        );
    }
    Ok(out)
}

fn days_from_civil(mut y: i64, m: u32, d: u32) -> i64 {
    y -= if m <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m_adj = u64::from(if m > 2 { m - 3 } else { m + 9 });
    let doy = (153 * m_adj + 2) / 5 + u64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

pub(crate) fn parse_date_days(raw: &str) -> Result<i32> {
    let trimmed = raw.trim();
    let (y_str, rest) = trimmed
        .split_once('-')
        .ok_or_else(|| LakeDiffError::External(format!("invalid date `{raw}`")))?;
    let (m_str, d_str) = rest
        .split_once('-')
        .ok_or_else(|| LakeDiffError::External(format!("invalid date `{raw}`")))?;
    let y = y_str
        .parse::<i64>()
        .map_err(|e| LakeDiffError::External(format!("invalid year in `{raw}`: {e}")))?;
    let m = m_str
        .parse::<u32>()
        .map_err(|e| LakeDiffError::External(format!("invalid month in `{raw}`: {e}")))?;
    let d = d_str
        .parse::<u32>()
        .map_err(|e| LakeDiffError::External(format!("invalid day in `{raw}`: {e}")))?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err(LakeDiffError::External(format!(
            "out-of-range date `{raw}`"
        )));
    }
    i32::try_from(days_from_civil(y, m, d))
        .map_err(|_| LakeDiffError::External(format!("date `{raw}` overflows i32")))
}

pub(crate) fn parse_time_us(raw: &str) -> Result<i64> {
    let trimmed = raw.trim();
    let (time_part, offset_sec) = split_tz_offset(trimmed)?;
    let (hh, mm, ss, sub_ns) = parse_hms_subsec(time_part)?;
    let total_us = i64::from(hh) * 3_600_000_000
        + i64::from(mm) * 60_000_000
        + i64::from(ss) * 1_000_000
        + i64::from(sub_ns / 1_000);
    let utc_us = (total_us - i64::from(offset_sec) * 1_000_000).rem_euclid(86_400_000_000);
    Ok(utc_us)
}

pub(crate) fn parse_timestamp_to_utc_ns(raw: &str) -> std::result::Result<i128, String> {
    let trimmed = raw.trim();
    let (date_str, rest_opt) = if let Some((d, r)) = trimmed.split_once('T') {
        (d, Some(r))
    } else if let Some((d, r)) = trimmed.split_once(' ') {
        (d, Some(r))
    } else {
        (trimmed, None)
    };

    let days = parse_date_days(date_str).map_err(|e| e.to_string())?;
    let (hh, mm, ss, sub_ns, offset_sec) = if let Some(rest) = rest_opt {
        let (time_part, offset_sec) = split_tz_offset(rest).map_err(|e| e.to_string())?;
        let (h, m, s, n) = parse_hms_subsec(time_part).map_err(|e| e.to_string())?;
        (h, m, s, n, offset_sec)
    } else {
        (0, 0, 0, 0, 0)
    };

    let secs =
        i128::from(days) * 86_400 + i128::from(hh) * 3_600 + i128::from(mm) * 60 + i128::from(ss)
            - i128::from(offset_sec);
    Ok(secs * 1_000_000_000 + i128::from(sub_ns))
}

fn split_tz_offset(s: &str) -> Result<(&str, i32)> {
    let trimmed = s.trim();
    if let Some(body) = trimmed
        .strip_suffix('Z')
        .or_else(|| trimmed.strip_suffix('z'))
    {
        return Ok((body.trim(), 0));
    }
    if let Some(body) = trimmed
        .strip_suffix("+00:00")
        .or_else(|| trimmed.strip_suffix("+00"))
        .or_else(|| trimmed.strip_suffix("UTC"))
    {
        return Ok((body.trim(), 0));
    }
    // Look for '+' or '-' after time digits (ignore leading sign).
    if let Some(pos) = trimmed.rfind(['+', '-'])
        && pos > 0
    {
        let sign = if trimmed.as_bytes()[pos] == b'-' {
            -1_i32
        } else {
            1_i32
        };
        let time_part = trimmed[..pos].trim();
        let tz_part = trimmed[pos + 1..].trim();
        let (tz_h, tz_m) = if let Some((h, m)) = tz_part.split_once(':') {
            (
                h.parse::<i32>().map_err(|e| {
                    LakeDiffError::External(format!("invalid tz offset `{trimmed}`: {e}"))
                })?,
                m.parse::<i32>().map_err(|e| {
                    LakeDiffError::External(format!("invalid tz offset `{trimmed}`: {e}"))
                })?,
            )
        } else if tz_part.len() == 4 && tz_part.is_ascii() {
            (
                tz_part[..2].parse::<i32>().map_err(|e| {
                    LakeDiffError::External(format!("invalid tz offset `{trimmed}`: {e}"))
                })?,
                tz_part[2..].parse::<i32>().map_err(|e| {
                    LakeDiffError::External(format!("invalid tz offset `{trimmed}`: {e}"))
                })?,
            )
        } else {
            (
                tz_part.parse::<i32>().map_err(|e| {
                    LakeDiffError::External(format!("invalid tz offset `{trimmed}`: {e}"))
                })?,
                0,
            )
        };
        return Ok((time_part, sign * (tz_h * 3600 + tz_m * 60)));
    }
    Ok((trimmed, 0))
}

fn parse_hms_subsec(s: &str) -> Result<(u32, u32, u32, u32)> {
    let mut parts = s.trim().split(':');
    let h = parts
        .next()
        .ok_or_else(|| LakeDiffError::External(format!("missing hour in `{s}`")))?
        .parse::<u32>()
        .map_err(|e| LakeDiffError::External(format!("invalid hour in `{s}`: {e}")))?;
    let m = parts
        .next()
        .ok_or_else(|| LakeDiffError::External(format!("missing minute in `{s}`")))?
        .parse::<u32>()
        .map_err(|e| LakeDiffError::External(format!("invalid minute in `{s}`: {e}")))?;
    let sec_raw = parts.next().unwrap_or("0");
    let (sec_str, frac_str) = sec_raw.split_once('.').unwrap_or((sec_raw, ""));
    let sec = sec_str
        .parse::<u32>()
        .map_err(|e| LakeDiffError::External(format!("invalid second in `{s}`: {e}")))?;

    let mut sub_ns = 0_u32;
    let mut mult = 100_000_000_u32;
    for b in frac_str.bytes().take(9) {
        if !b.is_ascii_digit() {
            return Err(LakeDiffError::External(format!(
                "invalid fractional seconds in `{s}`"
            )));
        }
        sub_ns += u32::from(b - b'0') * mult;
        mult /= 10;
    }

    Ok((h, m, sec, sub_ns))
}

/// Parsed DuckDB `Value::ToString` nested value (distinguishing `NULL` vs `'NULL'`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum DuckVal {
    Null,
    Scalar(String),
    List(Vec<DuckVal>),
    Struct(Vec<(String, DuckVal)>),
    Map(Vec<(DuckVal, DuckVal)>),
}

impl DuckVal {
    pub(crate) fn into_scalar_str(self) -> String {
        match self {
            Self::Null => "NULL".to_owned(),
            Self::Scalar(s) => s,
            other => other.to_text_repr(),
        }
    }

    pub(crate) fn to_text_repr(&self) -> String {
        match self {
            Self::Null => "NULL".to_owned(),
            Self::Scalar(s) => s.clone(),
            Self::List(items) => {
                let inner: Vec<String> = items
                    .iter()
                    .map(|v| match v {
                        Self::Null => "NULL".to_owned(),
                        Self::Scalar(s) => format!("'{}'", s.replace('\'', "\\'")),
                        other => other.to_text_repr(),
                    })
                    .collect();
                format!("[{}]", inner.join(", "))
            }
            Self::Struct(fields) => {
                let inner: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| {
                        let vs = match v {
                            Self::Null => "NULL".to_owned(),
                            Self::Scalar(s) => format!("'{}'", s.replace('\'', "\\'")),
                            other => other.to_text_repr(),
                        };
                        format!("'{}': {vs}", k.replace('\'', "\\'"))
                    })
                    .collect();
                format!("{{{}}}", inner.join(", "))
            }
            Self::Map(entries) => {
                let inner: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| {
                        let ks = match k {
                            Self::Null => "NULL".to_owned(),
                            Self::Scalar(s) => format!("'{}'", s.replace('\'', "\\'")),
                            other => other.to_text_repr(),
                        };
                        let vs = match v {
                            Self::Null => "NULL".to_owned(),
                            Self::Scalar(s) => format!("'{}'", s.replace('\'', "\\'")),
                            other => other.to_text_repr(),
                        };
                        format!("{ks}={vs}")
                    })
                    .collect();
                format!("{{{}}}", inner.join(", "))
            }
        }
    }
}

pub(crate) fn parse_duckdb_text_value(raw: &str) -> Result<DuckVal> {
    let mut parser = DuckTextParser::new(raw);
    parser.skip_ws();
    let val = parser.parse_value()?;
    Ok(val)
}

struct DuckTextParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> DuckTextParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn next_char(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_ascii_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<DuckVal> {
        self.skip_ws();
        match self.peek() {
            Some('[') => self.parse_list(),
            Some('{') => self.parse_braced(),
            Some('\'') => Ok(DuckVal::Scalar(self.parse_single_quoted()?)),
            Some(_) => {
                let tok = self.parse_unquoted_until(&[',', ']', '}', '=', ':']);
                let t = tok.trim();
                if t == "NULL" {
                    Ok(DuckVal::Null)
                } else {
                    Ok(DuckVal::Scalar(t.to_owned()))
                }
            }
            None => Ok(DuckVal::Null),
        }
    }

    fn parse_single_quoted(&mut self) -> Result<String> {
        let quote = self.next_char();
        if quote != Some('\'') {
            return Err(LakeDiffError::External(
                "expected single quote in DuckDB text literal".to_owned(),
            ));
        }
        let mut out = String::new();
        while let Some(ch) = self.next_char() {
            if ch == '\\' {
                if let Some(esc) = self.next_char() {
                    match esc {
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        other => out.push(other),
                    }
                }
            } else if ch == '\'' {
                if self.peek() == Some('\'') {
                    let _ = self.next_char();
                    out.push('\'');
                } else {
                    return Ok(out);
                }
            } else {
                out.push(ch);
            }
        }
        Err(LakeDiffError::External(format!(
            "unterminated single-quoted string in `{}`",
            self.src
        )))
    }

    fn parse_unquoted_until(&mut self, stop: &[char]) -> String {
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if stop.contains(&ch) {
                break;
            }
            self.pos += ch.len_utf8();
        }
        self.src[start..self.pos].to_owned()
    }

    fn parse_list(&mut self) -> Result<DuckVal> {
        let _ = self.next_char(); // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(']') {
                let _ = self.next_char();
                return Ok(DuckVal::List(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    let _ = self.next_char();
                }
                Some(']') => {
                    let _ = self.next_char();
                    return Ok(DuckVal::List(items));
                }
                other => {
                    return Err(LakeDiffError::External(format!(
                        "unexpected char `{other:?}` in DuckDB list `{}`",
                        self.src
                    )));
                }
            }
        }
    }

    fn parse_braced(&mut self) -> Result<DuckVal> {
        let _ = self.next_char(); // '{'
        self.skip_ws();
        if self.peek() == Some('}') {
            let _ = self.next_char();
            return Ok(DuckVal::Struct(Vec::new()));
        }

        // Distinguish struct `{'k': v}` vs map `{k=v}` by checking the first separator.
        let mut is_map: Option<bool> = None;
        let mut struct_fields: Vec<(String, DuckVal)> = Vec::new();
        let mut map_entries: Vec<(DuckVal, DuckVal)> = Vec::new();

        loop {
            self.skip_ws();
            if self.peek() == Some('}') {
                let _ = self.next_char();
                return Ok(if is_map == Some(true) {
                    DuckVal::Map(map_entries)
                } else {
                    DuckVal::Struct(struct_fields)
                });
            }

            let key_val = self.parse_value()?;
            self.skip_ws();
            match self.peek() {
                Some(':') => {
                    let _ = self.next_char();
                    if is_map.is_none() {
                        is_map = Some(false);
                    }
                    let val = self.parse_value()?;
                    struct_fields.push((key_val.into_scalar_str(), val));
                }
                Some('=') => {
                    let _ = self.next_char();
                    if is_map.is_none() {
                        is_map = Some(true);
                    }
                    let val = self.parse_value()?;
                    map_entries.push((key_val, val));
                }
                other => {
                    return Err(LakeDiffError::External(format!(
                        "expected `:` or `=` in braced DuckDB value `{}` (got {other:?})",
                        self.src
                    )));
                }
            }

            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    let _ = self.next_char();
                }
                Some('}') => {
                    let _ = self.next_char();
                    return Ok(if is_map == Some(true) {
                        DuckVal::Map(map_entries)
                    } else {
                        DuckVal::Struct(struct_fields)
                    });
                }
                other => {
                    return Err(LakeDiffError::External(format!(
                        "unexpected char `{other:?}` in braced DuckDB value `{}`",
                        self.src
                    )));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_timestamp_to_utc_ns;

    #[test]
    fn parse_timestamp_rejects_multibyte_4byte_tz_without_panic() {
        assert!(parse_timestamp_to_utc_ns("2026-01-01T00:00:00+🚀").is_err());
        assert!(parse_timestamp_to_utc_ns("2026-01-01T00:00:00+éé").is_err());
    }
}
