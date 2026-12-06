//! Checked Parquet footer row counts.
//!
//! `num_rows` in a Parquet footer is a signed `i64` read from untrusted bytes. A negative value
//! means the footer is corrupt; reading it as 0 rows would silently drop data. These helpers are
//! the only sanctioned readers (`disallowed-methods` in the workspace `clippy.toml`).

use std::fmt::Display;

use lakediff_core::{LakeDiffError, Result};
use parquet::file::metadata::{FileMetaData, ParquetMetaData, RowGroupMetaData};

/// Row count of one row group, or an error naming `file` if the footer value is negative.
#[allow(clippy::disallowed_methods)]
pub fn row_group_rows(rg: &RowGroupMetaData, file: impl Display) -> Result<u64> {
    checked(rg.num_rows(), "row group", file)
}

/// Total row count from the file footer, or an error naming `file` if it is negative.
#[allow(clippy::disallowed_methods)]
pub fn file_rows(meta: &FileMetaData, file: impl Display) -> Result<u64> {
    checked(meta.num_rows(), "file", file)
}

/// Validates the file and every row-group count once, where a footer is loaded. Use it on load
/// paths whose readers take counts from batches instead of calling [`row_group_rows`].
pub fn validate_footer_row_counts(meta: &ParquetMetaData, file: impl Display) -> Result<()> {
    file_rows(meta.file_metadata(), &file)?;
    for rg in meta.row_groups() {
        row_group_rows(rg, &file)?;
    }
    Ok(())
}

/// Row-group count for memory and reader-tuning heuristics only (footprint estimates, view-type
/// promotion). A negative count reads as 0 here because these values never decide which rows are
/// read or reported; every path that does uses [`row_group_rows`] and rejects the same footer.
#[allow(clippy::disallowed_methods)]
pub fn row_group_rows_hint(rg: &RowGroupMetaData) -> u64 {
    u64::try_from(rg.num_rows()).unwrap_or(0)
}

/// File-level counterpart of [`row_group_rows_hint`]; heuristics only.
#[allow(clippy::disallowed_methods)]
pub fn file_rows_hint(meta: &FileMetaData) -> u64 {
    u64::try_from(meta.num_rows()).unwrap_or(0)
}

fn checked(raw: i64, scope: &str, file: impl Display) -> Result<u64> {
    u64::try_from(raw).map_err(|_| {
        LakeDiffError::Parquet(format!(
            "corrupt Parquet footer in `{file}`: {scope} num_rows is {raw}"
        ))
    })
}
