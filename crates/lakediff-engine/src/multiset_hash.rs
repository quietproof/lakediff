//! `lakediff hash`: canonical order-independent, duplicate-preserving multiset dataset digest.

use std::sync::Arc;

use lakediff_core::{LakeDiffError, MemoryBudget, Result};
use lakediff_source::LakeSource;

use crate::report::HashReport;

/// Digest construction version emitted as `format_version`.
pub const MULTISET_FORMAT_VERSION: &str = "lkdf-multiset-v1";

/// Options for [`hash_dataset`].
#[derive(Debug, Clone)]
pub struct HashOptions {
    pub budget: Arc<MemoryBudget>,
    pub ignore_columns: Vec<String>,
    pub select_columns: Vec<String>,
}

/// Compute the canonical multiset digest of `source` in one bounded streaming pass.
pub async fn hash_dataset(source: &dyn LakeSource, opts: &HashOptions) -> Result<HashReport> {
    let _ = (source, opts);
    Err(LakeDiffError::Unsupported(
        "lakediff hash is not implemented yet".to_owned(),
    ))
}
