use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, LakeDiffError>;

#[derive(Debug, thiserror::Error)]
pub enum LakeDiffError {
    #[error("invalid source URI `{uri}`: {reason}")]
    InvalidUri { uri: String, reason: String },

    #[error("invalid contract: {0}")]
    InvalidContract(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("parquet error: {0}")]
    Parquet(String),

    #[error("encrypted parquet file is not supported (`PARE` magic): {path}")]
    EncryptedParquet { path: PathBuf },

    #[error("schema incompatible under strict mode: {0}")]
    SchemaIncompatible(String),

    #[error("memory budget exceeded: {0}")]
    BudgetExceeded(String),

    #[error("corrupt spill frame: {0}")]
    SpillCorrupt(String),

    #[error(
        "incompatible .snap format version {found} (expected {expected}){crc_note}; regenerate baseline with `lakediff snapshot`"
    )]
    UnsupportedSnapVersion {
        found: u32,
        expected: u32,
        crc_note: &'static str,
    },

    #[error("unsupported operation: {0}")]
    Unsupported(String),

    #[error("snapshot mutated during scan: {0}")]
    SnapshotMutated(String),

    #[error("{0}")]
    External(String),
}
