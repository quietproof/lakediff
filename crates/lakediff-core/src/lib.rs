pub mod budget;
pub mod canonical;
pub mod contract;
pub mod drift;
pub mod error;
pub mod expect;
pub mod hasher;
pub mod iblt;
pub mod odcs;
pub mod schema;
pub mod shapley;
pub mod snap;
pub mod spill;
pub mod vector_drift;

pub use budget::{
    MAX_AUTO_LIMIT_BYTES, MemoryBudget, MemoryLimitSource, ResolvedMemoryLimit, StateBudgetGuard,
};
pub use error::{LakeDiffError, Result};
pub use spill::RowOffsetOrigin;
