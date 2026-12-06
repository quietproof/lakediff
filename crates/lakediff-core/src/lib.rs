pub mod budget;
pub mod canonical;
pub mod contract;
pub mod drift;
pub mod error;
pub mod expect;
pub mod hasher;
pub mod iblt;
pub mod odcs;
pub mod output;
pub mod schema;
pub mod shapley;
pub mod snap;
pub mod spill;
pub mod temporal;
pub mod vector_drift;

pub use budget::{
    MAX_AUTO_LIMIT_BYTES, MemoryBudget, MemoryLimitSource, ResolvedMemoryLimit, StateBudgetGuard,
};
pub use error::{LakeDiffError, Result};
pub use spill::{
    DEFAULT_LOC_QUEUE_IN_MEM_CAP, ExternalSortedRunWriter, KWayLoserTreeMerger, RowOffsetOrigin,
    SpillableLocQueue, SpillableLocQueueIter, is_path_on_tmpfs, parse_mountinfo_is_tmpfs,
    resolve_spill_base_dir, set_global_spill_dir,
};
