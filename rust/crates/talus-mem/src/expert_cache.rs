//! Physical eviction report types used by [`crate::sparse_expert_cache::SparseVmmExpertCache`].

/// Physical reclamation summary returned by [`crate::SparseVmmExpertCache::evict_coldest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictReport {
    /// Expert slots evicted back to unmapped state.
    pub slots: usize,
    /// Exact physical VMM bytes unmapped and returned to the OS.
    pub bytes: u64,
    /// Number of 2 MiB VMM granularity chunks physically released.
    pub chunks_unmapped: usize,
}
