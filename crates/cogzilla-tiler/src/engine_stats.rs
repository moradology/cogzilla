//! Shared runtime counters for tiler rendering and caching paths.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::dispatch::ExecutionReceipt;

/// Atomic counters tracking tile serving, empty short-circuits, passthrough hits, GPU dispatches,
/// and owner-emitted `(PathChoice, GpuDecision)` execution receipts.
#[derive(Debug, Default)]
pub struct EngineStats {
    pub tiles_served: AtomicU64,
    pub empty_short_circuits: AtomicU64,
    pub passthrough_hits: AtomicU64,
    pub http_304_not_modified: AtomicU64,
    pub gpu_dispatches: AtomicU64,
    render_outputs: [[AtomicU64; 3]; 5],
}

impl EngineStats {
    /// Record a completed render's authoritative [`ExecutionReceipt`].
    #[inline]
    pub fn record_receipt(&self, receipt: ExecutionReceipt) {
        self.render_outputs[receipt.path.index()][receipt.gpu.index()]
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Snapshot cumulative render outputs indexed by `[PathChoice::index()][GpuDecision::index()]`.
    pub fn render_outputs_snapshot(&self) -> [[u64; 3]; 5] {
        std::array::from_fn(|p| {
            std::array::from_fn(|g| self.render_outputs[p][g].load(Ordering::Relaxed))
        })
    }
}
