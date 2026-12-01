//! Shared runtime counters for tiler rendering and caching paths.

use std::sync::atomic::AtomicU64;

/// Atomic counters tracking tile serving, empty short-circuits, passthrough hits, and GPU dispatches.
#[derive(Debug, Default)]
pub struct EngineStats {
    pub tiles_served: AtomicU64,
    pub empty_short_circuits: AtomicU64,
    pub passthrough_hits: AtomicU64,
    pub http_304_not_modified: AtomicU64,
    pub gpu_dispatches: AtomicU64,
}
