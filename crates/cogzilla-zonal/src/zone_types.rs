//! Zone data types produced by the FlatGeobuf and GeoParquet zone readers in `cogzilla-catalog`
//! and consumed by burn/polygon rasterization. The format-agnostic value types come from
//! `exactcover`; [`ZoneReadMetrics`] is Cogzilla-specific reader telemetry.

pub use exactcover::{ZoneFeature, ZoneGeometry, ZoneValue};

/// I/O counters reported by a streaming zone reader.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZoneReadMetrics {
    pub bytes_read: u64,
    pub range_requests: usize,
}
