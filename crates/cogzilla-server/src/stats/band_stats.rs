//! Transitional server wrapper delegating GPU/CPU band stats to [`cogzilla_tiler::band_stats`] (#854).

pub use cogzilla_tiler::band_stats::{
    BandHistogram, BandStats, StatCount, StatScalar, StatsOptions, compute_f32_band_stats,
    compute_f64_band_stats, gpu_band_stats_to_json,
};

use crate::engine::TileEngine;

pub fn compute_f32_band_stats_with_engine(
    engine: &TileEngine,
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    cogzilla_tiler::band_stats::compute_f32_band_stats_with_context(
        &engine.tiler,
        pixels,
        description,
        opts,
    )
}
