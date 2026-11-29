//! Transitional server wrapper delegating COG statistics to [`cogzilla_tiler::statistics`] (#854).

use std::sync::Arc;

use cogzilla_io::OpenedCog;

use crate::engine::{EngineError, TileEngine};
use super::{PolygonMask, StatsOptions};

pub async fn compute_statistics(
    engine: &TileEngine,
    cog: &Arc<OpenedCog>,
    max_size: u32,
    poly_mask: Option<&PolygonMask>,
    unscale: bool,
    nodata_override: Option<f32>,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::statistics::compute_statistics(
        &engine.tiler,
        cog,
        max_size,
        poly_mask,
        unscale,
        nodata_override,
    )
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub async fn compute_statistics_with_options(
    engine: &TileEngine,
    cog: &Arc<OpenedCog>,
    max_size: u32,
    poly_mask: Option<&PolygonMask>,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &StatsOptions,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::statistics::compute_statistics_with_options(
        &engine.tiler,
        cog,
        max_size,
        poly_mask,
        unscale,
        nodata_override,
        opts,
    )
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub async fn compute_statistics_with_options_and_ortho(
    engine: &TileEngine,
    cog: &Arc<OpenedCog>,
    max_size: u32,
    poly_mask: Option<&PolygonMask>,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &StatsOptions,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    Box::pin(cogzilla_tiler::statistics::compute_statistics_with_options_and_ortho(
        &engine.tiler,
        cog,
        max_size,
        poly_mask,
        unscale,
        nodata_override,
        opts,
        ortho,
    ))
    .await
    .map_err(Into::into)
}
