//! Multi-asset bbox rendering orchestration: `render_multi_asset_bbox_with_ortho`
//! and `render_mixed_raster_bbox_with_ortho`.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;

use crate::bbox::mixed_grid::{
    render_asset_slots_bbox_with_ortho, render_mixed_grid_bbox_with_ortho,
};
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::stac::assets::StacRasterAsset;

/// Render a multi-asset request where each slot in `cogs` selects a specific 1-based band
/// from `asset_bands`, with explicit RPC00B height / DEM orthorectification options.
pub async fn render_multi_asset_bbox_with_ortho<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    asset_bands: &[u16],
    req: &crate::bbox::BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    render_mixed_grid_bbox_with_ortho(ctx, cogs, req, Some(asset_bands)).await
}

/// Format-polymorphic multi-asset renderer supporting COG+COG, Zarr+Zarr, and mixed COG+Zarr
/// compositing, band math, DEM, Terrain, Speckle, Complex/Coherence, SarRgb, Lupton asinh RGB
/// (CPU + GPU), and HPM pansharpening (CPU + GPU) (#715, #856).
pub async fn render_mixed_raster_bbox_with_ortho<
    S: CogBlockStore,
    Z: crate::stac::ZarrByteStore,
>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset<Z>],
    req: &crate::bbox::BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
) -> Result<Bytes, TilerError> {
    render_asset_slots_bbox_with_ortho(ctx, assets, req, asset_bands).await
}

#[cfg(test)]
mod tests;
