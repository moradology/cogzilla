//! Multi-asset bbox rendering orchestration: `render_mixed_raster_bbox_with_ortho`.

use bytes::Bytes;

use crate::bbox::mixed_grid::render_asset_slots_bbox_with_ortho;
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::stac::assets::StacRasterAsset;

/// Format-polymorphic multi-asset renderer supporting COG+COG, Zarr+Zarr, and mixed COG+Zarr
/// compositing, band math, DEM, Terrain, Speckle, Complex/Coherence, SarRgb, Lupton asinh RGB
/// (CPU + GPU), and HPM pansharpening (CPU + GPU) (#715, #856).
pub async fn render_mixed_raster_bbox_with_ortho<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset<Z>],
    req: &crate::bbox::BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
) -> Result<Bytes, TilerError> {
    render_asset_slots_bbox_with_ortho(ctx, assets, req, asset_bands).await
}

#[cfg(test)]
mod tests;
