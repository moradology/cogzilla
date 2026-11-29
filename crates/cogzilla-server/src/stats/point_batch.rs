//! Transitional server wrapper delegating Morton-ordered point batch sampling to
//! [`cogzilla_tiler::point_batch`] (#854).

pub use cogzilla_tiler::point_batch::{
    PointResample, SampledPointMatrix, ZarrPointProjection, morton2d, normalize_batch_coords,
    sample_zarr_points,
};

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;

use crate::engine::{EngineError, TileEngine};

#[allow(clippy::too_many_arguments)]
pub async fn sample_cog_points_at_ifd(
    engine: &TileEngine,
    cog: &OpenedCog,
    ifd_idx: usize,
    lonlat_pts: &[(f64, f64)],
    bidx: Option<&[u16]>,
    resample: ResampleMode,
    unscale: bool,
    nodata_override: Option<f32>,
    max_blocks: usize,
) -> Result<SampledPointMatrix, EngineError> {
    cogzilla_tiler::point_batch::sample_cog_points_at_ifd(
        &engine.tiler,
        cog,
        ifd_idx,
        lonlat_pts,
        bidx,
        resample,
        unscale,
        nodata_override,
        max_blocks,
    )
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub async fn sample_cog_points_at_ifd_with_ortho(
    engine: &TileEngine,
    cog: &OpenedCog,
    ifd_idx: usize,
    lonlat_pts: &[(f64, f64)],
    bidx: Option<&[u16]>,
    resample: ResampleMode,
    unscale: bool,
    nodata_override: Option<f32>,
    max_blocks: usize,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<SampledPointMatrix, EngineError> {
    cogzilla_tiler::point_batch::sample_cog_points_at_ifd_with_ortho(
        &engine.tiler,
        cog,
        ifd_idx,
        lonlat_pts,
        bidx,
        resample,
        unscale,
        nodata_override,
        max_blocks,
        ortho,
    )
    .await
    .map_err(Into::into)
}
