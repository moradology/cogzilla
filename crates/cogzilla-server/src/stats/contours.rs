//! Transitional server wrapper delegating vector contour/isoband/polygonize extraction to
//! [`cogzilla_tiler::vector`] (#854).

pub use cogzilla_tiler::vector::{
    ContourExtractSpec, DEFAULT_CONTOUR_INCREMENT, DEFAULT_CONTOUR_MAX_SIZE, MAX_CONTOUR_LEVELS,
    MAX_CONTOUR_OUTPUT_BYTES, MAX_CONTOUR_VERTICES, VectorExtractMode, VectorTileFormat,
    expanded_corner_bbox, extract_contours_geojson, extract_vector_geojson, extract_vector_mvt,
    resolve_contour_levels, resolve_isoband_breaks,
};

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;

use crate::engine::{BandRequest, EngineError, TileEngine};

#[allow(clippy::too_many_arguments)]
pub async fn sample_cog_scalar_grid(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    render_bbox: [f64; 4],
    grid_crs: &CrsModel,
    width: u32,
    height: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
) -> Result<Vec<f64>, EngineError> {
    cogzilla_tiler::vector::sample_cog_scalar_grid(
        &engine.tiler,
        cogs,
        render_bbox,
        grid_crs,
        width,
        height,
        bands,
        resample,
        nodata_override,
        unscale,
    )
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub async fn sample_cog_scalar_grid_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    render_bbox: [f64; 4],
    grid_crs: &CrsModel,
    width: u32,
    height: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<Vec<f64>, EngineError> {
    cogzilla_tiler::vector::sample_cog_scalar_grid_with_ortho(
        &engine.tiler,
        cogs,
        render_bbox,
        grid_crs,
        width,
        height,
        bands,
        resample,
        nodata_override,
        unscale,
        ortho,
    )
    .await
    .map_err(Into::into)
}
