//! Exact analytical (`exactextract`-style) coverage-weighted & ellipsoidal area-weighted
//! zonal statistics on native raster pixel grids.
//!
//! Core grid/geometry algorithms live in [`cogzilla_zonal`] and native/multi-COG/mosaic
//! orchestration lives in [`cogzilla_tiler::zonal_ext`]; this module provides thin
//! `TileEngine` forwarding shims for `cogzilla-server`.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_proj::CrsModel;

pub use cogzilla_tiler::gpu::{try_gpu_weighted_polygon_bands, try_gpu_weighted_polygon_exprs};
pub use cogzilla_zonal::{
    COV_EPS, PIXEL_SET_EPS, PixelAreaModel, ProjectedMaskWindow, StreamingZonalAcc, ZonalGeomKind,
    compute_exact_grid_polygon_stats, compute_exact_grid_polygon_stats_in_crs,
    compute_weighted_band_stats, compute_weighted_band_stats_with_geom,
    compute_weighted_f64_band_stats_with_geom, densify_ring_lonlat_to_pixel,
    densify_ring_lonlat_to_pixel_for_zarr, geom_kind_for_mask, insert_empty_geom_fields,
    polygon_total_area_px, project_mask_to_ifd, rasterize_exact_coverage,
    rasterize_line_geodesic_lengths_m, snap_near_int, sort_f32_radix,
    weighted_valid_percent_and_masked, wgs84_authalic_q, wgs84_geographic_cell_area_m2,
    zarr_ring_lon_shifts,
};

use crate::engine::{EngineError, TileEngine};
use crate::stats::{PolygonMask, StatsOptions};

#[allow(clippy::too_many_arguments)]
pub async fn compute_native_exact_polygon_stats(
    engine: &TileEngine,
    cog: &Arc<OpenedCog>,
    crs: &CrsModel,
    pm: &PolygonMask,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &StatsOptions,
) -> Result<Option<serde_json::Value>, EngineError> {
    Box::pin(cogzilla_tiler::zonal_ext::compute_native_exact_polygon_stats(
        engine.tiler.as_ref(),
        cog,
        crs,
        pm,
        max_size,
        unscale,
        nodata_override,
        opts,
    ))
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub async fn compute_native_exact_multi_cog_expr_stats(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    pm: &PolygonMask,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    exprs: &[(String, cogzilla_kernel::ExprProgram)],
    opts: &StatsOptions,
) -> Result<Option<serde_json::Value>, EngineError> {
    Box::pin(cogzilla_tiler::zonal_ext::compute_native_exact_multi_cog_expr_stats(
        engine.tiler.as_ref(),
        cogs,
        slot_bands,
        pm,
        max_size,
        unscale,
        nodata_override,
        exprs,
        opts,
    ))
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn compute_native_exact_mosaic_fold_stats(
    engine: &TileEngine,
    assets: &[(String, Arc<OpenedCog>)],
    pm: &PolygonMask,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    method: cogzilla_catalog::pixel_selection::Selection,
    quality_expr: Option<&str>,
    max_fold_bytes: usize,
    opts: &StatsOptions,
) -> Result<Option<(serde_json::Value, Vec<String>)>, EngineError> {
    Box::pin(cogzilla_tiler::zonal_ext::compute_native_exact_mosaic_fold_stats(
        engine.tiler.as_ref(),
        assets,
        pm,
        max_size,
        unscale,
        nodata_override,
        method,
        quality_expr,
        max_fold_bytes,
        opts,
    ))
    .await
    .map_err(Into::into)
}
