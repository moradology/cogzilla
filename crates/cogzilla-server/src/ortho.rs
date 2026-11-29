//! Transitional server wrapper re-exporting [`cogzilla_tiler::ortho`] (#854).

pub use cogzilla_tiler::ortho::{
    OrthoOptions, PrefetchedDem, ResolvedCogRpc, dst_xy_to_lonlat_deg, select_rpc_ifd,
    target_deg_res_for_bbox, tile_box_intersects_rpc, wgs84_bounds_for_dst_bbox,
};

use cogzilla_io::OpenedCog;

use crate::engine::{EngineError, TileEngine};

pub fn resolve_cog_rpc(
    cog: &OpenedCog,
    opts: &OrthoOptions,
) -> Result<Option<ResolvedCogRpc>, EngineError> {
    cogzilla_tiler::ortho::resolve_cog_rpc(cog, opts).map_err(Into::into)
}

pub fn cog_wgs84_bounds_with_ortho(
    engine: &TileEngine,
    cog: &OpenedCog,
    opts: &OrthoOptions,
) -> Result<[f64; 4], EngineError> {
    cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(&engine.tiler, cog, opts).map_err(Into::into)
}

pub fn cog_web_mercator_zoom_range_with_ortho(
    engine: &TileEngine,
    cog: &OpenedCog,
    opts: &OrthoOptions,
) -> Result<(u8, u8), EngineError> {
    cogzilla_tiler::ortho::cog_web_mercator_zoom_range_with_ortho(&engine.tiler, cog, opts)
        .map_err(Into::into)
}

pub fn cog_tms_zoom_range_with_ortho(
    engine: &TileEngine,
    cog: &OpenedCog,
    tms: &str,
    opts: &OrthoOptions,
) -> Result<(u8, u8), EngineError> {
    cogzilla_tiler::ortho::cog_tms_zoom_range_with_ortho(&engine.tiler, cog, tms, opts)
        .map_err(Into::into)
}

pub async fn prefetch_dem_for_wgs84_bounds(
    engine: &TileEngine,
    dem_url: &str,
    wgs_bounds: [f64; 4],
    target_deg_res: (f64, f64),
    height_offset: f64,
) -> Result<PrefetchedDem, EngineError> {
    cogzilla_tiler::ortho::prefetch_dem_for_wgs84_bounds(
        &engine.tiler,
        dem_url,
        wgs_bounds,
        target_deg_res,
        height_offset,
    )
    .await
    .map_err(Into::into)
}

pub async fn prefetch_dem_for_points(
    engine: &TileEngine,
    dem_url: &str,
    lonlat_pts: &[(f64, f64)],
    height_offset: f64,
) -> Result<PrefetchedDem, EngineError> {
    cogzilla_tiler::ortho::prefetch_dem_for_points(
        &engine.tiler,
        dem_url,
        lonlat_pts,
        height_offset,
    )
    .await
    .map_err(Into::into)
}
