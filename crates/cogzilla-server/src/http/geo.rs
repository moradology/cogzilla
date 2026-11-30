//! Thin HTTP adapter over [`cogzilla_tiler::geo`].

use cogzilla_proj::{CrsModel, TileCoord};

use crate::engine::{EngineError, TileEngine};

pub(crate) use cogzilla_tiler::geo::parse_coord_crs_with_epsg;
pub(super) use cogzilla_tiler::geo::{cog_native_epsg_and_bounds, wgs84_bboxes_intersect};
#[cfg(test)]
pub(super) use cogzilla_tiler::geo::cog_standard_epsg;
pub use cogzilla_tiler::geo::{native_bbox_dims_in_crs, native_bbox_dims_in_crs_f64};

pub(super) fn dataset_native_crs_and_bounds_with_ortho(
    engine: &TileEngine,
    cog: &cogzilla_io::OpenedCog,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<(CrsModel, Option<u16>, [f64; 4]), EngineError> {
    cogzilla_tiler::geo::dataset_native_crs_and_bounds_with_ortho(&engine.tiler, cog, ortho)
        .map_err(Into::into)
}

pub(super) fn reproject_wgs84_bounds(
    wgs84: [f64; 4],
    dst: &CrsModel,
) -> Result<[f64; 4], EngineError> {
    cogzilla_tiler::geo::reproject_wgs84_bounds(wgs84, dst).map_err(Into::into)
}

pub(super) fn normalize_render_bbox(
    bbox: [f64; 4],
    dst_crs: &CrsModel,
) -> Result<[f64; 4], EngineError> {
    cogzilla_tiler::geo::normalize_render_bbox(bbox, dst_crs).map_err(Into::into)
}

pub(super) fn coord_to_lonlat(
    x: f64,
    y: f64,
    coord_crs: Option<&CrsModel>,
) -> Result<(f64, f64), EngineError> {
    cogzilla_tiler::geo::coord_to_lonlat(x, y, coord_crs).map_err(Into::into)
}

pub(super) fn bbox_to_wgs84(
    bbox: [f64; 4],
    coord_crs: Option<&CrsModel>,
) -> Result<[f64; 4], EngineError> {
    cogzilla_tiler::geo::bbox_to_wgs84(bbox, coord_crs).map_err(Into::into)
}

pub(super) fn tile_intersects_cog_with_ortho(
    engine: &TileEngine,
    cog: &cogzilla_io::OpenedCog,
    tms: &str,
    tile: TileCoord,
    buffer: f32,
    tile_size: u32,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<bool, EngineError> {
    cogzilla_tiler::geo::tile_intersects_cog_with_ortho(
        &engine.tiler,
        cog,
        tms,
        tile,
        buffer,
        tile_size,
        ortho,
    )
    .map_err(Into::into)
}
