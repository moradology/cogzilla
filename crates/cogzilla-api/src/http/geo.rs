//! Thin HTTP adapter over [`cogzilla_tiler::geo`].

use cogzilla_tiler::deps::proj::{CrsModel, TileCoord};

use crate::engine::TileEngine;
use cogzilla_tiler::TilerError;

pub(crate) use cogzilla_tiler::geo::parse_coord_crs_with_epsg;
pub(super) use cogzilla_tiler::geo::{
    bbox_to_wgs84, cog_native_epsg_and_bounds, coord_to_lonlat, normalize_render_bbox,
    reproject_wgs84_bounds,
};
#[cfg(test)]
pub(super) use cogzilla_tiler::geo::{
    cog_standard_epsg, native_bbox_dims_in_crs, wgs84_bboxes_intersect,
};

/// A `/bounds` document as TiTiler wrote it from 0.19 until it dropped the route in 0.25:
/// the bounds and the CRS they are in, which is WGS84 unless `crs=` asked for another.
pub(super) fn bounds_document(bounds: [f64; 4], asked: Option<&(CrsModel, u16)>) -> serde_json::Value {
    serde_json::json!({ "bounds": bounds, "crs": crs_uri(asked.map_or(4326, |(_, epsg)| *epsg)) })
}

/// The OGC URI of an EPSG CRS, as rio-tiler's `CRS_to_uri` writes it.
pub(super) fn crs_uri(epsg: u16) -> String {
    format!("http://www.opengis.net/def/crs/EPSG/0/{epsg}")
}

pub(super) fn dataset_native_crs_and_bounds_with_ortho(
    engine: &TileEngine,
    cog: &cogzilla_tiler::deps::io::OpenedCog,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<(CrsModel, Option<u16>, [f64; 4]), TilerError> {
    cogzilla_tiler::geo::dataset_native_crs_and_bounds_with_ortho(&engine.tiler, cog, ortho)
}

pub(super) fn tile_intersects_cog_with_ortho(
    engine: &TileEngine,
    cog: &cogzilla_tiler::deps::io::OpenedCog,
    tms: &str,
    tile: TileCoord,
    buffer: f32,
    tile_size: u32,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<bool, TilerError> {
    cogzilla_tiler::geo::tile_intersects_cog_with_ortho(
        &engine.tiler,
        cog,
        tms,
        tile,
        buffer,
        tile_size,
        ortho,
    )
}
