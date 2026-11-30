//! Thin HTTP adapter over [`cogzilla_tiler::server_core::parsing`].

use cogzilla_tiler::server_core::parsing as core_parsing;

pub(crate) use core_parsing::query_key;
#[cfg(any(feature = "pgstac", test))]
pub(super) use core_parsing::reads_whole_numbers;
pub(super) use core_parsing::{
    filter_tile_template_query, normalize_mosaic_segs, parse_bbox4, parse_pixel_selection,
    parse_point_coord, parse_u8_like, parse_u16_like, parse_u32_like, parse_wxh_ext,
    parse_y_scale_ext, percent_decode, percent_decode_opts,
    resolve_query_dims, resolve_query_dims_f64, resolve_zoom_range, route_applies_algorithm,
    route_supports_pixel_selection,
};

use super::*;

pub(super) fn resolve_input_bbox(
    bbox: [f64; 4],
    coord_crs: Option<&cogzilla_proj::CrsModel>,
) -> Result<[f64; 4], EngineError> {
    core_parsing::resolve_input_bbox(bbox, coord_crs).map_err(Into::into)
}

pub(super) fn validate_query(segs: &[&str], pq: &ParsedQuery) -> Result<(), String> {
    let view = core_parsing::ValidateQueryInput {
        errors: &pq.errors,
        algorithm: pq.algorithm.as_deref(),
        keys: &pq.keys,
        minzoom: pq.minzoom,
        maxzoom: pq.maxzoom,
    };
    core_parsing::validate_query(segs, &view)
}

pub(super) fn apply_tilejson_overrides(
    tj: &mut serde_json::Value,
    pq: &ParsedQuery,
    host: &str,
    route_prefix: &str,
    tms: &str,
    raw_query: &str,
) {
    core_parsing::apply_tilejson_overrides(
        tj,
        pq.tile_scale,
        pq.tile_format.as_deref(),
        pq.minzoom,
        pq.maxzoom,
        host,
        route_prefix,
        tms,
        raw_query,
    );
}

pub(super) fn apply_info_bounds_crs(
    info: &mut serde_json::Value,
    wgs84_bounds: [f64; 4],
    bounds_crs: Option<&(cogzilla_proj::CrsModel, u16)>,
) -> Result<(), EngineError> {
    core_parsing::apply_info_bounds_crs(info, wgs84_bounds, bounds_crs).map_err(Into::into)
}
