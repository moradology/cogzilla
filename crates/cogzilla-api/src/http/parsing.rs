//! Thin HTTP adapter over [`crate::api::parsing`], [`cogzilla_tiler::plan::dims`],
//! and [`cogzilla_tiler::output::select`].

use crate::api::parsing as core_parsing;
use crate::http::query::ParsedQuery;

pub(super) use cogzilla_tiler::output::select::{parse_ext_format, parse_ext_format_with_quality};
#[cfg(test)]
pub(super) use cogzilla_tiler::plan::dims::reads_whole_numbers;
pub(crate) use core_parsing::query_key;

/// List the canonical extensions accepted by this build, including optional encoders.
pub(super) fn raster_extensions() -> impl Iterator<Item = &'static str> {
    crate::api::representation::RASTER_EXTENSIONS
        .into_iter()
        .filter(|ext| parse_ext_format(ext, None, 85).is_ok())
}

pub(super) fn parse_pq_ext_format(
    ext: &str,
    pq: &ParsedQuery,
) -> Result<(cogzilla_tiler::OutputFormat, &'static str), cogzilla_tiler::TilerError> {
    let (fmt, ct) = parse_ext_format_with_quality(
        ext,
        pq.webp_quality,
        pq.jpeg_quality,
        pq.jxl_quality,
        pq.quality_lossless,
    )
    .map_err(|err| {
        if ext.is_empty() {
            return err;
        }
        let formats = raster_extensions().collect::<Vec<_>>().join(", .");
        cogzilla_tiler::TilerError::BadRequest(format!(
            "unsupported format '.{ext}' (use .{formats})"
        ))
    })?;
    // An `Accept`-negotiated `.jxl` is always a visual image.
    Ok((
        if pq.negotiation.is_chosen() {
            fmt.visual_jxl()
        } else {
            fmt
        },
        ct,
    ))
}
pub(super) use cogzilla_tiler::plan::dims::{
    resolve_input_bbox, resolve_query_dims, resolve_query_dims_f64, resolve_zoom_range,
};
pub(super) use core_parsing::{
    apply_info_bounds_crs, apply_info_bounds_crs_with_native, normalize_mosaic_segs, parse_bbox4,
    parse_pixel_selection, parse_point_coord, parse_u8_like, parse_u16_like, parse_u32_like,
    parse_wxh_ext, parse_y_scale_ext, percent_decode, percent_decode_opts, project_bounds_to_crs,
    route_applies_algorithm, route_supports_pixel_selection, set_info_geojson_footprint,
    set_info_geojson_footprint_from_properties,
};

pub(super) type ParsedTilePath<'a> = (u8, u32, u32, Option<u32>, Option<&'a str>);

pub(super) fn parse_tile_path<'a>(z: &str, x: &str, y: &'a str) -> Option<ParsedTilePath<'a>> {
    let (y, scale, ext) = parse_y_scale_ext(y)?;
    Some((parse_u8_like(z)?, parse_u32_like(x)?, y, scale, ext))
}

pub(super) fn validate_query(
    segs: &[&str],
    pq: &ParsedQuery,
) -> Result<(), core_parsing::QueryParseError> {
    if segs.last() == Some(&"WMTSCapabilities.xml") && pq.tile_buffer.pixels() != 0.0 {
        return Err(core_parsing::QueryParseError::invalid_value(
            "buffer",
            "WMTS tiles cannot have a nonzero buffer",
        ));
    }
    let view = core_parsing::ValidateQueryInput {
        errors: &pq.errors,
        algorithm: if pq.registered_algorithm.is_some() {
            None
        } else {
            pq.algorithm.as_deref()
        },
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
    apply_tilejson_overrides_inner(tj, pq, host, route_prefix, tms, raw_query, false);
}

pub(super) fn apply_tilejson_overrides_preserving_center(
    tj: &mut serde_json::Value,
    pq: &ParsedQuery,
    host: &str,
    route_prefix: &str,
    tms: &str,
    raw_query: &str,
) {
    apply_tilejson_overrides_inner(tj, pq, host, route_prefix, tms, raw_query, true);
}

fn apply_tilejson_overrides_inner(
    tj: &mut serde_json::Value,
    pq: &ParsedQuery,
    host: &str,
    route_prefix: &str,
    tms: &str,
    raw_query: &str,
    preserve_center_zoom: bool,
) {
    core_parsing::apply_tilejson_overrides(
        tj,
        &core_parsing::TileJsonOverrideParams {
            tile_scale: pq.tile_scale,
            tile_format: pq.tile_format.as_deref(),
            minzoom: pq.minzoom,
            maxzoom: pq.maxzoom,
            host,
            route_prefix,
            tms,
            raw_query,
            preserve_center_zoom,
        },
    );
    if pq.has_explicit_tile_size() && pq.tile_scale.unwrap_or(1) == 1 {
        tj["tileSize"] = serde_json::json!(pq.tile_size);
    }
}
