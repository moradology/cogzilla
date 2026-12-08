//! Thin HTTP adapter over [`crate::api::parsing`], [`cogzilla_tiler::plan::dims`],
//! and [`cogzilla_tiler::output::select`].

use crate::api::parsing as core_parsing;
use crate::http::query::ParsedQuery;

pub(crate) use core_parsing::query_key;
#[cfg(any(feature = "pgstac", test))]
pub(super) use cogzilla_tiler::plan::dims::reads_whole_numbers;
pub(super) use cogzilla_tiler::output::select::{
    parse_ext_format, parse_ext_format_with_quality,
};

pub(super) fn parse_pq_ext_format(
    ext: &str,
    pq: &ParsedQuery,
) -> Result<(cogzilla_tiler::OutputFormat, &'static str), cogzilla_tiler::TilerError> {
    let (mut fmt, ct) = parse_ext_format_with_quality(
        ext,
        pq.webp_quality,
        pq.jpeg_quality,
        pq.jxl_quality,
        pq.quality_lossless,
    )?;
    if pq.accept_negotiated
        && matches!(
            fmt,
            cogzilla_tiler::OutputFormat::Jxl {
                quality: None,
                lossless: true,
            }
        )
    {
        fmt = cogzilla_tiler::OutputFormat::Jxl {
            quality: Some(100.0),
            lossless: true,
        };
    }
    Ok((fmt, ct))
}
pub(super) use cogzilla_tiler::plan::dims::{
    resolve_input_bbox, resolve_query_dims, resolve_query_dims_f64, resolve_zoom_range,
};
pub(super) use core_parsing::{
    apply_info_bounds_crs, apply_info_bounds_crs_with_native, filter_tile_template_query,
    normalize_mosaic_segs, parse_bbox4, parse_pixel_selection, parse_point_coord, parse_u8_like,
    parse_u16_like, parse_u32_like, parse_wxh_ext, parse_y_scale_ext, percent_decode,
    percent_decode_opts, project_bounds_to_crs, route_applies_algorithm,
    route_supports_pixel_selection,
};


pub(super) type ParsedTilePath<'a> = (u8, u32, u32, Option<u32>, Option<&'a str>);

pub(super) fn parse_tile_path<'a>(z: &str, x: &str, y: &'a str) -> Option<ParsedTilePath<'a>> {
    let (y, scale, ext) = parse_y_scale_ext(y)?;
    Some((parse_u8_like(z)?, parse_u32_like(x)?, y, scale, ext))
}

pub(super) fn validate_query(segs: &[&str], pq: &ParsedQuery) -> Result<(), core_parsing::QueryParseError> {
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
        &core_parsing::TileJsonOverrideParams {
            tile_scale: pq.tile_scale,
            tile_format: pq.tile_format.as_deref(),
            minzoom: pq.minzoom,
            maxzoom: pq.maxzoom,
            host,
            route_prefix,
            tms,
            raw_query,
        },
    );
}
