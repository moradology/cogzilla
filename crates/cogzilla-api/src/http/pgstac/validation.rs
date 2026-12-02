use cogzilla_tiler::deps::kernel::{ColormapName, ResampleMode};
use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
use cogzilla_pgstac::{Lookup, SampleGrid, SearchLimits};
use crate::pgstac_http::query_params::{own_error, parse_point_coords, query_value};
use cogzilla_tiler::deps::proj::{CrsModel, TileCoord};
use cogzilla_tiler::pgstac_ops::{AssetSpec, PartSize, PixelSelectionParamError, coords_in_degrees, parse_pixel_selection_with_quality, parse_tms_tile_addr, planes_read_all_exprs, resolve_part_bboxes, validate_renderer_assets, wants_planes_mosaic};
use crate::engine::EngineError;
use crate::http::Resp;
use crate::http::parsing::percent_decode;
use crate::http::pgstac::{MAX_ASSETS_PER_ITEM, MAX_ASSETS_PER_SCENE, detail, engine_error, invalid_param, param_error};
use crate::http::query::{ParsedQuery, RescaleSpec};
use hyper::StatusCode;
use crate::pgstac_http::mosaic_meta::validate_mosaic_query_raw;
use crate::pgstac_http::query_params::{
    check_expression_names, classify_parse_error, parse_zxy_raw, validate_format_ext,
    validate_render_query, validate_tileset_format,
};

pub(in crate::http) fn query_pairs(raw_query: &str) -> Vec<(String, String)> {
    raw_query.split('&').filter(|p| !p.is_empty()).map(|p| {
        let (k, v) = p.split_once('=').unwrap_or((p, ""));
        (percent_decode(k), percent_decode(v))
    }).collect()
}

pub(in crate::http) fn plain_numbers(raw_query: &str) -> String {
    crate::pgstac_http::query_params::plain_numbers(raw_query, |k| crate::http::query_key(k).into_owned(), percent_decode)
}

pub(super) fn tile_bounds_error(pairs: &[(String, String)]) -> Option<Resp> {
    crate::pgstac_http::query_params::tile_bounds_error(pairs).map(param_error)
}

pub(super) fn point_query_error(pairs: &[(String, String)]) -> Option<Resp> {
    let read: Vec<_> = pairs.iter().filter(|(k, _)| matches!(k.as_str(), "resampling" | "nodata" | "unscale")).cloned().collect();
    render_query_error(&read)
}

pub(super) fn render_query_error(pairs: &[(String, String)]) -> Option<Resp> {
    validate_render_query(
        pairs,
        |k, v| resample_method(k, v).is_some(),
        |v| Selection::parse(v).is_some(),
        |v| cogzilla_tiler::deps::kernel::ColorFormula::parse(v).is_ok(),
        |v| crate::stats::get_algorithm_json(v).is_ok(),
        |v| ColormapName::from_str_opt(v).is_some(),
    ).map(param_error)
}

pub(super) fn parse_limits(pairs: &[(String, String)]) -> Result<SearchLimits, Resp> {
    crate::pgstac_http::query_params::parse_limits(pairs).map_err(param_error)
}

pub(super) fn parse_lookup(pairs: &[(String, String)]) -> Result<Lookup, Resp> {
    crate::pgstac_http::query_params::parse_lookup(pairs).map_err(param_error)
}

pub(super) fn tile_grid(scale: Option<u32>, pq: &ParsedQuery) -> Option<SampleGrid> {
    let side = scale.map_or(pq.tile_size, |s| s.saturating_mul(256));
    SampleGrid::for_image(side, side, true)
}

pub(super) fn part_grid(size: PartSize, bbox: [f64; 4]) -> Option<SampleGrid> {
    match size {
        PartSize::Exact(w, h) => crate::pgstac_http::query_params::sample_grid_for_part(Some((w, h)), None, None, None, bbox),
        PartSize::Query { max_size, width, height } => crate::pgstac_http::query_params::sample_grid_for_part(None, width, height, max_size, bbox),
    }
}

pub(super) fn check_coord_crs(pq: &ParsedQuery, pairs: &[(String, String)]) -> Result<(), Resp> {
    match pq.coord_crs_epsg {
        None | Some(4326) => Ok(()),
        Some(_) => Err(detail(StatusCode::BAD_REQUEST, format!(
            "coord_crs '{}' is not supported on pgSTAC mosaic routes (use epsg:4326)",
            query_value(pairs, "coord_crs").unwrap_or_default().to_ascii_lowercase()
        ))),
    }
}

pub(super) fn in_degrees(pq: &ParsedQuery, pairs: &[(String, String)], x: f64, y: f64) -> Result<(f64, f64), Resp> {
    coords_in_degrees(pq.coord_crs_3857, pq.coord_crs.as_ref(), query_value(pairs, "coord_crs"), x, y, |raw| {
        crate::http::parse_coord_crs_with_epsg(raw).ok()
    }).map_err(|e| engine_error(&e))
}

pub(super) fn check_tms(tms: &str) -> Result<(), Resp> {
    cogzilla_tiler::deps::tms::lookup_tms(tms).map(|_| ())
        .ok_or_else(|| invalid_param("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet"))
}

pub(super) fn parse_assets(pairs: &[(String, String)]) -> Result<Vec<AssetSpec>, Resp> {
    crate::pgstac_http::query_params::parse_assets_raw(pairs)
        .map(|items| items.into_iter().map(|(name, indexes, expression)| AssetSpec { name, indexes, expression }).collect())
        .map_err(param_error)
}

pub(super) struct MosaicQuery {
    pub(super) assets: Vec<AssetSpec>,
    pub(super) asset_as_band: bool,
    pub(super) limits: SearchLimits,
    pub(super) resampling: ResampleMode,
    pub(super) reproject: ResampleMode,
    pub(super) lookup: Lookup,
    pub(super) selection: Option<Selection>,
    pub(super) quality_expr: Option<String>,
}

pub(super) fn parse_resample(pairs: &[(String, String)], name: &str) -> Result<ResampleMode, Resp> {
    match query_value(pairs, name) {
        None => Ok(ResampleMode::Nearest),
        Some(method) => resample_method(name, method).ok_or_else(|| invalid_param("query", name, "Input should be a resampling method")),
    }
}

pub(super) fn resample_method(parameter: &str, method: &str) -> Option<ResampleMode> {
    crate::http::query::parse_resample_mode_strict(parameter, method)
}

pub(super) fn tileset_format_error(pairs: &[(String, String)]) -> Option<Resp> {
    validate_tileset_format(pairs).map(param_error)
}

pub(super) fn check_mosaic_query(pq: &ParsedQuery, pairs: &[(String, String)]) -> Result<MosaicQuery, Resp> {
    let raw = validate_mosaic_query_raw(
        &crate::pgstac_http::mosaic_meta::MosaicQueryRawInput {
            has_assets: !pq.assets.is_empty(),
            has_percentile_rescale: pq.has_percentile_rescale(),
            buffer: pq.buffer,
            unscale: pq.unscale,
            first_non_own_error: pq.errors.iter().find(|e| !own_error(e)),
            max_assets_per_item: MAX_ASSETS_PER_ITEM,
        },
        pairs,
        |n| ColormapName::from_str_opt(n).is_some(),
    ).map_err(param_error)?;
    let selection = parse_pixel_selection_with_quality(query_value(pairs, "pixel_selection"), pq.quality_expr.as_deref())
        .map_err(|err| match err {
            PixelSelectionParamError::InvalidSelection(msg) => invalid_param("query", "pixel_selection", msg),
            PixelSelectionParamError::IncompatibleQualityExpr(msg) => detail(StatusCode::BAD_REQUEST, msg),
        })?;
    Ok(MosaicQuery {
        assets: raw.assets.into_iter().map(|(name, indexes, expression)| AssetSpec { name, indexes, expression }).collect(),
        asset_as_band: raw.asset_as_band, limits: raw.limits, lookup: raw.lookup, selection,
        quality_expr: pq.quality_expr.clone(),
        resampling: parse_resample(pairs, "resampling")?, reproject: parse_resample(pairs, "reproject")?,
    })
}

pub(super) fn parse_error(e: &crate::http::query::QueryParseError) -> Resp { param_error(classify_parse_error(e)) }

pub(super) fn expression_names(pq: &ParsedQuery, query: &MosaicQuery) -> Result<Vec<String>, Resp> {
    let names: Vec<String> = query.assets.iter().map(|a| a.name.clone()).collect();
    check_expression_names(pq.expr_raw.as_deref(), &names).map_err(param_error)?;
    Ok(names)
}

pub(super) fn wants_planes(pq: &ParsedQuery, query: &MosaicQuery) -> bool {
    wants_planes_mosaic(pq.expr_raw.as_deref(), query.selection, &query.assets, MAX_ASSETS_PER_SCENE)
}

pub(super) fn planes_read_all(pq: &ParsedQuery, query: &MosaicQuery) -> bool {
    planes_read_all_exprs(pq.expr_raw.as_ref(), &query.assets)
}

pub(super) fn renderer_assets(pq: &mut ParsedQuery, query: &MosaicQuery) -> Result<Vec<String>, Resp> {
    pq.bidx.clear();
    let names = expression_names(pq, query)?;
    pq.assets = names.clone();
    let (expr_override, bidx_override) = validate_renderer_assets(
        pq.expr_raw.as_deref(), query.selection, &query.assets, MAX_ASSETS_PER_SCENE,
    ).map_err(|e| engine_error(&e))?;
    if let Some(expr) = expr_override { pq.expr_raw = Some(expr); }
    if let Some(bidx) = bidx_override { pq.bidx = bidx; }
    Ok(names)
}

pub(super) fn parse_zxy(zs: &str, xs: &str, y: u32) -> Result<Option<TileCoord>, Resp> {
    parse_zxy_raw(zs, xs, y).map(|opt| opt.map(|(z, x, y)| TileCoord { z, x, y })).map_err(param_error)
}

#[derive(Clone, Copy)]
pub(super) struct TmsTileAddr {
    pub(super) matrix: &'static cogzilla_tiler::deps::tms::TileMatrixDef,
    pub(super) x: u32,
    pub(super) y: u32,
}

pub(super) fn parse_tms_addr(tms_def: &'static cogzilla_tiler::deps::tms::TmsDef, zs: &str, xs: &str, y: u32) -> Result<Option<TmsTileAddr>, Resp> {
    parse_tms_tile_addr(tms_def, zs, xs, y)
        .map(|opt| opt.map(|(matrix, x, y)| TmsTileAddr { matrix, x, y }))
        .map_err(|name| invalid_param("path", name, "Input should be a valid integer"))
}

pub(super) fn point_coords(seg: &str) -> Result<(f64, f64), Resp> {
    parse_point_coords(&crate::http::parsing::percent_decode(seg)).map_err(param_error)
}

pub(super) fn path_size<'a>(dims: &'a str, pairs: &[(String, String)]) -> Result<(PartSize, Option<&'a str>), Resp> {
    let ((max_size, width, height, exact), ext) = crate::pgstac_http::query_params::parse_path_size(dims, pairs).map_err(param_error)?;
    Ok((if exact { PartSize::Exact(width.unwrap_or(0), height.unwrap_or(0)) } else { PartSize::Query { max_size, width, height } }, ext))
}

pub(super) fn format_error(ext: Option<&str>) -> Option<Resp> { validate_format_ext(ext).map(param_error) }

pub(super) fn part_size_from_query(pairs: &[(String, String)]) -> Result<PartSize, Resp> {
    let (max_size, width, height) = crate::pgstac_http::query_params::parse_part_size_from_query(pairs).map_err(param_error)?;
    Ok(PartSize::Query { max_size, width, height })
}

pub(super) fn drawn_in_mercator(pairs: &[(String, String)], unset: bool) -> Result<bool, Resp> {
    match query_value(pairs, "dst_crs").map(|dst| (dst, crate::http::parse_coord_crs_with_epsg(dst))) {
        None => Ok(unset),
        Some((_, Ok((_, 4326)))) => Ok(false),
        Some((_, Ok((_, 3857)))) => Ok(true),
        Some((dst, _)) => Err(detail(StatusCode::BAD_REQUEST, format!("dst_crs '{dst}' is not supported on pgSTAC mosaic routes (use epsg:4326 or epsg:3857)"))),
    }
}

pub(super) fn normalized_index_as_band_math(pq: &mut ParsedQuery, ext: Option<&str>) -> bool {
    let asked = ext.or(pq.format_param.as_deref());
    if pq.algorithm.as_deref() != Some("normalizedindex") || pq.expr_raw.is_some() || !pq.asset_exprs.is_empty() || pq.assets.len() < 2 || matches!(asked, Some("bin" | "raw" | "f32")) {
        return false;
    }
    pq.algorithm = None;
    pq.expr_raw = Some("(b2-b1)/(b2+b1)".into());
    if pq.rescale.is_empty() && !matches!(asked, Some("npy" | "tif" | "tiff")) {
        pq.rescale.push(RescaleSpec::Numeric(-1.0, 1.0));
    }
    true
}

/// Resolve input `coord_crs` on pgSTAC bbox/part routes (defaults to WGS84 / EPSG:4326).
pub(super) fn resolve_coord_crs(pq: &ParsedQuery, pairs: &[(String, String)]) -> Result<(CrsModel, u16), Resp> {
    if pq.coord_crs_3857 {
        Ok((CrsModel::Epsg3857, 3857))
    } else if let (Some(crs), Some(epsg)) = (pq.coord_crs.clone(), pq.coord_crs_epsg) {
        Ok((crs, epsg))
    } else if let Some(raw) = query_value(pairs, "coord_crs") {
        crate::http::parse_coord_crs_with_epsg(raw).map_err(|_| {
            detail(
                StatusCode::BAD_REQUEST,
                format!("coord_crs '{}' is not supported on pgSTAC mosaic routes", raw.to_ascii_lowercase()),
            )
        })
    } else {
        Ok((CrsModel::Geographic, 4326))
    }
}

/// Resolve output `dst_crs` on pgSTAC bbox/part routes, defaulting to `default`.
pub(super) fn resolve_dst_crs(pairs: &[(String, String)], default: (CrsModel, u16)) -> Result<(CrsModel, u16), Resp> {
    match query_value(pairs, "dst_crs") {
        None => Ok(default),
        Some(dst) => crate::http::parse_coord_crs_with_epsg(dst).map_err(|_| {
            detail(
                StatusCode::BAD_REQUEST,
                format!("dst_crs '{dst}' is not supported on pgSTAC mosaic routes"),
            )
        }),
    }
}

pub(super) type ResolvedPgPartBboxes = ([f64; 4], [f64; 4]);

/// Reproject a pgSTAC part bbox from `(given_crs, given_epsg)` through WGS84 into `(drawn_crs, drawn_epsg)`.
/// Returns `Ok(None)` when a posted mask covers a zero-area geometry (HTTP 204).
pub(super) fn resolve_pg_part_bboxes(
    bbox: [f64; 4],
    given_epsg: u16,
    given_crs: &CrsModel,
    drawn_epsg: u16,
    drawn_crs: &CrsModel,
    has_mask: bool,
) -> Result<Option<ResolvedPgPartBboxes>, Resp> {
    resolve_part_bboxes(
        bbox,
        given_epsg,
        given_crs,
        drawn_epsg,
        drawn_crs,
        has_mask,
        |b, c| crate::http::geo::bbox_to_wgs84(b, Some(c)).map_err(|e| EngineError::BadRequest(e.to_string())),
        |b, c| crate::http::geo::reproject_wgs84_bounds(b, c).map_err(|e| EngineError::BadRequest(e.to_string())),
    )
    .map_err(|e| engine_error(&e))
}

/// Parse and validate a POST `/feature` path (`feature`, `feature.{ext}`, or `feature/{WxH}[.{ext}]`).
pub(super) fn parse_feature_path<'a>(
    rest: &'a [&'a str],
    pairs: &[(String, String)],
) -> Result<(PartSize, Option<&'a str>), Resp> {
    match rest {
        ["feature"] => Ok((part_size_from_query(pairs)?, None)),
        [one] if one.starts_with("feature.") => Ok((part_size_from_query(pairs)?, one.strip_prefix("feature."))),
        ["feature", dims] => path_size(dims, pairs),
        _ => Err(detail(StatusCode::NOT_FOUND, "Not Found")),
    }
}

/// Validate that a POST `/feature` request body is a GeoJSON `Feature` with an object `geometry`.
pub(super) fn parse_feature_body(body: Option<&bytes::Bytes>) -> Result<serde_json::Value, Resp> {
    let not_a_feature = || invalid_param("body", "body", "Input should be a valid GeoJSON Feature");
    let Some(geojson) = body.and_then(|b| serde_json::from_slice::<serde_json::Value>(b).ok()) else {
        return Err(not_a_feature());
    };
    if geojson.get("type").and_then(serde_json::Value::as_str) != Some("Feature")
        || !geojson["geometry"].is_object()
    {
        return Err(not_a_feature());
    }
    Ok(geojson)
}
