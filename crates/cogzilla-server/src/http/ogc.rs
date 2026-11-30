//! Thin HTTP adapter over [`cogzilla_tiler::server_core::ogc`].

use crate::http::array_type;
use bytes::Bytes;
use cogzilla_kernel::{ExprProgram, OutputFormat};
use cogzilla_proj::TileCoord;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::server_core::ogc::ResolvedTileRequest;
use crate::engine::{EngineError, TileEngine};
use crate::http::Resp;
use crate::http::band_request::{build_render_style, to_band_query};
use crate::http::parsing::parse_ext_format;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::plain_resp;
use crate::stats::StatsOptions;
use hyper::StatusCode;
use hyper::header::HeaderValue;
use std::sync::Arc;
use cogzilla_tiler::server_core::format::data_band_count;
use cogzilla_tiler::server_core::ogc as core_ogc;

#[allow(unused_imports)]
pub(crate) use cogzilla_tiler::array_type::array_type_range;
pub(super) use core_ogc::{
    build_ogc_tileset_json, build_ogc_tilesets_list, build_stac_render_entry,
    percent_encode_component, reads_type, strip_null_object_fields, utc_now_rfc3339,
};


/// A 405 response with an optional `Allow` header, shared across all route families.
pub(super) fn method_not_allowed_opt(allow: Option<&str>) -> Resp {
    let body = serde_json::json!({ "detail": "Method Not Allowed" }).to_string();
    let mut resp = plain_resp(
        StatusCode::METHOD_NOT_ALLOWED,
        Bytes::from(body),
        "application/json",
    );
    if let Some(Ok(hv)) = allow.map(HeaderValue::from_str) {
        resp.headers_mut().insert(hyper::header::ALLOW, hv);
    }
    resp
}

pub(super) fn method_not_allowed_resp(allow: &'static str) -> Resp {
    method_not_allowed_opt(Some(allow))
}

pub(super) fn effective_bbox_max_size(pq: &ParsedQuery) -> u32 {
    if pq.keys.iter().any(|k| k == "max_size") {
        pq.max_size
    } else {
        4096
    }
}

fn maybe_upgrade_multiband_default(
    style: RenderStyle,
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    default_bands: u16,
) -> RenderStyle {
    core_ogc::maybe_upgrade_multiband_default(
        style,
        fmt,
        ct,
        pq.bidx.is_empty(),
        pq.expr_raw.is_some(),
        pq.algorithm.is_some(),
        !pq.rescale.is_empty(),
        pq.colormap_explicit,
        pq.custom_colormap_json.is_some(),
        pq.color_formula.is_some(),
        default_bands,
    )
}

fn keep_algorithm_bands(
    style: RenderStyle,
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    default_bands: u16,
) -> RenderStyle {
    core_ogc::keep_algorithm_bands(
        style,
        fmt,
        ct,
        &pq.bidx,
        pq.algorithm.as_deref(),
        pq.expr_raw.is_some(),
        array_type::shown(pq),
        !pq.asset_exprs.is_empty(),
        default_bands,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn build_resolved_style_for_output(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    cogs: &[Arc<cogzilla_io::OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
    fmt: OutputFormat,
    ct: &str,
) -> Result<RenderStyle, EngineError> {
    let _ = crate::stats::auto_rescale::resolve_cog_rescale(
        engine, pq, cogs, slot_bands, default_bands, sample_type, fmt, ct,
    )
    .await?;
    build_style_for_output(pq, default_bands, sample_type, fmt, ct)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn build_resolved_tile_request_for_tms(
    engine: &TileEngine,
    tile: TileCoord,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    pq: &mut ParsedQuery,
    cogs: &[Arc<cogzilla_io::OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
    tms_id: &str,
    typed_arrays: bool,
) -> Result<(ResolvedTileRequest, &'static str, Option<String>), EngineError> {
    let eff_ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (format, content_type) = parse_ext_format(eff_ext, pq.webp_quality, pq.jpeg_quality)?;
    let source_cog = cogs.first().map(Arc::as_ref);
    let eff_default_bands = match source_cog {
        Some(c) if default_bands == c.index.full_res().samples_per_pixel => {
            data_band_count(c.index.full_res())
        }
        _ => default_bands,
    };
    let etag_extra = crate::stats::auto_rescale::resolve_cog_rescale(
        engine,
        pq,
        cogs,
        slot_bands,
        eff_default_bands,
        sample_type,
        format,
        content_type,
    )
    .await?;
    let (treq, ct) = build_tile_request_for_tms(
        Some(engine),
        tile,
        scale_opt,
        ext_opt,
        pq,
        default_bands,
        sample_type,
        tms_id,
        source_cog,
        typed_arrays,
    )?;
    Ok((treq, ct, etag_extra))
}

pub(super) fn build_style_for_output(
    pq: &ParsedQuery,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
    fmt: OutputFormat,
    ct: &str,
) -> Result<RenderStyle, EngineError> {
    let style = build_render_style(pq, default_bands, sample_type)?;
    let style = maybe_upgrade_multiband_default(style, fmt, ct, pq, default_bands);
    Ok(keep_algorithm_bands(style, fmt, ct, pq, default_bands))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_tile_request(
    engine: Option<&TileEngine>,
    tile: TileCoord,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    pq: &ParsedQuery,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
    is_crs84: bool,
    source_cog: Option<&cogzilla_io::OpenedCog>,
) -> Result<(ResolvedTileRequest, &'static str), EngineError> {
    let tms_id = if is_crs84 {
        "WorldCRS84Quad"
    } else {
        "WebMercatorQuad"
    };
    build_tile_request_for_tms(
        engine,
        tile,
        scale_opt,
        ext_opt,
        pq,
        default_bands,
        sample_type,
        tms_id,
        source_cog,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_tile_request_for_tms(
    engine: Option<&TileEngine>,
    tile: TileCoord,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    pq: &ParsedQuery,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
    tms_id: &str,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    typed_arrays: bool,
) -> Result<(ResolvedTileRequest, &'static str), EngineError> {
    let view = core_ogc::TileQueryView {
        band_query: to_band_query(pq),
        format_param: pq.format_param.as_deref(),
        webp_quality: pq.webp_quality,
        jpeg_quality: pq.jpeg_quality,
        pixel_selection: pq.pixel_selection,
        has_explicit_tile_size: pq.has_explicit_tile_size(),
        tile_size: pq.tile_size,
        buffer: pq.buffer,
        reproject: pq.reproject,
        is_shown: array_type::shown(pq),
        has_asset_exprs: !pq.asset_exprs.is_empty(),
        has_color_formula: pq.color_formula.is_some(),
        return_mask: pq.return_mask,
    };
    let (treq, ct) = core_ogc::build_tile_request_for_tms(
        engine.map(|e| e.tiler.as_ref()),
        tile,
        scale_opt,
        ext_opt,
        &view,
        default_bands,
        sample_type,
        tms_id,
        source_cog,
        typed_arrays,
    )?;
    let max_ts = crate::config::Config::global().max_tilesize;
    if treq.tile_size > max_ts {
        return Err(EngineError::BadRequest(format!(
            "tile size {} exceeds maximum {max_ts}",
            treq.tile_size
        )));
    }
    Ok((treq, ct))
}

fn stats_view(pq: &ParsedQuery) -> core_ogc::StatsQueryView<'_> {
    core_ogc::StatsQueryView {
        resample: pq.resample,
        percentiles: &pq.percentiles,
        histogram_bins: pq.histogram_bins,
        histogram_edges: pq.histogram_edges.as_deref(),
        histogram_range: pq.histogram_range,
        categorical: pq.categorical,
        categories: &pq.categories,
        bidx: &pq.bidx,
        width: pq.width,
        height: pq.height,
        max_size_explicit: !pq.max_size_zero && pq.keys.iter().any(|k| k == "max_size"),
        area_weighted: pq.area_weighted,
        expr_raw: pq.expr_raw.as_deref(),
        algorithm: pq.algorithm.as_deref(),
        cast_dtype: pq.cast_dtype.as_deref(),
        threshold: pq.threshold,
        unscale: pq.unscale,
        band_math_type: pq.band_math_type,
    }
}

pub(super) fn compile_stats_parts(
    pq: &ParsedQuery,
    parts: Vec<(String, String)>,
    read: Option<cogzilla_raster::SampleType>,
) -> Result<(Vec<(String, ExprProgram)>, Option<cogzilla_zonal::histogram::HistDtype>), EngineError> {
    let view = stats_view(pq);
    core_ogc::compile_stats_parts(&view, parts, read)
}

pub(super) fn build_stats_options(
    pq: &ParsedQuery,
    allow_expr: bool,
) -> Result<StatsOptions, EngineError> {
    build_stats_options_with_bands(pq, allow_expr, 0, None)
}

pub(super) fn build_stats_options_with_bands(
    pq: &ParsedQuery,
    allow_expr: bool,
    default_bands: u16,
    read: Option<cogzilla_raster::SampleType>,
) -> Result<StatsOptions, EngineError> {
    let view = stats_view(pq);
    core_ogc::build_stats_options_with_bands(&view, allow_expr, default_bands, read)
}

pub(super) use core_ogc::apply_point_filters;
