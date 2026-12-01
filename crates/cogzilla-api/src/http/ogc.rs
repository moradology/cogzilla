//! Thin HTTP adapter over [`crate::api::ogc`], [`cogzilla_tiler::plan::tile`],
//! and [`cogzilla_tiler::statistics::options`].

use crate::http::array_type;
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::{ExprProgram, OutputFormat};
use cogzilla_tiler::deps::proj::TileCoord;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::plan::tile::{self as core_tile, ResolvedTileRequest};
use cogzilla_tiler::statistics::options as core_stats_opts;
use crate::engine::{EngineError, TileEngine};
use crate::http::Resp;
use crate::http::band_request::{build_render_style, to_style_inputs};
use crate::http::parsing::parse_ext_format;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::plain_resp;
use crate::stats::StatsOptions;
use hyper::StatusCode;
use hyper::header::HeaderValue;
use std::sync::Arc;
use cogzilla_tiler::output::select::data_band_count;
use crate::api::ogc as core_ogc;

pub(super) use cogzilla_tiler::output::select::reads_type;
pub(super) use core_ogc::{
    build_ogc_tileset_json, build_ogc_tilesets_list, build_stac_render_entry,
    percent_encode_component, strip_null_object_fields, utc_now_rfc3339,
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
    core_tile::maybe_upgrade_multiband_default(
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
    core_tile::keep_algorithm_bands(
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
    cogs: &[Arc<cogzilla_tiler::deps::io::OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: u16,
    sample_type: cogzilla_tiler::deps::raster::SampleType,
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
    cogs: &[Arc<cogzilla_tiler::deps::io::OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: u16,
    sample_type: cogzilla_tiler::deps::raster::SampleType,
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

/// Resolved render style, output format, custom colormap, and color formula shared by
/// `/cog/*` and `/stac/*` raster endpoints (`/map`, `/preview`, `/bbox`, `/feature`).
pub(super) struct PreparedRenderStyle {
    pub(super) style: RenderStyle,
    pub(super) fmt: OutputFormat,
    pub(super) ct: &'static str,
    pub(super) auto_fmt: bool,
    pub(super) custom_lut: Option<cogzilla_tiler::deps::kernel::CustomColormap>,
    pub(super) cf: Option<cogzilla_tiler::deps::kernel::ColorFormula>,
}

impl PreparedRenderStyle {
    pub(super) fn to_render_plan(
        &self,
        pq: &ParsedQuery,
        resample: cogzilla_tiler::deps::kernel::ResampleMode,
        nodata_override: Option<f32>,
        ortho: cogzilla_tiler::ortho::OrthoOptions,
    ) -> cogzilla_tiler::RenderPlan {
        cogzilla_tiler::RenderPlan {
            style: self.style.clone(),
            format: cogzilla_tiler::TilerOutputFormat::Raster(self.fmt),
            resample,
            unscale: pq.unscale,
            nodata_override,
            return_mask: pq.return_mask,
            buffer_px: 0,
            custom_colormap: self.custom_lut.clone(),
            color_formula: self.cf.clone(),
            ortho,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_output(
        &self,
        pq: &ParsedQuery,
        data: Bytes,
        out_w: u32,
        out_h: u32,
        out_bbox: [f64; 4],
        out_epsg: u16,
        has_typed_retype: bool,
        set_geo_meta: bool,
        geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    ) -> (Bytes, &'static str) {
        let out = crate::http::array_resolve::finalize_image_output(
            data,
            self.ct,
            self.fmt,
            self.auto_fmt,
            out_w,
            out_h,
            out_bbox,
            out_epsg,
            pq.jpeg_quality,
            pq.return_mask,
            crate::http::array_resolve::geotiff_stage_options(pq, self.fmt, self.ct, has_typed_retype),
        );
        if set_geo_meta {
            *geo_meta = Some((out_bbox, Some(out_epsg), false));
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_prepared_render_style<A: crate::http::format::StacAssetLike>(
    pq: &ParsedQuery,
    assets: &[A],
    slot_bands: Option<&[u16]>,
    mut style: RenderStyle,
    raw_fmt: OutputFormat,
    ct: &'static str,
    auto_fmt: bool,
    sample_type: cogzilla_tiler::deps::raster::SampleType,
    primary_cog: Option<&cogzilla_tiler::deps::io::OpenedCog>,
    single_source: bool,
) -> Result<PreparedRenderStyle, EngineError> {
    let fmt = if auto_fmt {
        OutputFormat::RawRgba
    } else {
        crate::http::format::render_output_format(
            raw_fmt,
            ct,
            pq,
            primary_cog,
            &style,
            sample_type,
            single_source,
        )
    };
    if pq.unscale {
        crate::http::band_request::apply_unscale_cogs(&mut style, assets, slot_bands);
    }
    let custom_lut = crate::http::request_helpers::resolve_custom_lut_opt(pq, primary_cog, &style)?;
    let cf = pq.parse_color_formula()?;
    Ok(PreparedRenderStyle {
        style,
        fmt,
        ct,
        auto_fmt,
        custom_lut,
        cf,
    })
}

pub(super) fn build_style_for_output(
    pq: &ParsedQuery,
    default_bands: u16,
    sample_type: cogzilla_tiler::deps::raster::SampleType,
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
    sample_type: cogzilla_tiler::deps::raster::SampleType,
    is_crs84: bool,
    source_cog: Option<&cogzilla_tiler::deps::io::OpenedCog>,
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
    sample_type: cogzilla_tiler::deps::raster::SampleType,
    tms_id: &str,
    source_cog: Option<&cogzilla_tiler::deps::io::OpenedCog>,
    typed_arrays: bool,
) -> Result<(ResolvedTileRequest, &'static str), EngineError> {
    let view = core_tile::TileInputs {
        style: to_style_inputs(pq),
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
    let (treq, ct) = core_tile::build_tile_request_for_tms(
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

fn stats_inputs(pq: &ParsedQuery) -> core_stats_opts::StatsInputs<'_> {
    core_stats_opts::StatsInputs {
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
    read: Option<cogzilla_tiler::deps::raster::SampleType>,
) -> Result<(Vec<(String, ExprProgram)>, Option<cogzilla_tiler::deps::zonal::histogram::HistDtype>), EngineError> {
    let inputs = stats_inputs(pq);
    core_stats_opts::compile_stats_parts(&inputs, parts, read)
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
    read: Option<cogzilla_tiler::deps::raster::SampleType>,
) -> Result<StatsOptions, EngineError> {
    let inputs = stats_inputs(pq);
    core_stats_opts::build_stats_options_with_bands(&inputs, allow_expr, default_bands, read)
}

pub(super) use core_ogc::apply_point_filters;
