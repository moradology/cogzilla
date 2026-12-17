//! Thin HTTP adapter over [`crate::api::ogc`], [`cogzilla_tiler::plan::tile`],
//! and [`cogzilla_tiler::statistics::options`].

use crate::api::ogc as core_ogc;
use crate::engine::TileEngine;
use crate::http::Resp;
use crate::http::array_type;
use crate::http::band_request::{build_render_style, to_style_inputs};
use crate::http::parsing::parse_pq_ext_format;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::plain_resp;
use crate::stats::StatsOptions;
use bytes::Bytes;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::TileCoord;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::output::select::data_band_count;
use cogzilla_tiler::plan::tile::{self as core_tile, ResolvedTileRequest};
use cogzilla_tiler::statistics::options as core_stats_opts;
use hyper::StatusCode;
use hyper::header::HeaderValue;
use std::sync::Arc;

pub(super) use cogzilla_tiler::output::select::reads_type;
pub(super) use core_ogc::{
    OgcTilesetParams, build_ogc_tileset_json, build_ogc_tilesets_list, build_stac_render_entry,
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

pub(super) fn lookup_tms_or_404(tms: &str) -> Result<&'static cogzilla_tiler::TmsDef, TilerError> {
    cogzilla_tiler::lookup_tms(tms)
        .ok_or_else(|| TilerError::NotFound(format!("unknown TileMatrixSet '{tms}'")))
}

pub(super) fn map_viewer(
    prefix: &str,
    family: &str,
    tms: &str,
    query: &str,
) -> Result<(Bytes, &'static str), TilerError> {
    lookup_tms_or_404(tms)?;
    let suffix = crate::api::representation::query_suffix(query);
    let html =
        crate::stats::build_map_html(&format!("{prefix}/{family}/{tms}/tilejson.json{suffix}"));
    Ok((Bytes::from(html), "text/html; charset=utf-8"))
}

pub(super) fn ogc_tilesets_list_resp(
    host: &str,
    forwarded_prefix: &str,
    route_prefix: &str,
    raw_query: &str,
    bounds: Option<[f64; 4]>,
) -> (Bytes, &'static str) {
    (
        Bytes::from(
            build_ogc_tilesets_list(host, forwarded_prefix, route_prefix, raw_query, bounds)
                .to_string(),
        ),
        "application/json",
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ogc_tileset_resp(
    host: &str,
    forwarded_prefix: &str,
    route_prefix: &str,
    tms_def: &cogzilla_tiler::TmsDef,
    raw_query: &str,
    bounds: Option<[f64; 4]>,
    minzoom: Option<u8>,
    maxzoom: Option<u8>,
) -> (Bytes, &'static str) {
    let doc = build_ogc_tileset_json(&OgcTilesetParams {
        host,
        forwarded_prefix,
        route_prefix,
        tms_def,
        raw_query,
        bounds,
        minzoom,
        maxzoom,
    });
    (Bytes::from(doc.to_string()), "application/json")
}

pub(super) fn build_wmts_params<'a>(
    host: &'a str,
    family: &'a str,
    title: &'a str,
    bounds: [f64; 4],
    pq: &'a ParsedQuery,
    tile_format: &'a str,
    capabilities_query: &'a str,
) -> crate::stats::WmtsParams<'a> {
    crate::stats::WmtsParams {
        host,
        family,
        title,
        bounds,
        tile_format,
        tile_scale: pq.tile_scale.unwrap_or(1),
        tile_query: capabilities_query,
        capabilities_query,
        use_epsg: pq.use_epsg,
        layer_identifier: None,
    }
}

pub(super) fn effective_bbox_max_size(pq: &ParsedQuery) -> u32 {
    if pq.keys.iter().any(|k| k == "max_size") {
        pq.image_max_size()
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
        core_tile::MultibandDefaultHints {
            bidx_empty: pq.bidx.is_empty(),
            has_expr: pq.expr_raw.is_some(),
            has_algorithm: pq.algorithm.is_some(),
            has_rescale: !pq.rescale.is_empty(),
            colormap_explicit: pq.colormap_explicit,
            has_custom_colormap: pq.custom_colormap_json.is_some()
                || pq.registered_colormap.is_some(),
            has_color_formula: pq.color_formula.is_some(),
        },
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
        &core_tile::AlgorithmBandHints {
            bidx: &pq.bidx,
            algorithm: pq.algorithm.as_deref(),
            has_expr: pq.expr_raw.is_some(),
            is_shown: array_type::shown(pq),
            has_asset_exprs: !pq.asset_exprs.is_empty(),
            default_bands,
        },
    )
}

#[derive(Debug, Clone, Copy)]
pub(super) struct OutputStyleSpec<'a> {
    pub(super) slot_bands: Option<&'a [u16]>,
    pub(super) default_bands: u16,
    pub(super) sample_type: cogzilla_tiler::SampleType,
    pub(super) fmt: OutputFormat,
    pub(super) ct: &'a str,
}

pub(super) async fn build_resolved_style_for_output(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    spec: &OutputStyleSpec<'_>,
) -> Result<RenderStyle, TilerError> {
    let _ = crate::stats::auto_rescale::resolve_cog_rescale(
        engine,
        pq,
        cogs,
        spec.slot_bands,
        spec.default_bands,
        spec.sample_type,
    )
    .await?;
    build_style_for_output(pq, spec.default_bands, spec.sample_type, spec.fmt, spec.ct)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct TileRequestParams<'a> {
    pub(super) tile: TileCoord,
    pub(super) scale_opt: Option<u32>,
    pub(super) ext_opt: Option<&'a str>,
    pub(super) default_bands: u16,
    pub(super) sample_type: cogzilla_tiler::SampleType,
}

/// Source-independent tile-grid, scale, tilesize, and format validation (#3355).
///
/// Run before opening datasets or resolving `rescale=auto` stretches so impossible XYZ coordinates,
/// out-of-range scales, and unsupported formats fail with zero source I/O.
pub(super) fn prevalidate_tile_grid_for_tms(
    pq: &ParsedQuery,
    tile: TileCoord,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    tms_id: &str,
) -> Result<(), TilerError> {
    let eff_ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (_format, _content_type) = parse_pq_ext_format(eff_ext, pq)?;
    let (_, tile_size) = core_tile::validate_tile_grid_for_tms(
        tms_id,
        tile,
        scale_opt,
        pq.has_explicit_tile_size(),
        pq.tile_size,
        pq.buffer,
    )?;
    let max_ts = crate::config::Config::global().max_tilesize;
    if tile_size > max_ts {
        return Err(TilerError::BadRequest(format!(
            "tile size {tile_size} exceeds maximum {max_ts}"
        )));
    }
    Ok(())
}

pub(super) async fn build_resolved_tile_request_for_tms(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    slot_bands: Option<&[u16]>,
    params: &TileRequestParams<'_>,
    tms_id: &str,
    typed_arrays: bool,
) -> Result<(ResolvedTileRequest, &'static str, Option<String>), TilerError> {
    prevalidate_tile_grid_for_tms(pq, params.tile, params.scale_opt, params.ext_opt, tms_id)?;
    let source_cog = cogs.first().map(Arc::as_ref);
    let eff_default_bands = match source_cog {
        Some(c) if params.default_bands == c.index.full_res().samples_per_pixel => {
            data_band_count(c.index.full_res())
        }
        _ => params.default_bands,
    };
    let etag_extra = crate::stats::auto_rescale::resolve_cog_rescale(
        engine,
        pq,
        cogs,
        slot_bands,
        eff_default_bands,
        params.sample_type,
    )
    .await?;
    let (treq, ct) =
        build_tile_request_for_tms(Some(engine), pq, params, tms_id, source_cog, typed_arrays)?;
    Ok((treq, ct, etag_extra))
}

/// Resolved render style, output format, custom colormap, and color formula shared by
/// `/cog/*` and `/stac/*` raster endpoints (`/map`, `/preview`, `/bbox`, `/feature`).
pub(super) struct PreparedRenderStyle {
    pub(super) style: RenderStyle,
    pub(super) fmt: OutputFormat,
    pub(super) jxl_kind: Option<crate::http::format::ScientificJxlKind>,
    pub(super) ct: &'static str,
    pub(super) auto_fmt: bool,
    pub(super) custom_lut: Option<cogzilla_tiler::CustomColormapLookup>,
    pub(super) cf: Option<cogzilla_tiler::ColorFormula>,
    pub(super) geotiff_nodata: Option<String>,
}

pub(super) fn resolve_mosaic_nodata(
    pq: &ParsedQuery,
    common: &cogzilla_tiler::mosaic::render_ops::CommonNodata,
) -> Option<String> {
    resolve_nodata_with(pq, || common.shared().map(str::to_owned))
}

pub(super) fn resolve_geotiff_nodata(
    pq: &ParsedQuery,
    primary_cog: Option<&cogzilla_tiler::OpenedCog>,
) -> Option<String> {
    resolve_nodata_with(pq, || {
        cogzilla_tiler::mosaic::render_ops::CommonNodata::source(primary_cog?)
    })
}

/// Resolve the exact `GDAL_NODATA` tag string (preserving 64-bit integer sentinels `> 2^53`)
/// for GeoTIFF outputs when `return_mask=false`, `unscale=false`, and no band-math expression
/// is active.
fn resolve_nodata_with(
    pq: &ParsedQuery,
    inherited: impl FnOnce() -> Option<String>,
) -> Option<String> {
    if pq.return_mask || pq.unscale || pq.expr_raw.is_some() {
        return None;
    }
    if let Some(v) = pq.nodata_i64 {
        return Some(v.to_string());
    }
    if let Some(v) = pq.nodata_u64 {
        return Some(v.to_string());
    }
    if let Some(v) = pq.nodata {
        return Some(format!("{v}"));
    }
    inherited()
}

#[derive(Debug, Clone, Copy)]
pub(super) struct FinalizeOutputSpec {
    pub(super) out_w: u32,
    pub(super) out_h: u32,
    pub(super) out_bbox: [f64; 4],
    pub(super) out_epsg: u16,
    pub(super) has_typed_retype: bool,
    pub(super) set_geo_meta: bool,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PreparedStyleSpec<'a> {
    pub(super) raw_fmt: OutputFormat,
    pub(super) ct: &'static str,
    pub(super) auto_fmt: bool,
    pub(super) sample_type: cogzilla_tiler::SampleType,
    pub(super) primary_cog: Option<&'a cogzilla_tiler::OpenedCog>,
    pub(super) single_source: bool,
}

impl PreparedRenderStyle {
    pub(super) fn to_render_plan(
        &self,
        pq: &ParsedQuery,
        resample: cogzilla_tiler::ResampleMode,
        nodata_override: Option<f64>,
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
            custom_algorithm: pq.custom_algorithm_invocation(),
            color_formula: self.cf.clone(),
            ortho,
        }
    }

    pub(super) fn finalize_output_product(
        &self,
        pq: &ParsedQuery,
        data: Bytes,
        spec: FinalizeOutputSpec,
        geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    ) -> Result<(cogzilla_tiler::output::finalize::ArrayProduct, &'static str), TilerError> {
        let out = crate::http::array_resolve::try_finalize_array_product_with_nodata(
            data,
            self.ct,
            self.fmt,
            self.jxl_kind,
            self.auto_fmt,
            spec.out_w,
            spec.out_h,
            spec.out_bbox,
            spec.out_epsg,
            pq.jpeg_quality,
            pq.return_mask,
            self.geotiff_nodata.as_deref(),
            crate::http::array_resolve::geotiff_stage_options(
                pq,
                self.fmt,
                self.ct,
                spec.has_typed_retype,
            ),
        )?;
        if spec.set_geo_meta {
            *geo_meta = Some((spec.out_bbox, Some(spec.out_epsg), false));
        }
        Ok(out)
    }

    #[cfg(test)]
    pub(super) fn finalize_output(
        &self,
        pq: &ParsedQuery,
        data: Bytes,
        spec: FinalizeOutputSpec,
        geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    ) -> Result<(Bytes, &'static str), TilerError> {
        let (product, ct) = self.finalize_output_product(pq, data, spec, geo_meta)?;
        Ok((product.into_bytes(), ct))
    }
}

pub(super) fn finalize_prepared_render_style<A: crate::http::format::StacAssetLike>(
    pq: &ParsedQuery,
    _assets: &[A],
    style: RenderStyle,
    spec: &PreparedStyleSpec<'_>,
) -> Result<PreparedRenderStyle, TilerError> {
    let jxl_kind = if spec.auto_fmt {
        None
    } else {
        crate::http::format::wants_scientific_jxl(
            spec.raw_fmt,
            spec.ct,
            pq,
            spec.primary_cog,
            &style,
            spec.sample_type,
        )?
    };
    let fmt = if spec.auto_fmt {
        OutputFormat::RawRgba
    } else {
        crate::http::format::render_output_format(
            spec.raw_fmt,
            spec.ct,
            pq,
            spec.primary_cog,
            &style,
            spec.sample_type,
            spec.single_source,
        )
    };
    let custom_lut =
        crate::http::request_helpers::resolve_custom_lut_opt(pq, spec.primary_cog, &style)?;
    let cf = pq.parse_color_formula()?;
    let geotiff_nodata = resolve_geotiff_nodata(pq, spec.primary_cog);
    Ok(PreparedRenderStyle {
        style,
        fmt,
        jxl_kind,
        ct: spec.ct,
        auto_fmt: spec.auto_fmt,
        custom_lut,
        cf,
        geotiff_nodata,
    })
}

pub(super) fn build_style_for_output(
    pq: &ParsedQuery,
    default_bands: u16,
    sample_type: cogzilla_tiler::SampleType,
    fmt: OutputFormat,
    ct: &str,
) -> Result<RenderStyle, TilerError> {
    let style = build_render_style(pq, default_bands, sample_type)?;
    let style = maybe_upgrade_multiband_default(style, fmt, ct, pq, default_bands);
    let style = keep_algorithm_bands(style, fmt, ct, pq, default_bands);
    core_tile::validate_numeric_stack(&style)?;
    core_tile::upgrade_scientific_jxl_multiband_default(
        style,
        fmt,
        ct,
        core_tile::MultibandDefaultHints {
            bidx_empty: pq.bidx.is_empty(),
            has_expr: pq.expr_raw.is_some(),
            has_algorithm: pq.algorithm.is_some(),
            has_rescale: !pq.rescale.is_empty(),
            colormap_explicit: pq.colormap_explicit,
            has_custom_colormap: pq.custom_colormap_json.is_some()
                || pq.registered_colormap.is_some(),
            has_color_formula: pq.color_formula.is_some(),
        },
        &core_tile::AlgorithmBandHints {
            bidx: &pq.bidx,
            algorithm: pq.algorithm.as_deref(),
            has_expr: pq.expr_raw.is_some(),
            is_shown: array_type::shown(pq),
            has_asset_exprs: !pq.asset_exprs.is_empty(),
            default_bands,
        },
        sample_type,
        pq.return_mask,
    )
}

pub(super) fn build_tile_request(
    engine: Option<&TileEngine>,
    pq: &ParsedQuery,
    params: &TileRequestParams<'_>,
    is_crs84: bool,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
) -> Result<(ResolvedTileRequest, &'static str), TilerError> {
    let tms_id = if is_crs84 {
        "WorldCRS84Quad"
    } else {
        "WebMercatorQuad"
    };
    build_tile_request_for_tms(engine, pq, params, tms_id, source_cog, false)
}

pub(super) fn tile_inputs(pq: &ParsedQuery) -> core_tile::TileInputs<'_> {
    core_tile::TileInputs {
        style: to_style_inputs(pq),
        format_param: pq.format_param.as_deref(),
        webp_quality: pq.webp_quality,
        jpeg_quality: pq.jpeg_quality,
        jxl_quality: pq.jxl_quality,
        quality_lossless: pq.quality_lossless,
        accept_negotiated: pq.negotiation.is_chosen(),
        pixel_selection: pq.pixel_selection,
        has_explicit_tile_size: pq.has_explicit_tile_size(),
        tile_size: pq.tile_size,
        buffer: pq.buffer,
        reproject: pq.reproject,
        is_shown: array_type::shown(pq),
        has_asset_exprs: !pq.asset_exprs.is_empty(),
        has_color_formula: pq.color_formula.is_some(),
        return_mask: pq.return_mask,
        colormap_2d: pq.colormap_2d,
        vector_field: pq.vector_field_route,
    }
}

pub(super) fn build_tile_request_for_tms(
    engine: Option<&TileEngine>,
    pq: &ParsedQuery,
    params: &TileRequestParams<'_>,
    tms_id: &str,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    typed_arrays: bool,
) -> Result<(ResolvedTileRequest, &'static str), TilerError> {
    let view = tile_inputs(pq);
    let (treq, ct) = core_tile::build_tile_request_for_tms(
        engine.map(|e| e.tiler.as_ref()),
        params.tile,
        params.scale_opt,
        params.ext_opt,
        &view,
        params.default_bands,
        params.sample_type,
        tms_id,
        source_cog,
        typed_arrays,
    )?;
    let max_ts = crate::config::Config::global().max_tilesize;
    if treq.tile_size > max_ts {
        return Err(TilerError::BadRequest(format!(
            "tile size {} exceeds maximum {max_ts}",
            treq.tile_size
        )));
    }
    Ok((treq, ct))
}

pub(super) fn stats_inputs(pq: &ParsedQuery) -> core_stats_opts::StatsInputs<'_> {
    use crate::http::query::HistogramBinsSpec;
    let (histogram_bins, histogram_edges) = match &pq.histogram_bins {
        Some(HistogramBinsSpec::Count(n)) => (Some(n.get() as usize), None),
        Some(HistogramBinsSpec::Edges(edges)) => (None, Some(edges.as_slice())),
        None => (None, None),
    };
    core_stats_opts::StatsInputs {
        resample: pq.resample,
        percentiles: &pq.percentiles,
        histogram_bins,
        histogram_edges,
        histogram_range: pq.histogram_range,
        categorical: pq.categorical,
        categories: &pq.categories,
        bidx: &pq.bidx,
        width: pq.width,
        height: pq.height,
        max_size_explicit: pq.max_size.as_limit().is_some()
            && pq.keys.iter().any(|k| k == "max_size"),
        area_weighted: pq.area_weighted,
        expr_raw: pq.expr_raw.as_deref(),
        algorithm: pq.algorithm.as_deref(),
        cast_dtype: pq.cast_dtype.as_deref(),
        threshold: pq.threshold,
        unscale: pq.unscale,
        band_math_type: pq.band_math_type,
    }
}

#[cfg(test)]
pub(super) fn compile_stats_parts(
    pq: &ParsedQuery,
    parts: Vec<(String, String)>,
    read: Option<cogzilla_tiler::SampleType>,
) -> Result<core_stats_opts::CompiledStatsParts, TilerError> {
    let inputs = stats_inputs(pq);
    core_stats_opts::compile_stats_parts(&inputs, parts, read)
}

pub(super) fn build_stats_options(
    pq: &ParsedQuery,
    allow_expr: bool,
) -> Result<StatsOptions, TilerError> {
    build_stats_options_with_bands(pq, allow_expr, 0, None)
}

pub(super) fn build_stats_options_with_bands(
    pq: &ParsedQuery,
    allow_expr: bool,
    default_bands: u16,
    read: Option<cogzilla_tiler::SampleType>,
) -> Result<StatsOptions, TilerError> {
    let inputs = stats_inputs(pq);
    let mut opts =
        core_stats_opts::build_stats_options_with_bands(&inputs, allow_expr, default_bands, read)?;
    opts.dst_crs = pq.dst_crs.as_ref().map(|(crs, _)| crs.clone());
    Ok(opts)
}

pub(super) use core_ogc::apply_point_filters;

#[cfg(test)]
mod tests;
