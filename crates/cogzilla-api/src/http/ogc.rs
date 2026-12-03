//! Thin HTTP adapter over [`crate::api::ogc`], [`cogzilla_tiler::plan::tile`],
//! and [`cogzilla_tiler::statistics::options`].

use crate::http::array_type;
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::OutputFormat;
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
        core_tile::MultibandDefaultHints {
            bidx_empty: pq.bidx.is_empty(),
            has_expr: pq.expr_raw.is_some(),
            has_algorithm: pq.algorithm.is_some(),
            has_rescale: !pq.rescale.is_empty(),
            colormap_explicit: pq.colormap_explicit,
            has_custom_colormap: pq.custom_colormap_json.is_some(),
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
    #[allow(dead_code)]
    pub(super) slot_bands: Option<&'a [u16]>,
    pub(super) default_bands: u16,
    pub(super) sample_type: cogzilla_tiler::deps::raster::SampleType,
    pub(super) fmt: OutputFormat,
    pub(super) ct: &'a str,
}

pub(super) async fn build_resolved_style_for_output(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    cogs: &[Arc<cogzilla_tiler::deps::io::OpenedCog>],
    spec: &OutputStyleSpec<'_>,
) -> Result<RenderStyle, EngineError> {
    let _ = crate::stats::auto_rescale::resolve_cog_rescale(
        engine, pq, cogs, spec.slot_bands, spec.default_bands, spec.sample_type,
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
    pub(super) sample_type: cogzilla_tiler::deps::raster::SampleType,
}

pub(super) async fn build_resolved_tile_request_for_tms(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    cogs: &[Arc<cogzilla_tiler::deps::io::OpenedCog>],
    slot_bands: Option<&[u16]>,
    params: &TileRequestParams<'_>,
    tms_id: &str,
    typed_arrays: bool,
) -> Result<(ResolvedTileRequest, &'static str, Option<String>), EngineError> {
    let eff_ext = params.ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (_format, _content_type) = parse_ext_format(eff_ext, pq.webp_quality, pq.jpeg_quality)?;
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
    let (treq, ct) = build_tile_request_for_tms(
        Some(engine),
        pq,
        params,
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
    pub(super) geotiff_nodata: Option<String>,
}

/// Resolve the exact `GDAL_NODATA` tag string (preserving 64-bit integer sentinels `> 2^53`)
/// for GeoTIFF outputs when `return_mask=false`, `unscale=false`, and no band-math expression
/// is active.
pub(super) fn resolve_geotiff_nodata(
    pq: &ParsedQuery,
    primary_cog: Option<&cogzilla_tiler::deps::io::OpenedCog>,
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
    let cog = primary_cog?;
    if let Some(v) = cog.index.nodata_i64 {
        return Some(v.to_string());
    }
    if let Some(v) = cog.index.nodata_u64 {
        return Some(v.to_string());
    }
    cog.index.nodata_f64.map(|v| format!("{v}"))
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
    #[allow(dead_code)]
    pub(super) slot_bands: Option<&'a [u16]>,
    pub(super) raw_fmt: OutputFormat,
    pub(super) ct: &'static str,
    pub(super) auto_fmt: bool,
    pub(super) sample_type: cogzilla_tiler::deps::raster::SampleType,
    pub(super) primary_cog: Option<&'a cogzilla_tiler::deps::io::OpenedCog>,
    pub(super) single_source: bool,
}

impl PreparedRenderStyle {
    pub(super) fn to_render_plan(
        &self,
        pq: &ParsedQuery,
        resample: cogzilla_tiler::deps::kernel::ResampleMode,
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
            color_formula: self.cf.clone(),
            ortho,
        }
    }

    pub(super) fn finalize_output(
        &self,
        pq: &ParsedQuery,
        data: Bytes,
        spec: FinalizeOutputSpec,
        geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    ) -> (Bytes, &'static str) {
        let out = crate::http::array_resolve::finalize_image_output_with_nodata(
            data,
            self.ct,
            self.fmt,
            self.auto_fmt,
            spec.out_w,
            spec.out_h,
            spec.out_bbox,
            spec.out_epsg,
            pq.jpeg_quality,
            pq.return_mask,
            self.geotiff_nodata.as_deref(),
            crate::http::array_resolve::geotiff_stage_options(pq, self.fmt, self.ct, spec.has_typed_retype),
        );
        if spec.set_geo_meta {
            *geo_meta = Some((spec.out_bbox, Some(spec.out_epsg), false));
        }
        out
    }
}

pub(super) fn finalize_prepared_render_style<A: crate::http::format::StacAssetLike>(
    pq: &ParsedQuery,
    _assets: &[A],
    style: RenderStyle,
    spec: &PreparedStyleSpec<'_>,
) -> Result<PreparedRenderStyle, EngineError> {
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
    let custom_lut = crate::http::request_helpers::resolve_custom_lut_opt(pq, spec.primary_cog, &style)?;
    let cf = pq.parse_color_formula()?;
    let geotiff_nodata = resolve_geotiff_nodata(pq, spec.primary_cog);
    Ok(PreparedRenderStyle {
        style,
        fmt,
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
    sample_type: cogzilla_tiler::deps::raster::SampleType,
    fmt: OutputFormat,
    ct: &str,
) -> Result<RenderStyle, EngineError> {
    let style = build_render_style(pq, default_bands, sample_type)?;
    let style = maybe_upgrade_multiband_default(style, fmt, ct, pq, default_bands);
    Ok(keep_algorithm_bands(style, fmt, ct, pq, default_bands))
}

pub(super) fn build_tile_request(
    engine: Option<&TileEngine>,
    pq: &ParsedQuery,
    params: &TileRequestParams<'_>,
    is_crs84: bool,
    source_cog: Option<&cogzilla_tiler::deps::io::OpenedCog>,
) -> Result<(ResolvedTileRequest, &'static str), EngineError> {
    let tms_id = if is_crs84 {
        "WorldCRS84Quad"
    } else {
        "WebMercatorQuad"
    };
    build_tile_request_for_tms(engine, pq, params, tms_id, source_cog, false)
}

pub(super) fn build_tile_request_for_tms(
    engine: Option<&TileEngine>,
    pq: &ParsedQuery,
    params: &TileRequestParams<'_>,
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
) -> Result<core_stats_opts::CompiledStatsParts, EngineError> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query;
    use cogzilla_tiler::deps::kernel::ResampleMode;
    use cogzilla_tiler::deps::raster::SampleType;
    use http_body_util::BodyExt;
    use hyper::header::{ALLOW, CONTENT_TYPE};

    #[tokio::test]
    async fn method_not_allowed_opt_and_resp_set_status_body_and_allow_header() {
        let resp = method_not_allowed_resp("GET, HEAD, OPTIONS");
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(resp.headers().get(ALLOW).unwrap(), "GET, HEAD, OPTIONS");
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "application/json");
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["detail"], "Method Not Allowed");

        let none_resp = method_not_allowed_opt(None);
        assert_eq!(none_resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert!(none_resp.headers().get(ALLOW).is_none());

        // Invalid header value (CRLF) is silently omitted rather than panicking.
        let invalid_resp = method_not_allowed_opt(Some("GET\r\nX-Injected: 1"));
        assert_eq!(invalid_resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert!(invalid_resp.headers().get(ALLOW).is_none());
    }

    #[test]
    fn effective_bbox_max_size_defaults_to_4096_unless_explicit() {
        let pq_default = parse_query(None);
        assert_eq!(effective_bbox_max_size(&pq_default), 4096);

        let pq_explicit = parse_query(Some("max_size=512"));
        assert_eq!(effective_bbox_max_size(&pq_explicit), 512);
    }

    #[test]
    fn build_style_for_output_handles_multiband_upgrade_and_algorithm_bands() {
        let pq = parse_query(None);
        // 4-band dataset requested as GeoTIFF upgrades default style to include all bands.
        let tiff_style = build_style_for_output(
            &pq,
            4,
            SampleType::Uint8,
            OutputFormat::RawF32,
            "image/tiff; application=geotiff",
        )
        .unwrap();
        assert_eq!(tiff_style.output_bands(), 4);

        // Explicit bidx overrides multiband default.
        let pq_bidx = parse_query(Some("bidx=2"));
        let single_style = build_style_for_output(
            &pq_bidx,
            4,
            SampleType::Uint8,
            OutputFormat::Png,
            "image/png",
        )
        .unwrap();
        assert_eq!(single_style.output_bands(), 1);

        // Hillshade algorithm retains its required band style.
        let pq_alg = parse_query(Some("algorithm=hillshade"));
        let alg_style = build_style_for_output(
            &pq_alg,
            1,
            SampleType::Float32,
            OutputFormat::Png,
            "image/png",
        )
        .unwrap();
        assert!(alg_style.output_bands() >= 1);
    }

    #[test]
    fn finalize_prepared_render_style_to_render_plan_and_finalize_output() {
        let pq = parse_query(Some("color_formula=Gamma RGB 1.5&unscale=false&return_mask=false"));
        let style = build_style_for_output(&pq, 3, SampleType::Uint8, OutputFormat::Png, "image/png").unwrap();
        let assets: [Arc<cogzilla_tiler::deps::io::OpenedCog>; 0] = [];
        let prepared = finalize_prepared_render_style(
            &pq,
            &assets,
            style.clone(),
            &PreparedStyleSpec {
                slot_bands: None,
                raw_fmt: OutputFormat::Png,
                ct: "image/png",
                auto_fmt: true,
                sample_type: SampleType::Uint8,
                primary_cog: None,
                single_source: true,
            },
        )
        .unwrap();
        assert_eq!(prepared.fmt, OutputFormat::RawRgba);
        assert!(prepared.cf.is_some());
        assert!(prepared.auto_fmt);

        let plan = prepared.to_render_plan(
            &pq,
            ResampleMode::Bilinear,
            Some(-9999.0),
            pq.ortho_options(),
        );
        assert_eq!(plan.resample, ResampleMode::Bilinear);
        assert_eq!(plan.nodata_override, Some(-9999.0));
        assert!(!plan.return_mask);
        assert!(plan.color_formula.is_some());

        // finalize_output auto-selects JPEG for fully opaque RGBA and PNG when transparent,
        // and sets geo_meta only when spec.set_geo_meta is true.
        let pq_mask = parse_query(Some("return_mask=true"));
        let opaque_rgba = Bytes::from(vec![255u8; 2 * 2 * 4]);
        let mut geo_meta = None;
        let (_out_bytes, out_ct) = prepared.finalize_output(
            &pq_mask,
            opaque_rgba,
            FinalizeOutputSpec {
                out_w: 2,
                out_h: 2,
                out_bbox: [0.0, 0.0, 10.0, 10.0],
                out_epsg: 4326,
                has_typed_retype: false,
                set_geo_meta: false,
            },
            &mut geo_meta,
        );
        assert_eq!(out_ct, "image/jpeg");
        assert!(geo_meta.is_none());

        let mut transparent_rgba = vec![255u8; 2 * 2 * 4];
        transparent_rgba[3] = 0;
        let (_out_bytes2, out_ct2) = prepared.finalize_output(
            &pq_mask,
            Bytes::from(transparent_rgba),
            FinalizeOutputSpec {
                out_w: 2,
                out_h: 2,
                out_bbox: [1.0, 2.0, 3.0, 4.0],
                out_epsg: 3857,
                has_typed_retype: false,
                set_geo_meta: true,
            },
            &mut geo_meta,
        );
        assert_eq!(out_ct2, "image/png");
        assert_eq!(geo_meta, Some(([1.0, 2.0, 3.0, 4.0], Some(3857), false)));

        // Invalid color formula is rejected.
        let pq_bad_cf = parse_query(Some("color_formula=BogusOp 1.0"));
        let err = finalize_prepared_render_style(
            &pq_bad_cf,
            &assets,
            style,
            &PreparedStyleSpec {
                slot_bands: None,
                raw_fmt: OutputFormat::Png,
                ct: "image/png",
                auto_fmt: false,
                sample_type: SampleType::Uint8,
                primary_cog: None,
                single_source: true,
            },
        )
        .err()
        .unwrap();
        assert!(matches!(err, EngineError::BadRequest(_)));
    }

    #[test]
    fn build_tile_request_and_for_tms_validate_tms_format_and_max_tilesize() {
        let pq = parse_query(Some("format=webp"));
        let params = TileRequestParams {
            tile: TileCoord { z: 1, x: 0, y: 0 },
            scale_opt: None,
            ext_opt: None,
            default_bands: 3,
            sample_type: SampleType::Uint8,
        };
        let (treq_wm, ct_wm) = build_tile_request(None, &pq, &params, false, None).unwrap();
        assert_eq!(ct_wm, "image/webp");
        assert_eq!(treq_wm.tile_size, 256);

        let (treq_crs84, ct_crs84) = build_tile_request(None, &pq, &params, true, None).unwrap();
        assert_eq!(ct_crs84, "image/webp");
        assert_eq!(treq_crs84.tile_size, 256);

        // Explicit ext_opt overrides pq.format_param.
        let params_png = TileRequestParams { ext_opt: Some("png"), ..params };
        let (_, ct_png) = build_tile_request(None, &pq, &params_png, false, None).unwrap();
        assert_eq!(ct_png, "image/png");

        // Unknown format extension returns an error.
        let params_bad_ext = TileRequestParams { ext_opt: Some("not_a_format"), ..params };
        let err_ext = build_tile_request_for_tms(None, &pq, &params_bad_ext, "WebMercatorQuad", None, false);
        assert!(err_ext.is_err());

        // Out-of-range scale_opt is rejected.
        let params_bad_scale = TileRequestParams { scale_opt: Some(9), ..params };
        let err_scale = build_tile_request(None, &pq, &params_bad_scale, false, None).unwrap_err();
        assert!(matches!(err_scale, EngineError::BadRequest(_)));

        // Tile size exceeding global max_tilesize is rejected with BadRequest.
        let mut pq_big = parse_query(Some("tilesize=256"));
        pq_big.tile_size = crate::config::Config::global().max_tilesize + 1;
        let err_big = build_tile_request(None, &pq_big, &params, false, None).unwrap_err();
        assert!(
            matches!(&err_big, EngineError::BadRequest(msg) if msg.contains("exceeds maximum")),
            "expected max tilesize error, got {err_big:?}"
        );
    }

    #[test]
    fn build_stats_options_and_compile_stats_parts_enforce_expr_and_options() {
        let pq_expr = parse_query(Some("expression=b1*2&p=5&p=95&histogram_bins=12&categorical=true"));
        let opts_no_expr = build_stats_options(&pq_expr, false).unwrap();
        assert!(opts_no_expr.expressions.is_none());
        let opts = build_stats_options(&pq_expr, true).unwrap();
        assert!(opts.expressions.is_some());
        assert_eq!(opts.percentiles, vec![5.0, 95.0]);
        assert_eq!(opts.histogram_bins, 12);
        assert!(opts.categorical);

        let pq_plain = parse_query(Some("bidx=1&max_size=256"));
        let opts_plain = build_stats_options_with_bands(&pq_plain, false, 3, Some(SampleType::Uint16)).unwrap();
        assert_eq!(opts_plain.bidx, Some(vec![1]));

        let compiled = compile_stats_parts(
            &pq_plain,
            vec![("ndvi".to_string(), "(b2-b1)/(b2+b1)".to_string())],
            Some(SampleType::Float32),
        );
        assert!(compiled.is_ok());

        let bad_compiled = compile_stats_parts(
            &pq_plain,
            vec![("broken".to_string(), "b1 + *".to_string())],
            Some(SampleType::Float32),
        );
        assert!(bad_compiled.is_err());
    }

    struct TempTif {
        path: std::path::PathBuf,
    }

    impl TempTif {
        fn create(
            bands: usize,
            sample_type: SampleType,
            values: &[f64],
            w: u32,
            h: u32,
        ) -> Self {
            use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cogzilla_ogc_unit_{}_{id}.tif",
                std::process::id()
            ));
            let tif = write_geotiff_typed_f64(
                values,
                bands,
                sample_type,
                GeoTiffGridSpec::uncompressed(w, h, [0.0, 0.0, 10.0, 10.0], 4326, false),
            );
            std::fs::write(&path, tif.as_ref()).unwrap();
            Self { path }
        }

        fn url(&self) -> String {
            self.path.to_string_lossy().to_string()
        }
    }

    impl Drop for TempTif {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn build_style_for_output_respects_hints_that_disable_multiband_upgrade() {
        // Explicit colormap on a 4-band dataset without bidx is rejected (cannot apply to 3-band RGB).
        let pq_cm = parse_query(Some("colormap_name=viridis"));
        let err_cm = build_style_for_output(
            &pq_cm,
            4,
            SampleType::Uint8,
            OutputFormat::RawF32,
            "image/tiff; application=geotiff",
        )
        .unwrap_err();
        assert!(matches!(err_cm, EngineError::BadRequest(_)));

        // When explicit rescale, expression, or color_formula is set on a 4-band
        // GeoTIFF request, maybe_upgrade_multiband_default does not auto-upgrade to all 4 bands.
        for qs in [
            "rescale=0,100",
            "expression=b1",
            "color_formula=Gamma RGB 1.2",
        ] {
            let pq = parse_query(Some(qs));
            let style = build_style_for_output(
                &pq,
                4,
                SampleType::Uint8,
                OutputFormat::RawRgba,
                "image/tiff; application=geotiff",
            )
            .unwrap();
            assert_ne!(
                style.output_bands(),
                4,
                "expected query {qs:?} not to auto-upgrade to 4 bands"
            );
        }
    }

    #[test]
    fn build_stats_options_forwards_histogram_categories_dims_and_rejects_bad_expr() {
        let pq = parse_query(Some(
            "histogram_bins=0,50,100&histogram_range=0,100&c=1,2&width=64&height=32&max_size=0",
        ));
        let opts = build_stats_options(&pq, false).unwrap();
        assert_eq!(opts.histogram_edges.as_deref(), Some(&[0.0, 50.0, 100.0][..]));
        assert_eq!(opts.histogram_range, Some((0.0, 100.0)));
        assert_eq!(opts.categories, Some(vec![1.0, 2.0]));
        assert_eq!(opts.width, Some(64));
        assert_eq!(opts.height, Some(32));

        let pq_bad_expr = parse_query(Some("expression=b1 + *"));
        assert!(build_stats_options(&pq_bad_expr, true).is_err());
    }

    #[tokio::test]
    async fn finalize_prepared_render_style_handles_non_auto_fmt_unscale_and_custom_colormap() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create(1, SampleType::Uint8, &[10.0; 16], 4, 4);
        let cogs = crate::http::request_helpers::open_query_urls(&engine, &[tif.url()], None)
            .await
            .unwrap();

        // Non-auto PNG format + unscale=true + custom colormap JSON.
        let pq = parse_query(Some(
            "unscale=true&colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%2C%22255%22%3A%5B255%2C255%2C255%2C255%5D%7D",
        ));
        let style = build_style_for_output(&pq, 1, SampleType::Uint8, OutputFormat::Png, "image/png").unwrap();
        let prepared = finalize_prepared_render_style(
            &pq,
            &cogs,
            style.clone(),
            &PreparedStyleSpec {
                slot_bands: Some(&[1]),
                raw_fmt: OutputFormat::Png,
                ct: "image/png",
                auto_fmt: false,
                sample_type: SampleType::Uint8,
                primary_cog: Some(&cogs[0]),
                single_source: true,
            },
        )
        .unwrap();
        assert!(!prepared.auto_fmt);
        assert_eq!(prepared.fmt, OutputFormat::Png);
        assert!(prepared.custom_lut.is_some());

        // Malformed custom colormap JSON returns BadRequest.
        let pq_bad_cm = parse_query(Some("colormap=%7Bnot-valid-json"));
        let err = finalize_prepared_render_style(
            &pq_bad_cm,
            &cogs,
            style,
            &PreparedStyleSpec {
                slot_bands: None,
                raw_fmt: OutputFormat::Png,
                ct: "image/png",
                auto_fmt: false,
                sample_type: SampleType::Uint8,
                primary_cog: Some(&cogs[0]),
                single_source: true,
            },
        )
        .err()
        .unwrap();
        assert!(matches!(err, EngineError::BadRequest(_)));
    }

    #[tokio::test]
    async fn build_resolved_style_for_output_resolves_auto_rescale_and_slot_bands() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create(
            1,
            SampleType::Float32,
            &[
                10.0, 20.0, 30.0, 40.0,
                15.0, 25.0, 35.0, 45.0,
                12.0, 22.0, 32.0, 42.0,
                18.0, 28.0, 38.0, 48.0,
            ],
            4,
            4,
        );
        let cogs = crate::http::request_helpers::open_query_urls(&engine, &[tif.url()], None)
            .await
            .unwrap();

        let mut pq = parse_query(Some("rescale=auto"));
        let style = build_resolved_style_for_output(
            &engine,
            &mut pq,
            &cogs,
            &OutputStyleSpec {
                slot_bands: Some(&[1]),
                default_bands: 1,
                sample_type: SampleType::Float32,
                fmt: OutputFormat::Png,
                ct: "image/png",
            },
        )
        .await
        .unwrap();
        assert_eq!(style.output_bands(), 1);
        assert!(!pq.rescale.is_empty(), "expected auto rescale to populate pq.rescale");
    }

    #[tokio::test]
    async fn build_resolved_tile_request_for_tms_handles_scale_typed_arrays_and_errors() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create(1, SampleType::Uint8, &[50.0; 16], 4, 4);
        let cogs = crate::http::request_helpers::open_query_urls(&engine, &[tif.url()], None)
            .await
            .unwrap();

        // Valid WebMercatorQuad with scale=2 -> 512px PNG.
        let mut pq = parse_query(None);
        let (treq, ct, _etag_extra) = build_resolved_tile_request_for_tms(
            &engine,
            &mut pq,
            &cogs,
            None,
            &TileRequestParams {
                tile: TileCoord { z: 1, x: 0, y: 0 },
                scale_opt: Some(2),
                ext_opt: Some("png"),
                default_bands: 1,
                sample_type: SampleType::Uint8,
            },
            "WebMercatorQuad",
            false,
        )
        .await
        .unwrap();
        assert_eq!(ct, "image/png");
        assert_eq!(treq.tile_size, 512);

        // Valid WorldCRS84Quad with typed_arrays=true and npy extension.
        let mut pq_npy = parse_query(None);
        let (_treq_npy, ct_npy, _) = build_resolved_tile_request_for_tms(
            &engine,
            &mut pq_npy,
            &cogs,
            Some(&[1]),
            &TileRequestParams {
                tile: TileCoord { z: 0, x: 0, y: 0 },
                scale_opt: None,
                ext_opt: Some("npy"),
                default_bands: 1,
                sample_type: SampleType::Uint8,
            },
            "WorldCRS84Quad",
            true,
        )
        .await
        .unwrap();
        assert_eq!(ct_npy, "application/x-binary");

        // Invalid extension fails before opening/rescaling.
        let mut pq_bad = parse_query(None);
        let err = build_resolved_tile_request_for_tms(
            &engine,
            &mut pq_bad,
            &cogs,
            None,
            &TileRequestParams {
                tile: TileCoord { z: 1, x: 0, y: 0 },
                scale_opt: None,
                ext_opt: Some("not_a_real_ext"),
                default_bands: 1,
                sample_type: SampleType::Uint8,
            },
            "WebMercatorQuad",
            false,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(_)));
    }

    #[test]
    fn resolve_geotiff_nodata_and_finalize_output_propagate_gdal_nodata() {
        let pq_i64 = parse_query(Some("nodata=9007199254740993&return_mask=false"));
        assert_eq!(resolve_geotiff_nodata(&pq_i64, None).as_deref(), Some("9007199254740993"));
        assert_eq!(resolve_geotiff_nodata(&parse_query(Some("nodata=-9999&return_mask=true")), None), None);
        assert_eq!(resolve_geotiff_nodata(&parse_query(Some("nodata=-9999&return_mask=false&unscale=true")), None), None);
        assert_eq!(resolve_geotiff_nodata(&parse_query(Some("nodata=-9999&return_mask=false&expression=b1*2")), None), None);

        let prepared = PreparedRenderStyle {
            style: RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 255.0),
                colormap: cogzilla_tiler::deps::kernel::ColormapName::Grayscale,
            },
            fmt: OutputFormat::NpyF64,
            ct: crate::http::format::GEOTIFF_CONTENT_TYPE,
            auto_fmt: false,
            custom_lut: None,
            cf: None,
            geotiff_nodata: resolve_geotiff_nodata(&pq_i64, None),
        };
        let mut npy = cogzilla_tiler::deps::kernel::encode_npy_header("<i8", &[1, 2, 2]);
        npy.extend_from_slice(&9_007_199_254_740_993i64.to_le_bytes().repeat(4));
        let mut geo_meta = None;
        let (tif, ct) = prepared.finalize_output(
            &pq_i64,
            Bytes::from(npy),
            FinalizeOutputSpec {
                out_w: 2,
                out_h: 2,
                out_bbox: [0.0, 0.0, 1.0, 1.0],
                out_epsg: 4326,
                has_typed_retype: false,
                set_geo_meta: true,
            },
            &mut geo_meta,
        );
        assert_eq!(ct, crate::http::format::GEOTIFF_CONTENT_TYPE);
        let idx = cogzilla_tiler::deps::tiff::parse_cog(&tif).expect("parse geotiff");
        assert_eq!(idx.nodata_i64, Some(9_007_199_254_740_993));
        assert_eq!(geo_meta, Some(([0.0, 0.0, 1.0, 1.0], Some(4326), false)));
    }
}
