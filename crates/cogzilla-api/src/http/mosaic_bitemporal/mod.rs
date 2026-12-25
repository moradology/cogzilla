//! Thin HTTP handlers for dual/multi-window temporal mosaic composite differencing (#800),
//! delegating all compositing, point sampling, and stats logic to [`cogzilla_tiler::mosaic::bitemporal`].

mod points;
mod stats;

use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::SampleGrid;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::Selected;
use cogzilla_tiler::mosaic::bitemporal::{
    TemporalRasterOpts, TemporalWindow, cache_key_for_windows, composite_temporal_windows_raster,
    prepare_temporal_tile_plan,
};
use cogzilla_tiler::mosaic::catalog_ops::{
    resolve_catalog_from_uri, resolve_mosaic_bbox_grid, resolve_mosaic_feature_grid,
};
use cogzilla_tiler::{CrsModel, TileCoord};
use cogzilla_tiler::{SceneCatalog, wgs84_bbox_to_3857};
use hyper::Method;

use crate::engine::TileEngine;
use crate::stats::PolygonMask;
use crate::tile_cache::{TileHeaders, TileKey};
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::TilerError;

use super::Resp;
use crate::http::band_request::{resolve_resample, resolve_resample_for_tms};
use crate::http::format::{GEOTIFF_CONTENT_TYPE, ScientificJxlKind};
use crate::http::geo::bbox_to_wgs84;
use crate::http::mosaic_render::MAX_MEDIAN_BUFFER_BYTES;
use crate::http::ogc::{TileRequestParams, build_tile_request};
use crate::http::parsing::{parse_pq_ext_format, resolve_input_bbox};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{
    cached_mosaic_tile_with_disposition, ensure_sources_fresh_for_cache, read_feature_polygon_mask,
    read_limited_body, resolve_custom_lut_opt,
};
use crate::http::responses::{
    MosaicResponseMeta, attach_tile_geo_headers, finish_mosaic_response, to_http_response,
    to_http_response_cached,
};
use crate::http::stac::helpers::{parse_dims_and_ext, resolve_bbox_dst_crs};
use crate::stats::{encode_rgba_output, encode_rgba_output_colour};
use cogzilla_tiler::output::finalize::{FinalDestination, FinalGrid, StagedInput, finalize_staged};

pub(super) async fn resolve_mosaic_catalog_for_url(
    engine: &TileEngine,
    uri: &str,
    pq: &ParsedQuery,
) -> Result<Arc<dyn SceneCatalog>, TilerError> {
    let opts = super::mosaic_render::geoparquet_opts_from_pq(pq);
    resolve_catalog_from_uri(&engine.geoparquet_cache, &engine.store, uri, opts).await
}

/// Validate `pixel_selection*` and `quality_expr` pairing across the `num_windows` active
/// temporal windows (`override.unwrap_or(pq.pixel_selection)`), ignoring unused window slots.
pub(in crate::http) fn validate_bitemporal_quality_selection(
    pq: &ParsedQuery,
    num_windows: usize,
) -> Result<(), String> {
    let slots = [
        pq.pixel_selection_a,
        pq.pixel_selection_b,
        pq.pixel_selection_c,
        pq.pixel_selection_d,
    ];
    let parsed_sels: Vec<_> = match pq.temporal_windows() {
        Ok(ws) if !ws.is_empty() => ws
            .into_iter()
            .take(num_windows)
            .map(|w| w.pixel_selection)
            .collect(),
        _ => slots[..num_windows.min(4)].to_vec(),
    };
    let mut requires = None;
    let mut any_accepts = false;
    let mut active_names: Vec<String> = Vec::new();
    for sel in parsed_sels
        .into_iter()
        .map(|s| s.unwrap_or(pq.pixel_selection))
    {
        if sel.requires_quality_expr() && requires.is_none() {
            requires = Some(sel);
        }
        if sel.accepts_quality_expr() {
            any_accepts = true;
        }
        let name = sel.name().into_owned();
        if !active_names.contains(&name) {
            active_names.push(name);
        }
    }
    if let Some(sel) = requires
        && pq.quality_expr.is_none()
    {
        return Err(format!(
            "pixel_selection={} requires ?quality_expr=...",
            sel.name()
        ));
    }
    if (pq.quality_expr.is_some() || pq.keys.iter().any(|k| k == "quality_expr")) && !any_accepts {
        let got = if active_names.is_empty() {
            pq.pixel_selection.name().into_owned()
        } else {
            active_names.join(", ")
        };
        return Err(format!(
            "quality_expr requires pixel_selection=quality_high or quality_low (got {got})"
        ));
    }
    Ok(())
}

pub(super) fn parse_window_specs(pq: &ParsedQuery) -> Result<Vec<TemporalWindow>, TilerError> {
    if pq.algorithm.is_some() {
        return Err(TilerError::BadRequest(
            "algorithm is not supported on dual-window mosaic differencing".into(),
        ));
    }
    let raw: Vec<_> = pq
        .temporal_windows()?
        .into_iter()
        .map(|w| (w.datetime, w.pixel_selection))
        .collect();
    validate_bitemporal_quality_selection(pq, raw.len()).map_err(TilerError::BadRequest)?;
    cogzilla_tiler::stac::route_ops::parse_temporal_windows_native(
        pq.has_percentile_rescale(),
        pq.expr_raw.is_some(),
        raw,
        pq.pixel_selection,
    )
}

pub(super) fn temporal_raster_opts(pq: &ParsedQuery) -> Result<TemporalRasterOpts<'_>, TilerError> {
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        TilerError::BadRequest(
            "dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)".into(),
        )
    })?;
    Ok(TemporalRasterOpts {
        tolerate_asset_failure: true,
        expr_raw,
        bidx: &pq.bidx,
        assets: &pq.assets,
        unscale: pq.unscale,
        nodata: pq.nodata,
        quality_expr: pq.quality_expr.as_deref(),
        max_median_buffer_bytes: MAX_MEDIAN_BUFFER_BYTES,
    })
}

pub(in crate::http) fn temporal_output_format(fmt: OutputFormat, ct: &str) -> OutputFormat {
    if ct == GEOTIFF_CONTENT_TYPE {
        OutputFormat::RawF32
    } else {
        fmt
    }
}

#[derive(Debug, Clone, Copy)]
pub(in crate::http) struct TemporalOutputSpec {
    pub(in crate::http) out_w: u32,
    pub(in crate::http) out_h: u32,
    pub(in crate::http) bbox: [f64; 4],
    pub(in crate::http) epsg: u16,
    pub(in crate::http) fmt: OutputFormat,
    pub(in crate::http) ct: &'static str,
    pub(in crate::http) auto_fmt: bool,
}

pub(in crate::http) fn encode_temporal_selected_output(
    selected: Selected,
    spec: &TemporalOutputSpec,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), TilerError> {
    let TemporalOutputSpec {
        out_w,
        out_h,
        bbox,
        epsg,
        fmt,
        ct,
        auto_fmt,
    } = *spec;
    let final_grid = || FinalGrid {
        width: out_w,
        height: out_h,
        bbox,
        epsg,
        return_mask: pq.return_mask,
        tiff_options: pq.geotiff_write_options(),
    };
    if matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy) {
        let data = cogzilla_tiler::encode::encode_raw_f32_or_npy(
            &selected.values,
            selected.bands,
            out_w,
            out_h,
            fmt == OutputFormat::Npy,
            None,
            pq.return_mask,
        );
        let jxl_kind = (ct == "image/jxl").then_some(if fmt == OutputFormat::Npy {
            ScientificJxlKind::Uint16
        } else {
            ScientificJxlKind::Float32
        });
        let input = StagedInput::from_output_format(data, fmt, ct, out_w, out_h);
        let dst = FinalDestination::from_route_output(
            ct,
            fmt,
            jxl_kind,
            false,
            final_grid(),
            pq.jpeg_quality,
            None,
        )?;
        return finalize_staged(input, dst);
    }
    if !(selected.bands == 1 || selected.bands == 3) {
        return Err(TilerError::BadRequest(format!(
            "unsupported expression band count {} for visual output (expected 1 or 3; use .tif, .npy, or .f32)",
            selected.bands
        )));
    }
    let is_rgb = selected.bands == 3;
    let dummy_bands = RenderStyle::MultiBand {
        bands_1based: (1..=selected.bands as u16).collect(),
    };
    let custom_lut = resolve_custom_lut_opt(pq, None, &dummy_bands)?;
    let formula = pq.parse_color_formula()?;
    let rescales = cogzilla_tiler::mosaic::render_ops::paint_rescales(
        &pq.rescale,
        &dummy_bands,
        selected.bands,
    )?;
    let rgba = cogzilla_tiler::mosaic::render_ops::paint_selected(
        selected,
        (out_w as usize).saturating_mul(out_h as usize),
        &dummy_bands,
        &rescales,
        pq.colormap,
        custom_lut.as_ref(),
        formula.as_ref(),
    );
    if auto_fmt {
        return Ok(crate::stats::encode_auto_image(
            out_w as usize,
            out_h as usize,
            &rgba,
            pq.jpeg_quality,
            pq.return_mask,
        ));
    }
    let rgba_bytes = Bytes::from(rgba);
    let encoded = if is_rgb {
        encode_rgba_output_colour(
            out_w as usize,
            out_h as usize,
            &rgba_bytes,
            fmt,
            pq.return_mask,
        )
    } else {
        encode_rgba_output(
            out_w as usize,
            out_h as usize,
            &rgba_bytes,
            fmt,
            pq.return_mask,
        )
    };
    let input = if fmt == OutputFormat::RawRgba {
        StagedInput::Rgba8 {
            bytes: encoded,
            width: out_w,
            height: out_h,
        }
    } else {
        StagedInput::Final {
            bytes: encoded,
            content_type: ct,
        }
    };
    let dst = if ct == GEOTIFF_CONTENT_TYPE {
        FinalDestination::GeoTiff {
            grid: final_grid(),
            nodata: None,
        }
    } else {
        FinalDestination::Passthrough(ct)
    };
    finalize_staged(input, dst)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct TemporalTileReq<'a> {
    pub(super) tms: &'a str,
    pub(super) z: u8,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) sc: Option<u32>,
    pub(super) ext: Option<&'a str>,
    pub(super) path: &'a str,
    pub(super) raw_query: &'a str,
    pub(super) if_none_match: Option<&'a str>,
}

pub(super) async fn render_temporal_mosaic_tile(
    engine: &TileEngine,
    catalog: Arc<dyn SceneCatalog>,
    req: &TemporalTileReq<'_>,
    pq: &ParsedQuery,
) -> Resp {
    let TemporalTileReq {
        tms,
        z,
        x,
        y,
        sc,
        ext,
        path,
        raw_query,
        if_none_match,
    } = *req;
    let windows = match parse_window_specs(pq) {
        Ok(w) => w,
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };
    let plan = match prepare_temporal_tile_plan(
        catalog.as_ref(),
        &windows,
        &pq.assets,
        tms,
        z,
        x,
        y,
        sc,
        pq.tile_size,
        pq.buffer,
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };
    let _ = ensure_sources_fresh_for_cache(engine, &plan.all_urls, pq.dem_url.as_deref()).await;

    let base_key = format!("{path}?{raw_query}");
    let cache_key = TileKey::scoped_with_reads(
        cache_key_for_windows(&base_key, &windows, &plan.window_urls),
        &plan.all_urls,
        &pq.dem_url,
    );
    let auto_fmt = crate::http::format::FormatRequest::is_auto_request(ext, pq);
    let (pq_owned, windows_owned, urls_owned) = (pq.clone(), windows, plan.window_urls.clone());
    let tms_owned = tms.to_string();
    let (buf_bbox, dst_crs, dst_epsg, out_dim) =
        (plan.buf_bbox, plan.dst_crs, plan.dst_epsg, plan.out_dim);

    // `first` can fill a window without opening its later scenes, so only the scenes that were
    // read may decide whether the tile is still fresh (#3480).
    let cached = cached_mosaic_tile_with_disposition(engine, cache_key, true, || {
        // Erased: nesting this type any deeper overflows the `Send` check of callers that spawn it.
        let render: Pin<Box<dyn Future<Output = Result<_, TilerError>> + Send + '_>> =
            Box::pin(async move {
                let mut pq_fmt = pq_owned.clone();
                pq_fmt.expr_raw = None;
                let (treq, ct) = build_tile_request(
                    Some(engine),
                    &pq_fmt,
                    &TileRequestParams {
                        tile: TileCoord::new(z, x, y),
                        scale_opt: sc,
                        ext_opt: ext,
                        default_bands: 1.into(),
                        sample_type: SampleType::Float32,
                    },
                    false,
                    None,
                )?;
                let opts = temporal_raster_opts(&pq_owned)?;
                let comp = composite_temporal_windows_raster(
                    &engine.tiler,
                    &opts,
                    &windows_owned,
                    &urls_owned,
                    buf_bbox,
                    &dst_crs,
                    out_dim,
                    out_dim,
                    None,
                    || cogzilla_tiler::TilerError::Empty,
                    |cog| resolve_resample_for_tms(Some(engine), &pq_owned, Some(cog), &tms_owned),
                )
                .await?;
                let used = if comp.used_assets.is_empty() {
                    cogzilla_tiler::mosaic::bitemporal::format_window_asset_labels(&urls_owned)
                } else {
                    comp.used_assets
                };
                let mut extra_headers = TileHeaders::new();
                extra_headers.push_assets(&used);
                extra_headers.push_failed_assets(&comp.failed_assets);
                let fmt = temporal_output_format(treq.format, ct);
                let (bytes, out_ct) = encode_temporal_selected_output(
                    comp.selected,
                    &TemporalOutputSpec {
                        out_w: out_dim,
                        out_h: out_dim,
                        bbox: buf_bbox,
                        epsg: dst_epsg,
                        fmt,
                        ct,
                        auto_fmt,
                    },
                    &pq_owned,
                )?;
                Ok((bytes, out_ct, extra_headers))
            });
        render
    })
    .await
    .map(|(tile, _)| tile);

    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    attach_tile_geo_headers(&mut resp, tms, z, x, y, sc, pq);
    resp
}

struct TemporalBboxTarget<'a> {
    out_bbox: [f64; 4],
    wgs_bbox: [f64; 4],
    dst_crs: &'a CrsModel,
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&'a PolygonMask>,
    ext: &'a str,
}

async fn render_temporal_mosaic_bbox(
    engine: &TileEngine,
    catalog: &dyn SceneCatalog,
    target: &TemporalBboxTarget<'_>,
    pq: &ParsedQuery,
    meta: &mut MosaicResponseMeta,
) -> Result<(Bytes, &'static str), TilerError> {
    let TemporalBboxTarget {
        out_bbox,
        wgs_bbox,
        dst_crs,
        dst_epsg,
        out_w,
        out_h,
        poly_mask,
        ext,
    } = *target;
    let windows = parse_window_specs(pq)?;
    let (fmt, ct) = parse_pq_ext_format(ext, pq)?;
    let eff_fmt = temporal_output_format(fmt, ct);
    let grid = SampleGrid::for_image(out_w.max(1), out_h.max(1), dst_epsg == 3857);
    let window_urls = cogzilla_tiler::mosaic::bitemporal::query_catalog_windows_with_assets(
        catalog,
        &windows,
        wgs84_bbox_to_3857(wgs_bbox),
        grid,
        &pq.assets,
    )
    .await?;
    let opts = temporal_raster_opts(pq)?;
    let comp = composite_temporal_windows_raster(
        &engine.tiler,
        &opts,
        &windows,
        &window_urls,
        out_bbox,
        dst_crs,
        out_w,
        out_h,
        poly_mask,
        || cogzilla_tiler::TilerError::NotFound("no matching scenes in temporal windows".into()),
        |cog| resolve_resample(Some(engine), pq, Some(cog), dst_epsg),
    )
    .await?;
    let (bytes, ct) = encode_temporal_selected_output(
        comp.selected,
        &TemporalOutputSpec {
            out_w,
            out_h,
            bbox: out_bbox,
            epsg: dst_epsg,
            fmt: eff_fmt,
            ct,
            auto_fmt: false,
        },
        pq,
    )?;
    meta.x_assets = comp.used_assets;
    meta.failed_assets = comp.failed_assets;
    meta.geo_meta = Some((out_bbox, Some(dst_epsg), false));
    Ok((bytes, ct))
}

pub(super) async fn handle_catalog_subroute<B>(
    ctx: crate::http::RequestCtx<'_>,
    catalog: Arc<dyn SceneCatalog>,
    method: Method,
    sub: &[&str],
    pq: ParsedQuery,
    req: hyper::Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let crate::http::RequestCtx {
        engine,
        path,
        raw_query,
        if_none_match,
        ..
    } = ctx;
    let engine = Arc::clone(engine);
    if matches!(sub, ["statistics"]) && matches!(method, Method::GET | Method::POST) {
        return stats::handle_temporal_mosaic_statistics(&engine, &method, pq, catalog, req)
            .await
            .unwrap_or_else(|e| crate::http::responses::error_to_http_response(&e));
    }

    let mut meta = MosaicResponseMeta::default();
    let res: Result<(Bytes, &'static str), TilerError> = match (&method, sub) {
        (&Method::GET, ["point", coord]) => {
            points::handle_temporal_mosaic_point(&engine, catalog.as_ref(), coord, &pq, &mut meta)
                .await
        }
        (&Method::POST, ["points"]) => {
            async {
                points::handle_temporal_mosaic_points(
                    &engine,
                    &pq,
                    catalog.as_ref(),
                    &read_limited_body(req.into_body()).await?,
                    &mut meta,
                )
                .await
            }
            .await
        }
        (&Method::POST, ["profile"]) => {
            async {
                points::handle_temporal_mosaic_profile(
                    &engine,
                    &pq,
                    catalog.as_ref(),
                    raw_query,
                    &read_limited_body(req.into_body()).await?,
                    &mut meta,
                )
                .await
            }
            .await
        }
        (&Method::GET, ["bbox", bbox_seg]) | (&Method::GET, ["bbox", bbox_seg, _]) => {
            async {
                let Some((raw_bbox, bbox_ext)) = crate::http::parsing::parse_bbox4(bbox_seg) else {
                    return Err(TilerError::BadRequest("invalid bbox".into()));
                };
                let (bbox, (explicit_dims, ext_opt)) = (
                    resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?,
                    parse_dims_and_ext(sub.get(2).copied(), bbox_ext)?,
                );
                let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
                let size =
                    temporal_window_sizer(&engine, catalog.as_ref(), &pq, explicit_dims, wgs_bbox)
                        .await?;
                let (dst_crs, dst_epsg, out_bbox, out_w, out_h) = resolve_mosaic_bbox_grid(
                    bbox,
                    wgs_bbox,
                    resolve_bbox_dst_crs(&pq),
                    pq.coord_crs_epsg,
                    pq.coord_crs_3857,
                    size,
                )?;
                render_temporal_mosaic_bbox(
                    &engine,
                    catalog.as_ref(),
                    &TemporalBboxTarget {
                        out_bbox,
                        wgs_bbox,
                        dst_crs: &dst_crs,
                        dst_epsg,
                        out_w,
                        out_h,
                        poly_mask: None,
                        ext: ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"),
                    },
                    &pq,
                    &mut meta,
                )
                .await
            }
            .await
        }
        (&Method::POST, [s]) | (&Method::POST, ["feature", s])
            if sub.len() == 2 || *s == "feature" || s.starts_with("feature.") =>
        {
            let dims_and_ext = if sub.len() == 2 {
                (Some(*s), None)
            } else {
                (None, s.strip_prefix("feature."))
            };
            handle_temporal_feature(&engine, catalog.as_ref(), &pq, dims_and_ext, req, &mut meta)
                .await
        }
        _ => Err(TilerError::NotFound(path.to_string())),
    };
    finish_mosaic_response(&engine, res, if_none_match, meta)
}

/// [`mosaic_window_sizer`] over the scenes of the request's temporal windows, in window order.
async fn temporal_window_sizer<'a>(
    engine: &'a TileEngine,
    catalog: &dyn SceneCatalog,
    pq: &'a ParsedQuery,
    explicit_dims: Option<(u32, u32)>,
    wgs_bbox: [f64; 4],
) -> Result<impl FnOnce(&cogzilla_tiler::CrsModel, [f64; 4]) -> (u32, u32) + use<'a>, TilerError> {
    let fixed = explicit_dims.or_else(|| {
        pq.width
            .zip(pq.height)
            .map(|(w, h)| (w.clamp(1, 4096), h.clamp(1, 4096)))
    });
    let ortho = pq.ortho_options();
    let mut reference = None;
    if fixed.is_none() {
        // The size is not known yet, so no grid prunes the scenes. Apply the 64-scene cap per
        // temporal window so an earlier window cannot starve a later window's reference scene.
        let window_urls = cogzilla_tiler::mosaic::bitemporal::query_catalog_windows_with_assets(
            catalog,
            &parse_window_specs(pq)?,
            wgs84_bbox_to_3857(wgs_bbox),
            None,
            &pq.assets,
        )
        .await?;
        for urls in window_urls {
            let scenes: Vec<Vec<String>> = urls.into_iter().map(|url| vec![url]).collect();
            if let Some(cog) = cogzilla_tiler::mosaic::catalog_ops::mosaic_sizing_cog(
                &engine.tiler,
                &scenes,
                wgs_bbox,
                &ortho,
            )
            .await?
            {
                reference = Some(cog);
                break;
            }
        }
    }
    Ok(crate::http::mosaic_composite::mosaic_window_sizer_with_cog(
        engine, reference, pq, fixed, wgs_bbox, ortho,
    ))
}

async fn handle_temporal_feature<B>(
    engine: &TileEngine,
    catalog: &dyn SceneCatalog,
    pq: &ParsedQuery,
    (dims_ext_opt, feat_ext_opt): (Option<&str>, Option<&str>),
    req: hyper::Request<B>,
    meta: &mut MosaicResponseMeta,
) -> Result<(Bytes, &'static str), TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (explicit_dims, ext_opt) = parse_dims_and_ext(dims_ext_opt, feat_ext_opt)?;
    let (mask, bbox) = read_feature_polygon_mask(req.into_body(), pq.coord_crs.as_ref()).await?;
    let size = temporal_window_sizer(engine, catalog, pq, explicit_dims, bbox).await?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) = resolve_mosaic_feature_grid(
        &mask,
        bbox,
        resolve_bbox_dst_crs(pq),
        pq.coord_crs_epsg,
        size,
    )?;
    render_temporal_mosaic_bbox(
        engine,
        catalog,
        &TemporalBboxTarget {
            out_bbox,
            wgs_bbox: bbox,
            dst_crs: &dst_crs,
            dst_epsg,
            out_w,
            out_h,
            poly_mask: pq.shape_mask.then_some(&mask),
            ext: ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"),
        },
        pq,
        meta,
    )
    .await
}

#[cfg(test)]
mod tests;
