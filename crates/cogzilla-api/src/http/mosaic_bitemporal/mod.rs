//! Thin HTTP handlers for dual/multi-window temporal mosaic composite differencing (#800),
//! delegating all compositing, point sampling, and stats logic to [`cogzilla_tiler::mosaic::bitemporal`].

mod points;
mod stats;

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::deps::catalog::catalog::{SceneCatalog, wgs84_bbox_to_3857};
use cogzilla_tiler::deps::kernel::pixel_selection::Selected;
use cogzilla_tiler::deps::kernel::OutputFormat;
use cogzilla_tiler::deps::proj::{CrsModel, TileCoord};
use cogzilla_tiler::deps::catalog::coverage::SampleGrid;
use cogzilla_tiler::deps::raster::SampleType;
use cogzilla_tiler::mosaic::bitemporal::{
    TemporalRasterOpts, TemporalWindow, cache_key_for_windows, composite_temporal_windows_raster,
    encode_temporal_raw_f32_or_npy, prepare_temporal_tile_plan,
};
use cogzilla_tiler::mosaic::catalog_ops::{
    resolve_catalog_from_uri, resolve_mosaic_bbox_grid, resolve_mosaic_feature_grid,
};
use hyper::Method;

use cogzilla_tiler::RenderStyle;
use crate::engine::{EngineError, TileEngine};
use crate::stats::PolygonMask;
use crate::tile_cache::TileHeaders;

use super::Resp;
use crate::http::array_resolve::finalize_image_output;
use crate::http::band_request::{apply_unscale_cogs, resolve_resample};
use crate::http::format::wrap_geotiff_fmt;
use crate::http::geo::bbox_to_wgs84;
use crate::http::mosaic_render::{MAX_MEDIAN_BUFFER_BYTES, paint_rescales_from_pq};
use crate::http::ogc::{TileRequestParams, build_tile_request};
use crate::http::parsing::{parse_ext_format, resolve_input_bbox};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{ensure_sources_fresh_for_cache, read_limited_body, resolve_custom_lut_opt};
use crate::http::responses::{MosaicResponseMeta, attach_tile_geo_headers, finish_mosaic_response, to_http_response, to_http_response_cached};
use crate::http::stac::helpers::{parse_dims_and_ext, resolve_bbox_dst_crs};
use crate::stats::{encode_rgba_output, encode_rgba_output_colour};

pub(super) async fn resolve_mosaic_catalog_for_url(engine: &TileEngine, uri: &str, pq: &ParsedQuery) -> Result<Arc<dyn SceneCatalog>, EngineError> {
    let opts = super::mosaic_render::geoparquet_opts_from_pq(pq);
    resolve_catalog_from_uri(&engine.geoparquet_cache, &engine.store, uri, opts).await
}

/// Validate `pixel_selection*` and `quality_expr` pairing across the `num_windows` active
/// temporal windows (`override.unwrap_or(pq.pixel_selection)`), ignoring unused window slots.
pub(in crate::http) fn validate_bitemporal_quality_selection(
    pq: &ParsedQuery,
    num_windows: usize,
) -> Result<(), String> {
    let slots = [pq.pixel_selection_a, pq.pixel_selection_b, pq.pixel_selection_c, pq.pixel_selection_d];
    let parsed_sels: Vec<_> = match pq.temporal_windows() {
        Ok(ws) if !ws.is_empty() => ws.into_iter().take(num_windows).map(|w| w.pixel_selection).collect(),
        _ => slots[..num_windows.min(4)].to_vec(),
    };
    let mut requires = None;
    let mut any_accepts = false;
    let mut active_names: Vec<String> = Vec::new();
    for sel in parsed_sels.into_iter().map(|s| s.unwrap_or(pq.pixel_selection)) {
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
        return Err(format!("pixel_selection={} requires ?quality_expr=...", sel.name()));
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

pub(super) fn parse_window_specs(pq: &ParsedQuery) -> Result<Vec<TemporalWindow>, EngineError> {
    if pq.algorithm.is_some() {
        return Err(EngineError::BadRequest(
            "algorithm is not supported on dual-window mosaic differencing".into(),
        ));
    }
    let raw: Vec<_> = pq.temporal_windows()?.into_iter().map(|w| (w.datetime, w.pixel_selection)).collect();
    validate_bitemporal_quality_selection(pq, raw.len()).map_err(EngineError::BadRequest)?;
    cogzilla_tiler::stac::route_ops::parse_temporal_windows_native(
        pq.has_percentile_rescale(),
        pq.expr_raw.is_some(),
        raw,
        pq.pixel_selection,
    )
}

pub(super) fn temporal_raster_opts(pq: &ParsedQuery) -> Result<TemporalRasterOpts<'_>, EngineError> {
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| EngineError::BadRequest("dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)".into()))?;
    Ok(TemporalRasterOpts {
        expr_raw, bidx: &pq.bidx, assets: &pq.assets, unscale: pq.unscale, nodata: pq.nodata,
        quality_expr: pq.quality_expr.as_deref(), max_median_buffer_bytes: MAX_MEDIAN_BUFFER_BYTES,
    })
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
) -> Result<(Bytes, &'static str), EngineError> {
    let TemporalOutputSpec { out_w, out_h, bbox, epsg, fmt, ct, auto_fmt } = *spec;
    if matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy) {
        let data = encode_temporal_raw_f32_or_npy(&selected, out_w, out_h, matches!(fmt, OutputFormat::Npy), pq.return_mask);
        return Ok((wrap_geotiff_fmt(data, ct, fmt, out_w, out_h, bbox, epsg, pq.return_mask, pq.geotiff_write_options()), ct));
    }
    if !(selected.bands == 1 || selected.bands == 3) {
        return Err(EngineError::BadRequest(format!("unsupported expression band count {} for visual output (expected 1 or 3; use .tif, .npy, or .f32)", selected.bands)));
    }
    let is_rgb = selected.bands == 3;
    let dummy_bands = RenderStyle::MultiBand { bands_1based: (1..=selected.bands as u16).collect() };
    let custom_lut = resolve_custom_lut_opt(pq, None, &dummy_bands)?;
    let formula = pq.parse_color_formula()?;
    let rescales = paint_rescales_from_pq(pq, &dummy_bands, selected.bands)?;
    let rgba = cogzilla_tiler::mosaic::render_ops::paint_selected(
        selected,
        (out_w as usize).saturating_mul(out_h as usize),
        &dummy_bands,
        &rescales,
        pq.colormap,
        custom_lut.as_ref(),
        formula.as_ref(),
    );
    if auto_fmt { return Ok(crate::stats::encode_auto_image(out_w as usize, out_h as usize, &rgba, pq.jpeg_quality, pq.return_mask)); }
    let rgba_bytes = Bytes::from(rgba);
    let encoded = if is_rgb {
        encode_rgba_output_colour(out_w as usize, out_h as usize, &rgba_bytes, fmt, pq.return_mask)
    } else {
        encode_rgba_output(out_w as usize, out_h as usize, &rgba_bytes, fmt, pq.return_mask)
    };
    Ok(finalize_image_output(encoded, ct, fmt, false, out_w, out_h, bbox, epsg, pq.jpeg_quality, pq.return_mask, pq.geotiff_write_options()))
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
    let TemporalTileReq { tms, z, x, y, sc, ext, path, raw_query, if_none_match } = *req;
    let windows = match parse_window_specs(pq) { Ok(w) => w, Err(e) => return to_http_response(engine, Err(e), if_none_match) };
    let plan = match prepare_temporal_tile_plan(catalog.as_ref(), &windows, &pq.assets, tms, z, x, y, sc, pq.tile_size, pq.buffer).await {
        Ok(p) => p, Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };
    let _ = ensure_sources_fresh_for_cache(engine, &plan.all_urls, pq.dem_url.as_deref()).await;

    let base_key = format!("{path}?{raw_query}");
    let cache_key = cache_key_for_windows(&base_key, &windows, &plan.window_urls);
    let auto_fmt = ext.is_none() && pq.format_param.is_none();
    let (pq_owned, windows_owned, urls_owned) = (pq.clone(), windows, plan.window_urls.clone());
    let (buf_bbox, dst_crs, dst_epsg, out_dim) = (plan.buf_bbox, plan.dst_crs, plan.dst_epsg, plan.out_dim);

    let cached = engine.tile_cache.get_or_render_with_headers(cache_key, || async move {
        let mut pq_fmt = pq_owned.clone();
        pq_fmt.expr_raw = None;
        let (treq, ct) = build_tile_request(
            Some(engine),
            &pq_fmt,
            &TileRequestParams { tile: TileCoord { z, x, y }, scale_opt: sc, ext_opt: ext, default_bands: 1, sample_type: SampleType::Float32 },
            false,
            None,
        )?;
        let opts = temporal_raster_opts(&pq_owned)?;
        let comp = composite_temporal_windows_raster(
            &engine.tiler, &opts, &windows_owned, &urls_owned, buf_bbox, &dst_crs, out_dim, out_dim, None,
            || cogzilla_tiler::TilerError::NoContent,
            |cog| resolve_resample(Some(engine), &pq_owned, Some(cog), dst_epsg),
            |b, cogs| apply_unscale_cogs(b, cogs, None),
        ).await?;
        let used = if comp.used_assets.is_empty() {
            cogzilla_tiler::mosaic::bitemporal::format_window_asset_labels(&urls_owned)
        } else {
            comp.used_assets
        };
        let mut extra_headers = TileHeaders::new();
        extra_headers.push_assets(&used);
        extra_headers.push_failed_assets(&comp.failed_assets);
        let fmt = if ct == crate::http::format::GEOTIFF_CONTENT_TYPE { OutputFormat::RawF32 } else { treq.format };
        let (bytes, out_ct) = encode_temporal_selected_output(
            comp.selected,
            &TemporalOutputSpec { out_w: out_dim, out_h: out_dim, bbox: buf_bbox, epsg: dst_epsg, fmt, ct, auto_fmt },
            &pq_owned,
        )?;
        Ok((bytes, out_ct, extra_headers))
    }).await;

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
) -> Result<(Bytes, &'static str), EngineError> {
    let TemporalBboxTarget { out_bbox, wgs_bbox, dst_crs, dst_epsg, out_w, out_h, poly_mask, ext } = *target;
    let windows = parse_window_specs(pq)?;
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let eff_fmt = if ct == crate::http::format::GEOTIFF_CONTENT_TYPE { OutputFormat::RawF32 } else { fmt };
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
        &engine.tiler, &opts, &windows, &window_urls, out_bbox, dst_crs, out_w, out_h, poly_mask,
        || cogzilla_tiler::TilerError::NotFound("no matching scenes in temporal windows".into()),
        |cog| resolve_resample(Some(engine), pq, Some(cog), dst_epsg),
        |b, cogs| apply_unscale_cogs(b, cogs, None),
    ).await?;
    let (bytes, ct) = encode_temporal_selected_output(
        comp.selected,
        &TemporalOutputSpec { out_w, out_h, bbox: out_bbox, epsg: dst_epsg, fmt: eff_fmt, ct, auto_fmt: false },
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
    let crate::http::RequestCtx { engine, path, raw_query, if_none_match, .. } = ctx;
    let engine = Arc::clone(engine);
    if matches!(sub, ["statistics"]) && matches!(method, Method::GET | Method::POST) {
        return stats::handle_temporal_mosaic_statistics(&engine, &method, pq, catalog, req).await.unwrap_or_else(|e| crate::http::responses::error_to_http_response(&e));
    }

    let mut meta = MosaicResponseMeta::default();
    let res: Result<(Bytes, &'static str), EngineError> = match (&method, sub) {
        (&Method::GET, ["point", coord]) => points::handle_temporal_mosaic_point(&engine, catalog.as_ref(), coord, &pq, &mut meta).await,
        (&Method::POST, ["points"]) => async {
            points::handle_temporal_mosaic_points(&engine, &pq, catalog.as_ref(), &read_limited_body(req.into_body()).await?, &mut meta).await
        }.await,
        (&Method::POST, ["profile"]) => async {
            points::handle_temporal_mosaic_profile(&engine, &pq, catalog.as_ref(), raw_query, &read_limited_body(req.into_body()).await?, &mut meta).await
        }.await,
        (&Method::GET, ["bbox", bbox_seg]) | (&Method::GET, ["bbox", bbox_seg, _]) => async {
            let Some((raw_bbox, bbox_ext)) = crate::http::parsing::parse_bbox4(bbox_seg) else { return Err(EngineError::BadRequest("invalid bbox".into())); };
            let (bbox, (explicit_dims, ext_opt)) = (resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?, parse_dims_and_ext(sub.get(2).copied(), bbox_ext)?);
            let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
            let (dst_crs, dst_epsg, out_bbox, out_w, out_h) = resolve_mosaic_bbox_grid(bbox, wgs_bbox, resolve_bbox_dst_crs(&pq), pq.coord_crs_epsg, pq.coord_crs_3857, explicit_dims, pq.max_size, pq.width, pq.height)?;
            render_temporal_mosaic_bbox(
                &engine,
                catalog.as_ref(),
                &TemporalBboxTarget { out_bbox, wgs_bbox, dst_crs: &dst_crs, dst_epsg, out_w, out_h, poly_mask: None, ext: ext_opt.or(pq.format_param.as_deref()).unwrap_or("png") },
                &pq,
                &mut meta,
            ).await
        }.await,
        (&Method::POST, [s]) if *s == "feature" || s.starts_with("feature.") => handle_temporal_feature(&engine, catalog.as_ref(), &pq, (None, s.strip_prefix("feature.")), req, &mut meta).await,
        (&Method::POST, ["feature", dims_ext]) => handle_temporal_feature(&engine, catalog.as_ref(), &pq, (Some(dims_ext), None), req, &mut meta).await,
        _ => Err(EngineError::NotFound(path.to_string())),
    };
    finish_mosaic_response(&engine, res, if_none_match, meta)
}

async fn handle_temporal_feature<B>(
    engine: &TileEngine, catalog: &dyn SceneCatalog, pq: &ParsedQuery,
    (dims_ext_opt, feat_ext_opt): (Option<&str>, Option<&str>), req: hyper::Request<B>,
    meta: &mut MosaicResponseMeta,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (explicit_dims, ext_opt) = parse_dims_and_ext(dims_ext_opt, feat_ext_opt)?;
    let geojson: serde_json::Value = serde_json::from_slice(&read_limited_body(req.into_body()).await?).map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) = resolve_mosaic_feature_grid(&mask, bbox, resolve_bbox_dst_crs(pq), pq.coord_crs_epsg, explicit_dims, pq.max_size, pq.width, pq.height)?;
    render_temporal_mosaic_bbox(
        engine,
        catalog,
        &TemporalBboxTarget { out_bbox, wgs_bbox: bbox, dst_crs: &dst_crs, dst_epsg, out_w, out_h, poly_mask: pq.shape_mask.then_some(&mask), ext: ext_opt.or(pq.format_param.as_deref()).unwrap_or("png") },
        pq,
        meta,
    ).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::RequestCtx;
    use crate::http::query::parse_query;
    use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
    use http_body_util::{BodyExt, Full};
    use hyper::{Request, StatusCode};

    struct EmptyCatalog;
    impl SceneCatalog for EmptyCatalog {
        fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
            Vec::new()
        }

        fn len(&self) -> usize {
            0
        }

        fn query_bbox_3857_in_datetime_async<'a>(
            &'a self,
            _min_x: f64,
            _min_y: f64,
            _max_x: f64,
            _max_y: f64,
            _range: &'a cogzilla_tiler::deps::catalog::datetime::DatetimeRange,
            _grid: Option<SampleGrid>,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<Output = Result<Vec<String>, cogzilla_tiler::deps::catalog::CatalogError>>
                    + Send
                    + 'a,
            >,
        > {
            Box::pin(async move { Ok(Vec::new()) })
        }
    }

    fn test_spec(fmt: OutputFormat, ct: &'static str, auto_fmt: bool) -> TemporalOutputSpec {
        TemporalOutputSpec {
            out_w: 2,
            out_h: 2,
            bbox: [0.0, 0.0, 100.0, 100.0],
            epsg: 3857,
            fmt,
            ct,
            auto_fmt,
        }
    }

    #[test]
    fn parse_window_specs_validates_windows_expressions_and_errors() {
        let pq = parse_query(Some(
            "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z&pixel_selection_a=first&pixel_selection_b=median&expression=t2_b1-t1_b1",
        ));
        let windows = parse_window_specs(&pq).expect("valid dual-window spec");
        assert_eq!(windows.len(), 2);
        assert_eq!(windows[0].selection, Selection::First);
        assert_eq!(windows[1].selection, Selection::Median);

        // Missing expression is rejected.
        let pq_no_expr = parse_query(Some(
            "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z",
        ));
        let err = parse_window_specs(&pq_no_expr).unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(_)), "expected BadRequest, got {err:?}");

        // Invalid datetime string (missing datetime_b) is rejected.
        let pq_bad_dt = parse_query(Some(
            "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&expression=t2_b1-t1_b1",
        ));
        let err_dt = parse_window_specs(&pq_bad_dt).unwrap_err();
        assert!(matches!(err_dt, EngineError::BadRequest(_)), "expected BadRequest, got {err_dt:?}");
    }

    #[test]
    fn parse_window_specs_rejects_algorithm() {
        let pq = parse_query(Some(
            "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z&expression=t2_b1-t1_b1&algorithm=hillshade",
        ));
        let err = parse_window_specs(&pq).unwrap_err();
        assert!(
            matches!(err, EngineError::BadRequest(ref msg) if msg.contains("algorithm is not supported")),
            "expected BadRequest rejecting algorithm, got {err:?}"
        );
    }

    #[test]
    fn temporal_raster_opts_requires_expression_and_forwards_fields() {
        let pq_empty = parse_query(None);
        let err = temporal_raster_opts(&pq_empty).unwrap_err();
        assert!(
            matches!(err, EngineError::BadRequest(ref msg) if msg.contains("?expression=")),
            "expected BadRequest mentioning ?expression=, got {err:?}"
        );

        let pq = parse_query(Some("expression=t2_b1-t1_b1&bidx=1,2&unscale=true&nodata=-9999"));
        let opts = temporal_raster_opts(&pq).expect("valid temporal raster opts");
        assert_eq!(opts.expr_raw, "t2_b1-t1_b1");
        assert_eq!(opts.bidx, &[1, 2]);
        assert!(opts.unscale);
        assert_eq!(opts.nodata, Some(-9999.0));
        assert_eq!(opts.max_median_buffer_bytes, MAX_MEDIAN_BUFFER_BYTES);
    }

    #[test]
    fn encode_temporal_selected_output_handles_raw_geotiff_npy_visual_and_invalid_bands() {
        let pq = parse_query(Some("rescale=0,10"));

        // RawF32 -> raw f32 payload (4 pixels * 4 bytes = 16 bytes when return_mask=false).
        let pq_no_mask = parse_query(Some("return_mask=false&rescale=0,10"));
        let sel_1b = Selected { bands: 1, values: vec![1.0, 2.0, 3.0, 4.0] };
        let (raw_bytes, raw_ct) = encode_temporal_selected_output(
            sel_1b.clone(),
            &test_spec(OutputFormat::RawF32, "application/octet-stream", false),
            &pq_no_mask,
        )
        .unwrap();
        assert_eq!(raw_ct, "application/octet-stream");
        assert_eq!(raw_bytes.len(), 16);

        // RawF32 with GEOTIFF_CONTENT_TYPE -> GeoTIFF bytes (TIFF magic header II*\0 or MM\0*).
        let (tif_bytes, tif_ct) = encode_temporal_selected_output(
            sel_1b.clone(),
            &test_spec(OutputFormat::RawF32, crate::http::format::GEOTIFF_CONTENT_TYPE, false),
            &pq,
        )
        .unwrap();
        assert_eq!(tif_ct, crate::http::format::GEOTIFF_CONTENT_TYPE);
        assert!(
            tif_bytes.starts_with(b"II*\0") || tif_bytes.starts_with(b"MM\0*"),
            "expected TIFF header"
        );

        // Npy -> NumPy header (\x93NUMPY).
        let (npy_bytes, npy_ct) = encode_temporal_selected_output(
            sel_1b.clone(),
            &test_spec(OutputFormat::Npy, "application/x-npy", false),
            &pq,
        )
        .unwrap();
        assert_eq!(npy_ct, "application/x-npy");
        assert!(npy_bytes.starts_with(b"\x93NUMPY"), "expected NPY magic header");

        // Unsupported band count (2 bands) for PNG visual output -> BadRequest.
        let sel_2b = Selected { bands: 2, values: vec![1.0; 8] };
        let err = encode_temporal_selected_output(
            sel_2b,
            &test_spec(OutputFormat::Png, "image/png", false),
            &pq,
        )
        .unwrap_err();
        assert!(
            matches!(err, EngineError::BadRequest(ref msg) if msg.contains("unsupported expression band count 2")),
            "expected BadRequest for 2-band visual output, got {err:?}"
        );

        // 1-band PNG output -> valid PNG signature.
        let (png1, ct1) = encode_temporal_selected_output(
            sel_1b.clone(),
            &test_spec(OutputFormat::Png, "image/png", false),
            &pq,
        )
        .unwrap();
        assert_eq!(ct1, "image/png");
        assert!(png1.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 3-band RGB PNG output -> valid PNG signature.
        let sel_3b = Selected { bands: 3, values: vec![5.0; 12] };
        let (png3, ct3) = encode_temporal_selected_output(
            sel_3b,
            &test_spec(OutputFormat::Png, "image/png", false),
            &pq,
        )
        .unwrap();
        assert_eq!(ct3, "image/png");
        assert!(png3.starts_with(b"\x89PNG\r\n\x1a\n"));

        // auto_fmt=true produces valid PNG or JPEG bytes.
        let (auto_bytes, auto_ct) = encode_temporal_selected_output(
            sel_1b,
            &test_spec(OutputFormat::Png, "image/png", true),
            &pq,
        )
        .unwrap();
        assert!(auto_ct == "image/png" || auto_ct == "image/jpeg");
        assert!(!auto_bytes.is_empty());
    }

    #[tokio::test]
    async fn render_temporal_mosaic_tile_returns_bad_request_and_no_content_for_empty_catalog() {
        let engine = TileEngine::new(1024 * 1024);
        let catalog: Arc<dyn SceneCatalog> = Arc::new(EmptyCatalog);

        // Missing expression -> 400 Bad Request.
        let pq_bad = parse_query(Some(
            "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z",
        ));
        let resp_bad = render_temporal_mosaic_tile(
            &engine,
            Arc::clone(&catalog),
            &TemporalTileReq {
                tms: "WebMercatorQuad",
                z: 0,
                x: 0,
                y: 0,
                sc: None,
                ext: Some("png"),
                path: "/mosaic/tiles/WebMercatorQuad/0/0/0.png",
                raw_query: "",
                if_none_match: None,
            },
            &pq_bad,
        )
        .await;
        assert_eq!(resp_bad.status(), StatusCode::BAD_REQUEST);

        // Valid dual-window query against empty catalog -> 204 No Content with geo headers attached.
        let raw_q = "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z&expression=t2_b1-t1_b1";
        let pq_ok = parse_query(Some(raw_q));
        let resp_empty = render_temporal_mosaic_tile(
            &engine,
            catalog,
            &TemporalTileReq {
                tms: "WebMercatorQuad",
                z: 0,
                x: 0,
                y: 0,
                sc: None,
                ext: Some("png"),
                path: "/mosaic/tiles/WebMercatorQuad/0/0/0.png",
                raw_query: raw_q,
                if_none_match: None,
            },
            &pq_ok,
        )
        .await;
        assert_eq!(resp_empty.status(), StatusCode::NO_CONTENT);
    }

    #[tokio::test]
    async fn handle_catalog_subroute_rejects_unknown_route_bad_bbox_and_invalid_feature_geojson() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let catalog: Arc<dyn SceneCatalog> = Arc::new(EmptyCatalog);

        // Unknown subroute -> 404 Not Found.
        let resp_404 = handle_catalog_subroute(
            RequestCtx {
                engine: &engine,
                path: "/mosaic/unknown",
                raw_query: "",
                #[cfg(feature = "pgstac")]
                query_pairs: &[],
                host: "http://localhost:8080",
                forwarded_prefix: "",
                if_none_match: None,
            },
            Arc::clone(&catalog),
            Method::GET,
            &["unknown"],
            parse_query(None),
            Request::new(Full::new(Bytes::new())),
        )
        .await;
        assert_eq!(resp_404.status(), StatusCode::NOT_FOUND);

        // Invalid bbox segment -> 400 Bad Request.
        let resp_bad_bbox = handle_catalog_subroute(
            RequestCtx {
                engine: &engine,
                path: "/mosaic/bbox/not-a-bbox",
                raw_query: "",
                #[cfg(feature = "pgstac")]
                query_pairs: &[],
                host: "http://localhost:8080",
                forwarded_prefix: "",
                if_none_match: None,
            },
            Arc::clone(&catalog),
            Method::GET,
            &["bbox", "not-a-bbox"],
            parse_query(None),
            Request::new(Full::new(Bytes::new())),
        )
        .await;
        assert_eq!(resp_bad_bbox.status(), StatusCode::BAD_REQUEST);
        let bbox_body = resp_bad_bbox.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&bbox_body).contains("invalid bbox"));

        // Invalid JSON body on POST /feature -> 400 Bad Request.
        let resp_bad_feat = handle_catalog_subroute(
            RequestCtx {
                engine: &engine,
                path: "/mosaic/feature.png",
                raw_query: "",
                #[cfg(feature = "pgstac")]
                query_pairs: &[],
                host: "http://localhost:8080",
                forwarded_prefix: "",
                if_none_match: None,
            },
            Arc::clone(&catalog),
            Method::POST,
            &["feature.png"],
            parse_query(None),
            Request::new(Full::new(Bytes::from_static(b"{not-json"))),
        )
        .await;
        assert_eq!(resp_bad_feat.status(), StatusCode::BAD_REQUEST);
        let feat_body = resp_bad_feat.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&feat_body).contains("invalid GeoJSON"));

        // Regression test: valid 2-segment bitemporal bbox without explicit dimensions must not panic.
        let raw_q = "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z&expression=t2_b1-t1_b1";
        let resp_bbox_2seg = handle_catalog_subroute(
            RequestCtx {
                engine: &engine,
                path: "/mosaic/bbox/-10,-10,10,10.png",
                raw_query: raw_q,
                #[cfg(feature = "pgstac")]
                query_pairs: &[],
                host: "http://localhost:8080",
                forwarded_prefix: "",
                if_none_match: None,
            },
            catalog,
            Method::GET,
            &["bbox", "-10,-10,10,10.png"],
            parse_query(Some(raw_q)),
            Request::new(Full::new(Bytes::new())),
        )
        .await;
        assert_eq!(resp_bbox_2seg.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn validate_bitemporal_quality_selection_covers_all_combinations() {
        // Global median + window B quality_high without quality_expr -> error.
        let pq = parse_query(Some("pixel_selection=median&pixel_selection_b=quality_high"));
        assert!(validate_bitemporal_quality_selection(&pq, 2).is_err());

        // Global median + window B quality_high with quality_expr -> ok.
        let pq = parse_query(Some("pixel_selection=median&pixel_selection_b=quality_high&quality_expr=b1"));
        assert!(validate_bitemporal_quality_selection(&pq, 2).is_ok());

        // Global quality_high overridden on all active windows by first/median + quality_expr -> error
        // reporting the active window selections rather than the overridden global selection.
        let pq = parse_query(Some("pixel_selection=quality_high&pixel_selection_a=first&pixel_selection_b=median&quality_expr=b1"));
        let err = validate_bitemporal_quality_selection(&pq, 2).unwrap_err();
        assert!(err.contains("first, median"), "expected active selections in error, got: {err}");
        assert!(!err.contains("got quality_high"), "should not report overridden global selection: {err}");

        // Global quality_high overridden on all active windows without quality_expr -> ok.
        let pq = parse_query(Some("pixel_selection=quality_high&pixel_selection_a=first&pixel_selection_b=median"));
        assert!(validate_bitemporal_quality_selection(&pq, 2).is_ok());

        // Unused window C quality_high is ignored when only 2 windows are present.
        let pq = parse_query(Some("pixel_selection=first&pixel_selection_c=quality_high"));
        assert!(validate_bitemporal_quality_selection(&pq, 2).is_ok());
        // Same query with 3 windows requires quality_expr.
        assert!(validate_bitemporal_quality_selection(&pq, 3).is_err());

        // Unused window C quality_high does not justify quality_expr when only 2 windows are present.
        let pq = parse_query(Some("pixel_selection=first&pixel_selection_c=quality_high&quality_expr=b1"));
        assert!(validate_bitemporal_quality_selection(&pq, 2).is_err());
        assert!(validate_bitemporal_quality_selection(&pq, 3).is_ok());

        // Plain non-quality selections without quality_expr -> ok; with quality_expr (including blank) -> error.
        let pq = parse_query(Some("pixel_selection=first&pixel_selection_b=median"));
        assert!(validate_bitemporal_quality_selection(&pq, 2).is_ok());
        let pq = parse_query(Some("pixel_selection=first&pixel_selection_b=median&quality_expr=b1"));
        assert!(validate_bitemporal_quality_selection(&pq, 2).is_err());
        let pq_blank = parse_query(Some("pixel_selection=first&quality_expr="));
        assert!(validate_bitemporal_quality_selection(&pq_blank, 2).is_err());

        // parse_window_specs validates repeatable datetime= windows and per-window overrides.
        let pq_rep_ok = parse_query(Some(
            "datetime=2024-01-01/2024-01-31&datetime=2024-02-01/2024-02-28&pixel_selection_b=quality_high&quality_expr=b1&expression=t2_b1-t1_b1",
        ));
        let wins = parse_window_specs(&pq_rep_ok).expect("valid repeatable temporal windows");
        assert_eq!(wins.len(), 2);

        let pq_rep_missing = parse_query(Some(
            "datetime=2024-01-01/2024-01-31&datetime=2024-02-01/2024-02-28&pixel_selection_b=quality_high&expression=t2_b1-t1_b1",
        ));
        assert!(parse_window_specs(&pq_rep_missing).is_err());
    }

    #[test]
    fn encode_temporal_selected_output_applies_inline_custom_colormap() {
        let pq = parse_query(Some(r#"colormap={"1":[255,0,0,255],"2":[0,255,0,255]}"#));
        let sel = Selected { bands: 1, values: vec![1.0, 2.0, 1.0, 2.0] };
        let (rgba, ct) = encode_temporal_selected_output(
            sel,
            &test_spec(OutputFormat::RawRgba, "application/octet-stream", false),
            &pq,
        )
        .unwrap();
        assert_eq!(ct, "application/octet-stream");
        assert_eq!(
            rgba.as_ref(),
            &[
                255, 0, 0, 255,
                0, 255, 0, 255,
                255, 0, 0, 255,
                0, 255, 0, 255,
            ]
        );
    }
}
