//! Thin HTTP handlers for dual/multi-window temporal mosaic composite differencing (#800),
//! delegating all compositing, point sampling, and stats logic to [`cogzilla_tiler::mosaic::bitemporal`].

mod points;
mod stats;

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_catalog::catalog::{DatetimeRange, SceneCatalog, wgs84_bbox_to_3857};
use cogzilla_catalog::pixel_selection::Selected;
use cogzilla_kernel::OutputFormat;
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::SampleType;
use cogzilla_raster::coverage::SampleGrid;
use cogzilla_tiler::mosaic::bitemporal::{
    TemporalRasterOpts, TemporalWindow, cache_key_for_windows, composite_temporal_windows_raster,
    query_catalog_windows,
};
use cogzilla_tiler::mosaic::catalog_ops::resolve_catalog_from_uri;
use hyper::{Method, StatusCode};

use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::stats::PolygonMask;

use super::{
    MAX_MEDIAN_BUFFER_BYTES, ParsedQuery, Resp, apply_unscale_cogs, attach_geo_headers,
    attach_tile_geo_headers, attach_x_assets, bbox_to_wgs84, build_tile_request,
    encode_rgba_output, finalize_image_output, paint_selected, parse_ext_format, parse_wxh_ext,
    read_limited_body, resolve_bbox_dst_crs, resolve_input_bbox, resolve_resample,
    to_http_response, to_http_response_cached, wrap_geotiff_fmt,
};

pub(super) async fn resolve_mosaic_catalog_for_url(
    engine: &TileEngine,
    uri: &str,
    raw_query: &str,
) -> Result<Arc<dyn SceneCatalog>, EngineError> {
    let opts = super::mosaicjson::geoparquet_opts_from_query(raw_query);
    resolve_catalog_from_uri(&engine.geoparquet_cache, &engine.store, uri, opts)
        .await
        .map_err(Into::into)
}

pub(super) fn parse_window_specs(pq: &ParsedQuery) -> Result<Vec<TemporalWindow>, EngineError> {
    if pq.has_percentile_rescale() {
        return Err(EngineError::BadRequest(
            "rescale=auto / percentile rescale is not supported on dual-window mosaic differencing; supply numeric min,max".into(),
        ));
    }
    if pq.expr_raw.is_none() {
        return Err(EngineError::BadRequest(
            "dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)".into(),
        ));
    }
    let windows = pq.temporal_windows()?;
    let mut out = Vec::with_capacity(windows.len());
    for w in windows {
        let range = DatetimeRange::parse(&w.datetime).map_err(EngineError::BadRequest)?;
        let selection = w.pixel_selection.unwrap_or(pq.pixel_selection);
        out.push(TemporalWindow { range, selection });
    }
    Ok(out)
}

pub(super) fn temporal_raster_opts(pq: &ParsedQuery) -> Result<TemporalRasterOpts<'_>, EngineError> {
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        EngineError::BadRequest(
            "dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)".into(),
        )
    })?;
    Ok(TemporalRasterOpts {
        expr_raw,
        bidx: &pq.bidx,
        unscale: pq.unscale,
        nodata: pq.nodata,
        quality_expr: pq.quality_expr.as_deref(),
        max_median_buffer_bytes: MAX_MEDIAN_BUFFER_BYTES,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_temporal_selected_output(
    selected: Selected,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    epsg: u16,
    fmt: OutputFormat,
    ct: &'static str,
    auto_fmt: bool,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let out_nb = selected.bands as u16;
    if matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy) {
        let data = cogzilla_tiler::mosaic::bitemporal::encode_temporal_raw_f32_or_npy(
            &selected, out_w, out_h, matches!(fmt, OutputFormat::Npy), pq.return_mask,
        );
        return Ok((wrap_geotiff_fmt(data, ct, fmt, out_w, out_h, bbox, epsg, pq.return_mask, pq.geotiff_write_options()), ct));
    }
    if !(selected.bands == 1 || selected.bands == 3) {
        return Err(EngineError::BadRequest(format!(
            "unsupported expression band count {} for visual output (expected 1 or 3; use .tif, .npy, or .f32)",
            selected.bands
        )));
    }
    let dummy_bands = BandRequest::MultiBand { bands_1based: (1..=out_nb).collect() };
    let rgba = paint_selected(selected, total_px, &dummy_bands, pq, None)?;
    if auto_fmt {
        return Ok(super::encode_auto_image(out_w as usize, out_h as usize, &rgba, pq.jpeg_quality, pq.return_mask));
    }
    let encoded = encode_rgba_output(out_w as usize, out_h as usize, &Bytes::from(rgba), fmt, pq.return_mask);
    Ok(finalize_image_output(encoded, ct, fmt, false, out_w, out_h, bbox, epsg, pq.jpeg_quality, pq.return_mask, pq.geotiff_write_options()))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_temporal_mosaic_tile(
    engine: &TileEngine,
    catalog: Arc<dyn SceneCatalog>,
    tms: &str,
    (z, x, y, sc, ext): (u8, u32, u32, Option<u32>, Option<&str>),
    pq: &ParsedQuery,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Resp {
    if z > 30 {
        return to_http_response(engine, Err(EngineError::BadRequest(format!("invalid zoom level z={z} (expected 0..=30)"))), if_none_match);
    }
    let windows = match parse_window_specs(pq) {
        Ok(w) => w,
        Err(e) => return to_http_response(engine, Err(e.into()), if_none_match),
    };
    let Some(tms_def) = cogzilla_tms::lookup_tms(tms) else {
        return to_http_response(engine, Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'"))), if_none_match);
    };
    let tile = TileCoord { z, x, y };
    let query_ts = match sc { Some(s) if (1..=4).contains(&s) => s * 256, _ => pq.tile_size };
    let Some(buf_bbox) = tms_def.tile_bounds(z, x, y, pq.buffer, query_ts) else {
        return to_http_response(engine, Err(EngineError::NotFound(format!("tile coordinate ({tms}/{z}/{x}/{y}) out of range"))), if_none_match);
    };
    let dst_crs = match tms_def.crs_model() { Ok(c) => c, Err(e) => return to_http_response(engine, Err(e.into()), if_none_match) };
    let out_dim = (query_ts as f32 + 2.0 * pq.buffer).round() as u32;
    let bbox_3857 = if tms_def.epsg == 3857 {
        buf_bbox
    } else {
        match bbox_to_wgs84(buf_bbox, Some(&dst_crs)) {
            Ok(wgs) => wgs84_bbox_to_3857(wgs),
            Err(e) => return to_http_response(engine, Err(e.into()), if_none_match),
        }
    };
    let grid = SampleGrid::for_image(out_dim, out_dim, tms_def.epsg == 3857);
    let window_urls = match query_catalog_windows(catalog.as_ref(), &windows, bbox_3857, grid).await {
        Ok(u) => u,
        Err(e) => return to_http_response(engine, Err(e.into()), if_none_match),
    };

    let all_urls: Vec<String> = window_urls.iter().flatten().cloned().collect();
    let _ = engine.store.ensure_uris_fresh(&all_urls).await;
    engine.sync_tile_cache_epoch();

    let cache_key = cache_key_for_windows(path, raw_query, &windows, &window_urls);
    let used_assets_out = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let used_assets_inner = Arc::clone(&used_assets_out);
    let auto_fmt = ext.is_none() && pq.format_param.is_none();
    let (pq_owned, windows_owned, urls_owned, dst_epsg) = (pq.clone(), windows.clone(), window_urls.clone(), tms_def.epsg);

    let cached = engine.tile_cache.get_or_render(cache_key, || async move {
        let mut pq_fmt = pq_owned.clone();
        pq_fmt.expr_raw = None;
        pq_fmt.algorithm = None;
        let (treq, ct) = build_tile_request(Some(engine), tile, sc, ext, &pq_fmt, 1, SampleType::Float32, false, None)?;
        let opts = temporal_raster_opts(&pq_owned)?;
        let comp = composite_temporal_windows_raster(
            &engine.tiler, &opts, &windows_owned, &urls_owned, buf_bbox, &dst_crs, out_dim, out_dim, None,
            || cogzilla_tiler::TilerError::NoContent,
            |cog| resolve_resample(Some(engine), &pq_owned, Some(cog), dst_epsg),
            |b, cogs| apply_unscale_cogs(b, cogs, None),
        ).await?;
        if let Ok(mut guard) = used_assets_inner.lock() { *guard = comp.used_assets; }
        let fmt = if ct == super::GEOTIFF_CONTENT_TYPE { OutputFormat::RawF32 } else { treq.format };
        encode_temporal_selected_output(comp.selected, out_dim, out_dim, buf_bbox, dst_epsg, fmt, ct, auto_fmt, &pq_owned)
    }).await;

    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    attach_tile_geo_headers(&mut resp, tms, z, x, y, sc, pq);
    if resp.status() == StatusCode::OK {
        let mut used = used_assets_out.lock().map(|g| g.clone()).unwrap_or_default();
        if used.is_empty() {
            for (i, ulist) in window_urls.iter().enumerate() {
                for u in ulist { used.push(format!("t{}:{u}", i + 1)); }
            }
        }
        attach_x_assets(&mut resp, &used);
    }
    resp
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_temporal_mosaic_bbox(
    engine: &TileEngine,
    catalog: &dyn SceneCatalog,
    out_bbox: [f64; 4],
    wgs_bbox: [f64; 4],
    dst_crs: &CrsModel,
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    pq: &ParsedQuery,
    ext: &str,
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let eff_fmt = if ct == super::GEOTIFF_CONTENT_TYPE { OutputFormat::RawF32 } else { fmt };
    let bbox_3857 = wgs84_bbox_to_3857(wgs_bbox);
    let grid = SampleGrid::for_image(out_w.max(1), out_h.max(1), dst_epsg == 3857);
    let window_urls = query_catalog_windows(catalog, &windows, bbox_3857, grid).await?;
    let opts = temporal_raster_opts(pq)?;
    let comp = composite_temporal_windows_raster(
        &engine.tiler, &opts, &windows, &window_urls, out_bbox, dst_crs, out_w, out_h, poly_mask,
        || cogzilla_tiler::TilerError::NotFound("no matching scenes in temporal windows".into()),
        |cog| resolve_resample(Some(engine), pq, Some(cog), dst_epsg),
        |b, cogs| apply_unscale_cogs(b, cogs, None),
    ).await?;
    let (bytes, ct) = encode_temporal_selected_output(comp.selected, out_w, out_h, out_bbox, dst_epsg, eff_fmt, ct, false, pq)?;
    Ok((bytes, ct, comp.used_assets))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_catalog_subroute<B>(
    engine: Arc<TileEngine>,
    catalog: Arc<dyn SceneCatalog>,
    method: Method,
    sub: &[&str],
    pq: ParsedQuery,
    req: hyper::Request<B>,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    if matches!(sub, ["statistics"]) && matches!(method, Method::GET | Method::POST) {
        return match stats::handle_temporal_mosaic_statistics(&engine, &method, pq, catalog, req).await {
            Ok(r) => r,
            Err(e) => super::error_to_http_response(&e),
        };
    }

    let mut geo_meta = None;
    let mut x_assets = Vec::new();
    let res: Result<(Bytes, &'static str), EngineError> = match (&method, sub) {
        (&Method::GET, ["point", coord]) => points::handle_temporal_mosaic_point(&engine, catalog.as_ref(), coord, &pq)
            .await.map(|(b, ct, u)| { x_assets = u; (b, ct) }),
        (&Method::POST, ["points"]) => async {
            let body = read_limited_body(req.into_body()).await?;
            let (b, ct, u) = points::handle_temporal_mosaic_points(&engine, &pq, catalog.as_ref(), &body).await?;
            x_assets = u; Ok((b, ct))
        }.await,
        (&Method::POST, ["profile"]) => async {
            let body = read_limited_body(req.into_body()).await?;
            let (b, ct, u) = points::handle_temporal_mosaic_profile(&engine, &pq, catalog.as_ref(), raw_query, &body).await?;
            x_assets = u; Ok((b, ct))
        }.await,
        (&Method::GET, ["bbox", bbox_seg]) | (&Method::GET, ["bbox", bbox_seg, _]) => async {
            let dims_ext_opt = (sub.len() == 3).then_some(sub[2]);
            let Some((raw_bbox, bbox_ext)) = super::parse_bbox4(bbox_seg) else {
                return Err(EngineError::BadRequest("invalid bbox".into()));
            };
            let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
            let (explicit_dims, ext_opt) = match dims_ext_opt {
                Some(de) => { let (w, h, e) = parse_wxh_ext(de).map_err(EngineError::BadRequest)?; (Some((w, h)), e) }
                None => (None, bbox_ext),
            };
            let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
            let (dst_crs, dst_epsg, out_bbox, out_w, out_h) =
                cogzilla_tiler::mosaic::catalog_ops::resolve_mosaic_bbox_grid(
                    bbox, wgs_bbox, resolve_bbox_dst_crs(&pq), pq.coord_crs_epsg, pq.coord_crs_3857, explicit_dims, pq.max_size, pq.width, pq.height,
                )?;
            let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
            let (b, ct, used) = render_temporal_mosaic_bbox(&engine, catalog.as_ref(), out_bbox, wgs_bbox, &dst_crs, dst_epsg, out_w, out_h, None, &pq, ext).await?;
            x_assets = used; geo_meta = Some((out_bbox, Some(dst_epsg), false)); Ok((b, ct))
        }.await,
        (&Method::POST, [s]) if *s == "feature" || s.starts_with("feature.") => {
            handle_temporal_feature(&engine, catalog.as_ref(), &pq, None, s.strip_prefix("feature."), req, &mut geo_meta, &mut x_assets).await
        }
        (&Method::POST, ["feature", dims_ext]) => {
            handle_temporal_feature(&engine, catalog.as_ref(), &pq, Some(dims_ext), None, req, &mut geo_meta, &mut x_assets).await
        }
        _ => Err(EngineError::NotFound(path.to_string())),
    };
    let mut resp = to_http_response(&engine, res, if_none_match);
    if let Some((bbox, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
    }
    attach_x_assets(&mut resp, &x_assets);
    resp
}

#[allow(clippy::too_many_arguments)]
async fn handle_temporal_feature<B>(
    engine: &TileEngine,
    catalog: &dyn SceneCatalog,
    pq: &ParsedQuery,
    dims_ext_opt: Option<&str>,
    feat_ext_opt: Option<&str>,
    req: hyper::Request<B>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (explicit_dims, ext_opt) = match dims_ext_opt {
        Some(de) => { let (w, h, e) = parse_wxh_ext(de).map_err(EngineError::BadRequest)?; (Some((w, h)), e) }
        None => (None, feat_ext_opt),
    };
    let body_bytes = read_limited_body(req.into_body()).await?;
    let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) =
        cogzilla_tiler::mosaic::catalog_ops::resolve_mosaic_feature_grid(
            &mask, bbox, resolve_bbox_dst_crs(pq), pq.coord_crs_epsg, explicit_dims, pq.max_size, pq.width, pq.height,
        )?;
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let mask_opt = pq.shape_mask.then_some(&mask);
    let (b, ct, used) = render_temporal_mosaic_bbox(
        engine, catalog, out_bbox, bbox, &dst_crs, dst_epsg, out_w, out_h, mask_opt, pq, ext,
    ).await?;
    *x_assets = used;
    *geo_meta = Some((out_bbox, Some(dst_epsg), false));
    Ok((b, ct))
}
