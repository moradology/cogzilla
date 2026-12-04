//! Thin mosaic tile rendering and zonal statistics HTTP handlers backed by
//! [`MosaicReader`](cogzilla_tiler::MosaicReader) (`DatasetReader`).

use cogzilla_tiler::mosaic::catalog_ops::{ResolvedMosaic, flatten_grouped_hrefs};
use crate::http::mosaicjson::{MosaicEndpoint, mosaic_reader, query_scenes_3857, query_scenes_wgs84};
use crate::http::statistics::dispatch_geojson_stats;
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::OutputFormat;
use cogzilla_tiler::deps::proj::TileCoord;
use crate::engine::{EngineError, TileEngine};
use crate::http::Resp;
use crate::http::array_resolve::{array_asked, attach_x_assets, finalize_image_output_with_nodata, mosaic_array_in_its_type};
use crate::http::format::{geotiff_render_format, wants_u16_png, wrap_geotiff_fmt};
use crate::http::geo::bbox_to_wgs84;
use crate::http::mosaic_composite::{
    MosaicCompositeTarget, compute_mosaic_empty_polygon_stats,
    compute_mosaic_scenes_statistics_with_fold, render_mosaic_scenes_bbox_composite,
};
use crate::http::mosaic_render::{default_raw_band_count, open_first_mosaic_scene_cogs, prepare_mosaic_pq, render_mosaic_scenes_styled, scene_data_bands_and_dtype, validate_mosaic_tile_params};
use crate::http::ogc::{TileRequestParams, build_stats_options, build_tile_request, build_tile_request_for_tms};
use crate::http::parsing::{parse_u32_like, parse_u8_like, parse_y_scale_ext};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{ensure_sources_fresh_for_cache, plain_resp, read_limited_body, web_mercator_buffered_3857_bbox};
use crate::http::responses::{attach_tile_geo_headers, to_http_response, to_http_response_cached};
use crate::stats::{PolygonMask, encode_auto_image};
use hyper::{Method, Request, StatusCode};
use std::borrow::Cow;
use std::sync::Arc;
use cogzilla_tiler::mosaic::catalog_ops::{
    empty_mosaic_tile_bytes, empty_mosaic_tile_error,
};
use crate::tile_cache::{TileHeaders, attach_cached_headers};
use cogzilla_tiler::{RenderPath, RenderPlan, RenderStyle, TilerOutputFormat};
use cogzilla_tiler::deps::tms::GeoBox;

fn prepare_mosaic_pq_cow<'a>(pq: &'a ParsedQuery) -> Result<Cow<'a, ParsedQuery>, EngineError> {
    if let Some(raw) = pq.expr_raw.as_deref().filter(|_| !pq.assets.is_empty())
        && crate::http::stac_helpers::names_in_expression(raw, &pq.assets)
    {
        return prepare_mosaic_pq(pq).map(Cow::Owned);
    }
    Ok(Cow::Borrowed(pq))
}

enum MosaicTilePlan {
    WebMercator {
        buf_bbox: [f64; 4],
        scenes: Vec<Vec<String>>,
        flat_used: Vec<String>,
    },
    OtherTms {
        epsg: u16,
        tb: [f64; 4],
        dst_crs: cogzilla_tiler::deps::proj::CrsModel,
        wgs: [f64; 4],
        scenes: Vec<Vec<String>>,
    },
}


fn empty_default_bands(pq: &ParsedQuery) -> u16 {
    if !pq.assets.is_empty() { pq.assets.len().min(16) as u16 } else if pq.bidx.is_empty() && (pq.colormap_explicit || pq.custom_colormap_json.is_some()) { 1 } else { 3 }
}

#[derive(Debug, Clone, Copy)]
struct EmptyMosaicTileSpec<'a> {
    tms: &'a str,
    tile: TileCoord,
    tile_wgs: [f64; 4],
    empty_as_200: bool,
    fmt: OutputFormat,
    ct: &'static str,
    auto_fmt: bool,
    out_dim: u32,
    bbox: [f64; 4],
    epsg: u16,
}

fn handle_empty_mosaic_tile(
    mosaic: &ResolvedMosaic,
    spec: &EmptyMosaicTileSpec<'_>,
    bands: &RenderStyle,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let EmptyMosaicTileSpec { tms, tile, tile_wgs, empty_as_200, fmt, ct, auto_fmt, out_dim, bbox, epsg } = *spec;
    if !empty_as_200 { return Err(empty_mosaic_tile_error(mosaic, tms, tile.z, tile.x, tile.y, tile_wgs)); }
    if auto_fmt {
        let raw = if let Some(fill) = bands.terrain_nodata_fill() {
            cogzilla_tiler::deps::kernel::empty_terrain_tile_bytes(out_dim, fill, OutputFormat::RawRgba)
        } else {
            cogzilla_tiler::deps::kernel::empty_tile_bytes(out_dim, OutputFormat::RawRgba, 3)
        };
        return Ok(encode_auto_image(out_dim as usize, out_dim as usize, &raw, pq.jpeg_quality, pq.return_mask));
    }
    let b = if let Some(fill) = bands.terrain_nodata_fill() {
        cogzilla_tiler::deps::kernel::empty_terrain_tile_bytes(out_dim, fill, fmt)
    } else {
        empty_mosaic_tile_bytes(fmt, out_dim, default_raw_band_count(bands, pq.pixel_selection), pq.return_mask)
    };
    Ok((wrap_geotiff_fmt(b, ct, fmt, out_dim, out_dim, bbox, epsg, pq.return_mask, pq.geotiff_write_options()), ct))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MosaicTileReq<'a> {
    pub(super) tms: &'a str,
    pub(super) zs: &'a str,
    pub(super) xs: &'a str,
    pub(super) ys: &'a str,
    pub(super) path: &'a str,
    pub(super) raw_query: &'a str,
    pub(super) last_seg: Option<&'a str>,
    pub(super) if_none_match: Option<&'a str>,
}

pub(super) async fn render_mosaic_endpoint_tile(
    engine: &Arc<TileEngine>,
    endpoint: &MosaicEndpoint,
    req: &MosaicTileReq<'_>,
    pq: &ParsedQuery,
) -> Resp {
    let MosaicTileReq { tms, zs, xs, ys, path, raw_query, last_seg, if_none_match } = *req;
    let eff_pq = match prepare_mosaic_pq_cow(pq) {
        Ok(p) => p,
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };
    let (pq, empty_as_200) = (eff_pq.as_ref(), endpoint.empty_tile_as_200());

    let (mosaic, source_id) = match endpoint.resolve_with_source_id(engine).await {
        Ok(m) => m,
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };
    let (Some(z), Some(x), Some((y, sc, ext))) = (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)) else {
        return to_http_response(
            engine,
            Err(EngineError::BadRequest(format!("invalid /{}/tiles coordinate path", endpoint.prefix()))),
            if_none_match,
        );
    };
    if z > 30 {
        return to_http_response(
            engine,
            Err(EngineError::NotFound(format!("invalid zoom level z={z} (expected 0..=30)"))),
            if_none_match,
        );
    }

    let (tile, auto_fmt) = (TileCoord { z, x, y }, ext.is_none() && pq.format_param.is_none());
    let query_ts = match sc { Some(s) if (1..=4).contains(&s) => s * 256, _ => pq.tile_size };

    let plan = if tms != "WebMercatorQuad" {
        let Some(tms_def) = cogzilla_tiler::deps::tms::lookup_tms(tms) else {
            return to_http_response(engine, Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'"))), if_none_match);
        };
        let Some(tb) = tms_def.tile_bounds(z, x, y, pq.buffer, query_ts) else {
            return to_http_response(
                engine,
                Err(EngineError::NotFound(format!("tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"))),
                if_none_match,
            );
        };
        let dst_crs = match tms_def.crs_model() {
            Ok(c) => c,
            Err(e) => return to_http_response(engine, Err(e.into()), if_none_match),
        };
        let wgs = match bbox_to_wgs84(tb, Some(&dst_crs)) {
            Ok(w) => w,
            Err(e) => return to_http_response(engine, Err(e), if_none_match),
        };
        let (_, scenes) = match query_scenes_wgs84(&mosaic, wgs, pq, None).await {
            Ok(res) => res,
            Err(e) => return to_http_response(engine, Err(e), if_none_match),
        };
        let flat_urls = flatten_grouped_hrefs(&scenes);
        let _ = ensure_sources_fresh_for_cache(engine, &flat_urls, pq.dem_url.as_deref()).await;
        MosaicTilePlan::OtherTms { epsg: tms_def.epsg, tb, dst_crs, wgs, scenes }
    } else {
        let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, query_ts);
        let out_dim = (query_ts as f32 + 2.0 * pq.buffer).round() as u32;
        let (_, scenes) = match query_scenes_3857(
            &mosaic,
            buf_bbox,
            pq,
            cogzilla_tiler::deps::catalog::coverage::SampleGrid::for_image(out_dim, out_dim, true),
        ).await {
            Ok(res) => res,
            Err(e) => return to_http_response(engine, Err(e), if_none_match),
        };
        let flat_used = flatten_grouped_hrefs(&scenes);
        let _ = ensure_sources_fresh_for_cache(engine, &flat_used, pq.dem_url.as_deref()).await;
        MosaicTilePlan::WebMercator { buf_bbox, scenes, flat_used }
    };

    let cache_key = format!("{path}?{raw_query}{source_id}");

    let cached = engine.tile_cache.get_or_render_with_headers(cache_key, || Box::pin(async {
        match plan {
            MosaicTilePlan::OtherTms { epsg, tb, dst_crs, wgs, scenes } => {
                let (mut treq, ct) = build_tile_request_for_tms(Some(engine), pq, &TileRequestParams { tile, scale_opt: sc, ext_opt: ext, default_bands: empty_default_bands(pq), sample_type: cogzilla_tiler::deps::raster::SampleType::Uint8 }, tms, None, true)?;
                validate_mosaic_tile_params(pq, treq.tile_size)?;
                let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
                if auto_fmt { treq.format = OutputFormat::RawRgba; }
                if scenes.is_empty() {
                    let (bytes, ct) = handle_empty_mosaic_tile(&mosaic, &EmptyMosaicTileSpec { tms, tile, tile_wgs: wgs, empty_as_200, fmt: treq.format, ct, auto_fmt, out_dim, bbox: tb, epsg }, &treq.style, pq)?;
                    return Ok((bytes, ct, TileHeaders::default()));
                }
                let (data, used, failed) = render_mosaic_scenes_bbox_composite(engine, &scenes, &MosaicCompositeTarget { bbox: tb, dst_crs: &dst_crs, out_w: out_dim, out_h: out_dim, poly_mask: None, fmt: treq.format, ct: if auto_fmt { "application/octet-stream" } else { ct }, epsg }, pq).await?;
                let mut extra_headers = TileHeaders::new();
                extra_headers.push_assets(&used);
                extra_headers.push_failed_assets(&failed);
                if auto_fmt {
                    let (bytes, ct) = encode_auto_image(out_dim as usize, out_dim as usize, &data, pq.jpeg_quality, pq.return_mask);
                    return Ok((bytes, ct, extra_headers));
                }
                Ok((mosaic_array_in_its_type(engine, array_asked(pq, last_seg.as_ref()), &used, pq.pixel_selection, data).await, ct, extra_headers))
            }
            MosaicTilePlan::WebMercator { buf_bbox, scenes, flat_used } => {
                if scenes.is_empty() {
                    let (treq, ct) = build_tile_request(Some(engine), pq, &TileRequestParams { tile, scale_opt: sc, ext_opt: ext, default_bands: empty_default_bands(pq), sample_type: cogzilla_tiler::deps::raster::SampleType::Uint8 }, false, None)?;
                    validate_mosaic_tile_params(pq, treq.tile_size)?;
                    let tile_wgs = cogzilla_tiler::stac::route_ops::mercator_bbox_to_wgs84(buf_bbox);
                    let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
                    let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, treq.tile_size);
                    let (bytes, ct) = handle_empty_mosaic_tile(&mosaic, &EmptyMosaicTileSpec { tms: "WebMercatorQuad", tile, tile_wgs, empty_as_200, fmt: treq.format, ct, auto_fmt, out_dim, bbox: buf_bbox, epsg: 3857 }, &treq.style, pq)?;
                    return Ok((bytes, ct, TileHeaders::default()));
                }

                let first_cogs = open_first_mosaic_scene_cogs(engine, &scenes).await?;
                let (db, mut st) = scene_data_bands_and_dtype(&first_cogs);
                let first_has_colormap = first_cogs.len() == 1 && first_cogs[0].index.color_map.is_some();
                let first_on_one_grid = first_cogs.len() == 1 || cogzilla_tiler::mosaic::engine::on_one_grid(&first_cogs);
                let (mut treq, ct) = build_tile_request(Some(engine), pq, &TileRequestParams { tile, scale_opt: sc, ext_opt: ext, default_bands: db, sample_type: st }, false, Some(&first_cogs[0]))?;
                validate_mosaic_tile_params(pq, treq.tile_size)?;
                let may_need_u16_png = ct == "image/png"
                    && !pq.unscale
                    && pq.rescale.is_empty()
                    && !pq.colormap_explicit
                    && pq.custom_colormap_json.is_none()
                    && pq.color_formula.is_none()
                    && pq.algorithm.is_none()
                    && pq.expr_raw.is_none();
                if scenes.len() > 1
                    && pq.pixel_selection != cogzilla_tiler::deps::kernel::pixel_selection::Selection::First
                    && (matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy)
                        || ct == crate::http::format::GEOTIFF_CONTENT_TYPE
                        || may_need_u16_png)
                {
                    let uris: Vec<String> = scenes.iter().skip(1).take(63).flat_map(|s| s.iter().cloned()).collect();
                    st = cogzilla_tiler::mosaic::render_ops::prescan_widest_sample_type(
                        &engine.tiler,
                        uris,
                        Some(st),
                    )
                    .await
                    .unwrap_or(st);
                }
                if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy)
                    || ct == crate::http::format::GEOTIFF_CONTENT_TYPE
                {
                    treq.format = geotiff_render_format(treq.format, ct, pq, Some(&first_cogs[0]), &treq.style, st, true);
                }
                let ts = treq.tile_size;
                if auto_fmt {
                    treq.format = OutputFormat::RawRgba;
                } else if wants_u16_png(treq.format, ct, pq, Some(&first_cogs[0]), &treq.style, st) {
                    // Keep RawF32 here (rather than `u16_png_render_format`, which only inspects
                    // the first COG) so multi-scene fallback tracks per-pixel coverage via NaN
                    // without synthesizing an NPY mask from a single scene.
                    treq.format = OutputFormat::RawF32;
                }
                let (fmt, out_dim) = (treq.format, (ts as f32 + 2.0 * pq.buffer).round() as u32);
                let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, ts);

                let mut cur_scenes = scenes;
                let mut flat_used = flat_used;
                let (b, failed) = loop {
                    let mut failed = Vec::new();
                    let b = if first_on_one_grid
                        && (!first_has_colormap || pq.colormap_explicit)
                        && pq.custom_colormap_json.is_none()
                        && pq.buffer == 0.0
                        && let Some(wm) = cogzilla_tiler::deps::tms::lookup_tms("WebMercatorQuad")
                        && let Ok(geobox) = GeoBox::from_tms_tile(wm, z, x, y, Some(ts))
                    {
                        let reader = mosaic_reader(engine, &mosaic, pq);
                        let plan = RenderPlan {
                            style: treq.style.clone(),
                            format: TilerOutputFormat::Raster(treq.format),
                            resample: treq.resample,
                            unscale: pq.unscale,
                            nodata_override: pq.nodata,
                            return_mask: pq.return_mask,
                            buffer_px: 0,
                            custom_colormap: None,
                            color_formula: pq.parse_color_formula()?,
                            ortho: pq.ortho_options(),
                        };
                        if let Some(report) = Box::pin(reader.try_render_fast_scenes(&cur_scenes, &geobox, &plan)).await? {
                            debug_assert_ne!(report.output.path, RenderPath::Generic);
                            failed = report.failed_assets;
                            report.output.bytes
                        } else {
                            Box::pin(render_mosaic_scenes_styled(engine, &cur_scenes, treq.clone(), pq, first_has_colormap, first_on_one_grid, &mut failed)).await?
                        }
                    } else {
                        Box::pin(render_mosaic_scenes_styled(engine, &cur_scenes, treq.clone(), pq, first_has_colormap, first_on_one_grid, &mut failed)).await?
                    };
                    // Two-phase coverage-pruning fallback for `Selection::First`:
                    // Catalog footprint pruning avoids reading rear Parquet row groups when front
                    // scenes fill 100% of pixels, but front scenes may contain nodata/cloud holes.
                    // If any pixel remains unfilled, re-query without coverage pruning and re-render
                    // only when additional rear scenes exist.
                    if pq.pixel_selection == cogzilla_tiler::deps::kernel::pixel_selection::Selection::First
                        && rendered_has_unfilled_pixels(fmt, &b, (out_dim as usize) * (out_dim as usize), pq.return_mask)
                    {
                        let (_, unpruned_scenes) = Box::pin(query_scenes_3857(&mosaic, buf_bbox, pq, None)).await?;
                        if unpruned_scenes.len() > cur_scenes.len() {
                            flat_used = flatten_grouped_hrefs(&unpruned_scenes);
                            let _ = Box::pin(ensure_sources_fresh_for_cache(engine, &flat_used, pq.dem_url.as_deref())).await;
                            cur_scenes = unpruned_scenes;
                            continue;
                        }
                    }
                    break (b, failed);
                };
                let mut extra_headers = TileHeaders::new();
                extra_headers.push_failed_assets(&failed);
                let ok_assets: Vec<String> = flat_used.iter().filter(|a| !failed.contains(a)).cloned().collect();
                extra_headers.push_assets(&ok_assets);
                let geotiff_nodata = crate::http::ogc::resolve_geotiff_nodata(pq, first_cogs.first().map(Arc::as_ref));
                let (data, ct) = finalize_image_output_with_nodata(b, ct, fmt, auto_fmt, out_dim, out_dim, buf_bbox, 3857, pq.jpeg_quality, pq.return_mask, geotiff_nodata.as_deref(), pq.geotiff_write_options());
                Ok((mosaic_array_in_its_type(engine, array_asked(pq, last_seg.as_ref()), &flat_used, pq.pixel_selection, data).await, ct, extra_headers))
            }
        }
    })).await;

    let extra_headers = cached.as_ref().ok().map(|t| (Arc::clone(&t.extra_headers), t.has_failed_assets()));
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    if let Some((extra, has_failed)) = extra_headers {
        attach_cached_headers(&mut resp, &extra, has_failed);
    }
    attach_tile_geo_headers(&mut resp, tms, z, x, y, sc, pq);
    resp
}

pub(super) async fn handle_mosaic_statistics<B>(
    engine: &Arc<TileEngine>, endpoint: &MosaicEndpoint, method: &Method, pq: ParsedQuery, req: Request<B>,
) -> Result<Resp, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let accept_hdr = req.headers().get(hyper::header::ACCEPT).and_then(|v| v.to_str().ok()).map(str::to_string);
    let ndjson = crate::http::statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST { read_limited_body(req.into_body()).await? } else { Bytes::new() };
    crate::http::statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    let mosaic = Arc::new(endpoint.resolve(engine).await?);
    let (bounds, stats_opts, pq_shared) = (mosaic.effective_bounds_wgs84(), build_stats_options(&pq, false)?, Arc::new(pq.clone()));

    let compute_for_mask = {
        let (eng_m, mosaic_m, opts_m, pq_m) = (Arc::clone(engine), Arc::clone(&mosaic), stats_opts.clone(), Arc::clone(&pq_shared));
        Arc::new(move |mask: Arc<PolygonMask>, bbox: [f64; 4]| {
            let (eng, mosaic_c, opts, pq_c) = (Arc::clone(&eng_m), Arc::clone(&mosaic_m), opts_m.clone(), Arc::clone(&pq_m));
            async move {
                let (_, scenes) = if mask.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    query_scenes_wgs84(&mosaic_c, bbox, &pq_c, None).await?
                };
                if scenes.is_empty() {
                    return compute_mosaic_empty_polygon_stats(&eng, &mosaic_c, &mask, &pq_c, &opts).await;
                }
                compute_mosaic_scenes_statistics_with_fold(&eng, &scenes, bbox, Some(&mask), &pq_c, &opts).await
            }
        })
    };

    if let Some(zones_url) = pq.zones_url.as_deref() {
        return crate::http::statistics::execute_zones_statistics(
            engine,
            &crate::http::statistics::ZonesStatsRequest {
                zones_url,
                id_field: pq.id_field.as_deref(),
                columns: pq.columns.as_deref(),
                return_geometry: pq.return_geometry,
                explicit_coord_crs: pq.coord_crs.as_ref(),
                dataset_wgs84_bounds: mosaic.bounds_wgs84(),
                bbox_param: pq.bbox_param,
                bbox_crs: pq.bbox_crs.as_ref().map(|(c, _)| c),
                ndjson,
            },
            move |mask, bbox| compute_for_mask(mask, bbox),
        ).await;
    }
    if *method == Method::GET || body_bytes.is_empty() {
        let (_, scenes) = query_scenes_wgs84(&mosaic, bounds, &pq, None).await?;
        let (json, used) = compute_mosaic_scenes_statistics_with_fold(engine, &scenes, bounds, None, &pq, &stats_opts).await?;
        let mut resp = plain_resp(StatusCode::OK, Bytes::from(json.to_string()), "application/json");
        attach_x_assets(&mut resp, &used);
        return Ok(resp);
    }
    dispatch_geojson_stats(&body_bytes, pq.coord_crs.as_ref(), pq.return_geometry, ndjson, true, compute_for_mask).await
}

/// Returns `true` if a rendered mosaic tile still has at least one unfilled/nodata/transparent pixel.
fn rendered_has_unfilled_pixels(
    fmt: OutputFormat,
    bytes: &[u8],
    n_px: usize,
    return_mask: bool,
) -> bool {
    if n_px == 0 || bytes.is_empty() {
        return false;
    }
    match fmt {
        OutputFormat::RawRgba => bytes.chunks_exact(4).any(|px| px[3] == 0),
        OutputFormat::Png => {
            if let Ok((_, _, rgba)) = cogzilla_tiler::deps::codec::decode_png_rgba(bytes) {
                rgba.chunks_exact(4).any(|px| px[3] == 0)
            } else {
                false
            }
        }
        OutputFormat::RawF32 => {
            if return_mask && bytes.len() >= n_px * 4 && bytes.len().is_multiple_of(n_px * 4) {
                let mask_off = bytes.len() - n_px * 4;
                bytes[mask_off..].chunks_exact(4).any(|c| {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    !v.is_finite() || v <= 0.0
                })
            } else {
                bytes.chunks_exact(4).any(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_nan())
            }
        }
        OutputFormat::RawF64 => {
            if return_mask && bytes.len() >= n_px * 8 && bytes.len().is_multiple_of(n_px * 8) {
                let mask_off = bytes.len() - n_px * 8;
                bytes[mask_off..].chunks_exact(8).any(|c| {
                    let v = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    !v.is_finite() || v <= 0.0
                })
            } else {
                bytes.chunks_exact(8).any(|c| {
                    f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]).is_nan()
                })
            }
        }
        OutputFormat::Npy | OutputFormat::NpyF64 => {
            if bytes.len() <= 10 || &bytes[0..6] != b"\x93NUMPY" {
                return false;
            }
            let (hdr_len, hdr_start): (usize, usize) = if bytes[6] == 1 {
                (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
            } else if bytes.len() >= 12 {
                (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
            } else {
                return false;
            };
            let data_start = hdr_start.saturating_add(hdr_len);
            if data_start >= bytes.len() {
                return false;
            }
            let data = &bytes[data_start..];
            let is_f64 = matches!(fmt, OutputFormat::NpyF64)
                || std::str::from_utf8(&bytes[hdr_start..data_start]).is_ok_and(|h| h.contains("<f8"));
            if is_f64 {
                rendered_has_unfilled_pixels(OutputFormat::RawF64, data, n_px, return_mask)
            } else {
                rendered_has_unfilled_pixels(OutputFormat::RawF32, data, n_px, return_mask)
            }
        }
        // Conservative default for formats whose alpha/nodata mask is not cheaply inspected
        // here (WebP, JPEG, GeoTIFF, JXL): assume unfilled pixels may remain so the caller
        // falls back to the unpruned scene list rather than silently dropping rear scenes.
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query;
    use cogzilla_tiler::deps::catalog::catalog::{InMemoryCatalog, MosaicJsonCatalog};
    use cogzilla_tiler::deps::kernel::DemAlgorithm;
    use http_body_util::{BodyExt, Full};
    use hyper::header::{ACCEPT, CONTENT_TYPE, ETAG};

    fn empty_resolved_mosaic() -> ResolvedMosaic {
        ResolvedMosaic::Catalog {
            catalog: Arc::new(InMemoryCatalog::new(vec![])),
        }
    }

    fn empty_mosaicjson_resolved() -> ResolvedMosaic {
        let cat = MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{}}"#,
        )
        .expect("valid empty MosaicJSON");
        ResolvedMosaic::MosaicJson(Arc::new(cat))
    }

    fn default_rgb_style() -> RenderStyle {
        RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        }
    }

    fn terrain_style() -> RenderStyle {
        RenderStyle::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium { nodata_height: None },
            math: None,
        }
    }

    async fn read_resp_bytes(resp: Resp) -> (StatusCode, hyper::HeaderMap, Bytes) {
        let (parts, body) = resp.into_parts();
        let bytes = body.collect().await.map(|c| c.to_bytes()).unwrap_or_default();
        (parts.status, parts.headers, bytes)
    }

    #[test]
    fn prepare_mosaic_pq_cow_borrows_when_unchanged_and_owns_when_rewriting_asset_expr() {
        let pq_none = parse_query(None);
        assert!(matches!(prepare_mosaic_pq_cow(&pq_none).unwrap(), Cow::Borrowed(_)));

        let pq_no_assets = parse_query(Some("expression=b1%2Bb2"));
        assert!(matches!(prepare_mosaic_pq_cow(&pq_no_assets).unwrap(), Cow::Borrowed(_)));

        let pq_bidx_expr = parse_query(Some("assets=red&assets=nir&expression=b1%2Bb2"));
        assert!(matches!(prepare_mosaic_pq_cow(&pq_bidx_expr).unwrap(), Cow::Borrowed(_)));

        let pq_named = parse_query(Some("assets=red&assets=nir&expression=(nir-red)/(nir%2Bred)"));
        let out = prepare_mosaic_pq_cow(&pq_named).unwrap();
        assert!(matches!(out, Cow::Owned(_)));
        let rewritten = out.expr_raw.as_deref().unwrap();
        assert!(!rewritten.contains("nir"));
        assert!(!rewritten.contains("red"));
        assert!(rewritten.contains("b1") && rewritten.contains("b2"));
    }

    #[test]
    fn empty_default_bands_respects_assets_colormap_and_clamp() {
        assert_eq!(empty_default_bands(&parse_query(None)), 3);
        assert_eq!(empty_default_bands(&parse_query(Some("assets=red&assets=nir"))), 2);

        let twenty_assets = (1..=20).map(|i| format!("assets=b{i}")).collect::<Vec<_>>().join("&");
        assert_eq!(empty_default_bands(&parse_query(Some(&twenty_assets))), 16);

        assert_eq!(empty_default_bands(&parse_query(Some("colormap_name=viridis"))), 1);
        assert_eq!(
            empty_default_bands(&parse_query(Some("colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D"))),
            1
        );
        // Explicit bidx takes precedence over colormap-only single-band default.
        assert_eq!(empty_default_bands(&parse_query(Some("bidx=1&colormap_name=viridis"))), 3);
    }

    #[test]
    fn handle_empty_mosaic_tile_errors_when_not_empty_as_200_and_encodes_png_geotiff_and_terrain() {
        let tile = TileCoord { z: 0, x: 0, y: 0 };
        let tile_wgs = [-180.0, -85.05112878, 180.0, 85.05112878];
        let bbox = [-20_037_508.34, -20_037_508.34, 20_037_508.34, 20_037_508.34];
        let pq = parse_query(None);

        // 1. empty_as_200 = false returns NoContent inside bounds and NotFound outside bounds.
        let mj = empty_mosaicjson_resolved();
        let err_spec = EmptyMosaicTileSpec {
            tms: "WebMercatorQuad",
            tile,
            tile_wgs,
            empty_as_200: false,
            fmt: OutputFormat::Png,
            ct: "image/png",
            auto_fmt: false,
            out_dim: 64,
            bbox,
            epsg: 3857,
        };
        let err_in = handle_empty_mosaic_tile(&mj, &err_spec, &default_rgb_style(), &pq).unwrap_err();
        assert!(matches!(err_in, EngineError::NoContent), "expected NoContent inside bounds, got {err_in:?}");

        let small_mj = ResolvedMosaic::MosaicJson(Arc::new(
            MosaicJsonCatalog::from_json_str(
                r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[0,0,10,10],"tiles":{}}"#,
            )
            .expect("valid bounded MosaicJSON"),
        ));
        let oob_spec = EmptyMosaicTileSpec {
            tile: TileCoord { z: 2, x: 0, y: 0 },
            tile_wgs: [-180.0, 66.5, -90.0, 85.05],
            ..err_spec
        };
        let err_oob = handle_empty_mosaic_tile(&small_mj, &oob_spec, &default_rgb_style(), &pq).unwrap_err();
        assert!(matches!(err_oob, EngineError::NotFound(_)), "expected NotFound outside bounds, got {err_oob:?}");

        let cat = empty_resolved_mosaic();

        // 2. empty_as_200 = true with auto_fmt encodes a valid PNG (alpha present).
        let auto_spec = EmptyMosaicTileSpec {
            empty_as_200: true,
            auto_fmt: true,
            ..err_spec
        };
        let (auto_bytes, auto_ct) =
            handle_empty_mosaic_tile(&cat, &auto_spec, &default_rgb_style(), &pq).unwrap();
        assert_eq!(auto_ct, "image/png");
        assert!(auto_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 3. empty_as_200 = true with explicit PNG format encodes a valid PNG.
        let png_spec = EmptyMosaicTileSpec {
            empty_as_200: true,
            auto_fmt: false,
            ..err_spec
        };
        let (png_bytes, png_ct) =
            handle_empty_mosaic_tile(&cat, &png_spec, &default_rgb_style(), &pq).unwrap();
        assert_eq!(png_ct, "image/png");
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 4. empty_as_200 = true with terrain style (auto_fmt and explicit PNG) produces valid PNG.
        let (terr_auto, terr_auto_ct) =
            handle_empty_mosaic_tile(&cat, &auto_spec, &terrain_style(), &pq).unwrap();
        assert!(matches!(terr_auto_ct, "image/png" | "image/jpeg"));
        assert!(!terr_auto.is_empty());

        let (terr_png, terr_png_ct) =
            handle_empty_mosaic_tile(&cat, &png_spec, &terrain_style(), &pq).unwrap();
        assert_eq!(terr_png_ct, "image/png");
        assert!(terr_png.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 5. empty_as_200 = true with GeoTIFF output wraps raw f32 into a valid TIFF header.
        let tif_spec = EmptyMosaicTileSpec {
            empty_as_200: true,
            auto_fmt: false,
            fmt: OutputFormat::RawF32,
            ct: "image/tiff; application=geotiff",
            ..err_spec
        };
        let (tif_bytes, tif_ct) =
            handle_empty_mosaic_tile(&cat, &tif_spec, &default_rgb_style(), &pq).unwrap();
        assert_eq!(tif_ct, "image/tiff; application=geotiff");
        assert!(
            tif_bytes.starts_with(b"II\x2a\x00") || tif_bytes.starts_with(b"MM\x00\x2a"),
            "expected TIFF magic bytes"
        );
    }

    #[tokio::test]
    async fn render_mosaic_endpoint_tile_validates_endpoint_coords_zoom_and_tms() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        engine.register_catalog("empty_cat", Arc::new(InMemoryCatalog::new(vec![])));
        let pq = parse_query(None);

        // Missing ?url= for MosaicJson -> 400 Bad Request.
        let (st, _, body) = read_resp_bytes(
            render_mosaic_endpoint_tile(
                &engine,
                &MosaicEndpoint::MosaicJson { url: None },
                &MosaicTileReq {
                    tms: "WebMercatorQuad",
                    zs: "0",
                    xs: "0",
                    ys: "0.png",
                    path: "/mosaicjson/tiles/WebMercatorQuad/0/0/0.png",
                    raw_query: "",
                    last_seg: Some("0.png"),
                    if_none_match: None,
                },
                &pq,
            )
            .await,
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(std::str::from_utf8(&body).unwrap().contains("missing ?url="));

        // Unknown named catalog -> 404 Not Found.
        let (st, _, _) = read_resp_bytes(
            render_mosaic_endpoint_tile(
                &engine,
                &MosaicEndpoint::NamedCatalog { name: "missing_cat".into() },
                &MosaicTileReq {
                    tms: "WebMercatorQuad",
                    zs: "0",
                    xs: "0",
                    ys: "0.png",
                    path: "/mosaic/missing_cat/tiles/WebMercatorQuad/0/0/0.png",
                    raw_query: "",
                    last_seg: Some("0.png"),
                    if_none_match: None,
                },
                &pq,
            )
            .await,
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);

        let cat_ep = MosaicEndpoint::NamedCatalog { name: "empty_cat".into() };

        // Invalid coordinate syntax -> 400 Bad Request mentioning prefix.
        let (st, _, body) = read_resp_bytes(
            render_mosaic_endpoint_tile(
                &engine,
                &cat_ep,
                &MosaicTileReq {
                    tms: "WebMercatorQuad",
                    zs: "notz",
                    xs: "0",
                    ys: "0.png",
                    path: "/mosaic/empty_cat/tiles/WebMercatorQuad/notz/0/0.png",
                    raw_query: "",
                    last_seg: Some("0.png"),
                    if_none_match: None,
                },
                &pq,
            )
            .await,
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(std::str::from_utf8(&body).unwrap().contains("invalid /mosaic/empty_cat/tiles coordinate path"));

        // Zoom > 30 -> 404 Not Found.
        let (st, _, body) = read_resp_bytes(
            render_mosaic_endpoint_tile(
                &engine,
                &cat_ep,
                &MosaicTileReq {
                    tms: "WebMercatorQuad",
                    zs: "31",
                    xs: "0",
                    ys: "0.png",
                    path: "/mosaic/empty_cat/tiles/WebMercatorQuad/31/0/0.png",
                    raw_query: "",
                    last_seg: Some("0.png"),
                    if_none_match: None,
                },
                &pq,
            )
            .await,
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert!(std::str::from_utf8(&body).unwrap().contains("invalid zoom level z=31"));

        // Unknown TMS -> 404 Not Found.
        let (st, _, body) = read_resp_bytes(
            render_mosaic_endpoint_tile(
                &engine,
                &cat_ep,
                &MosaicTileReq {
                    tms: "NoSuchTms",
                    zs: "0",
                    xs: "0",
                    ys: "0.png",
                    path: "/mosaic/empty_cat/tiles/NoSuchTms/0/0/0.png",
                    raw_query: "",
                    last_seg: Some("0.png"),
                    if_none_match: None,
                },
                &pq,
            )
            .await,
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert!(std::str::from_utf8(&body).unwrap().contains("unknown TileMatrixSet 'NoSuchTms'"));

        // Out-of-range coordinate for non-WebMercator TMS -> 404 Not Found.
        let (st, _, body) = read_resp_bytes(
            render_mosaic_endpoint_tile(
                &engine,
                &cat_ep,
                &MosaicTileReq {
                    tms: "WGS1984Quad",
                    zs: "0",
                    xs: "99",
                    ys: "0.png",
                    path: "/mosaic/empty_cat/tiles/WGS1984Quad/0/99/0.png",
                    raw_query: "",
                    last_seg: Some("0.png"),
                    if_none_match: None,
                },
                &pq,
            )
            .await,
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert!(std::str::from_utf8(&body).unwrap().contains("out of range for TileMatrixSet 'WGS1984Quad'"));
    }

    #[tokio::test]
    async fn render_mosaic_endpoint_tile_empty_catalog_renders_webmercator_other_tms_and_caches() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        engine.register_catalog("empty_cat", Arc::new(InMemoryCatalog::new(vec![])));
        let cat_ep = MosaicEndpoint::NamedCatalog { name: "empty_cat".into() };
        let pq = parse_query(None);

        // 1. WebMercatorQuad empty tile returns 200 PNG with ETag and geo headers.
        let wm_req = MosaicTileReq {
            tms: "WebMercatorQuad",
            zs: "0",
            xs: "0",
            ys: "0.png",
            path: "/mosaic/empty_cat/tiles/WebMercatorQuad/0/0/0.png",
            raw_query: "",
            last_seg: Some("0.png"),
            if_none_match: None,
        };
        let (st, hdrs, body) = read_resp_bytes(render_mosaic_endpoint_tile(&engine, &cat_ep, &wm_req, &pq).await).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "image/png");
        assert!(body.starts_with(b"\x89PNG\r\n\x1a\n"));
        let etag = hdrs.get(ETAG).expect("cached tile should carry ETag").to_str().unwrap().to_string();

        // 2. Conditional GET with matching ETag returns 304 Not Modified from tile cache.
        let wm_req_304 = MosaicTileReq { if_none_match: Some(&etag), ..wm_req };
        let (st304, _, body304) =
            read_resp_bytes(render_mosaic_endpoint_tile(&engine, &cat_ep, &wm_req_304, &pq).await).await;
        assert_eq!(st304, StatusCode::NOT_MODIFIED);
        assert!(body304.is_empty());

        // 3. Auto-format (no extension, no format param) returns 200 PNG.
        let auto_req = MosaicTileReq {
            tms: "WebMercatorQuad",
            zs: "0",
            xs: "0",
            ys: "0",
            path: "/mosaic/empty_cat/tiles/WebMercatorQuad/0/0/0",
            raw_query: "",
            last_seg: Some("0"),
            if_none_match: None,
        };
        let (st_auto, hdrs_auto, body_auto) =
            read_resp_bytes(render_mosaic_endpoint_tile(&engine, &cat_ep, &auto_req, &pq).await).await;
        assert_eq!(st_auto, StatusCode::OK);
        assert_eq!(hdrs_auto.get(CONTENT_TYPE).unwrap(), "image/png");
        assert!(body_auto.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 4. Other TMS (WGS1984Quad) empty tile returns 200 PNG.
        let wgs_req = MosaicTileReq {
            tms: "WGS1984Quad",
            zs: "0",
            xs: "0",
            ys: "0.png",
            path: "/mosaic/empty_cat/tiles/WGS1984Quad/0/0/0.png",
            raw_query: "",
            last_seg: Some("0.png"),
            if_none_match: None,
        };
        let (st_wgs, hdrs_wgs, body_wgs) =
            read_resp_bytes(render_mosaic_endpoint_tile(&engine, &cat_ep, &wgs_req, &pq).await).await;
        assert_eq!(st_wgs, StatusCode::OK);
        assert_eq!(hdrs_wgs.get(CONTENT_TYPE).unwrap(), "image/png");
        assert!(body_wgs.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 5. Invalid tile_size (< 64) fails validation with 400 Bad Request.
        let bad_ts_pq = parse_query(Some("tilesize=32"));
        let (st_bad, _, _) = read_resp_bytes(
            render_mosaic_endpoint_tile(&engine, &cat_ep, &wgs_req, &bad_ts_pq).await,
        )
        .await;
        assert_eq!(st_bad, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn handle_mosaic_statistics_error_paths_and_empty_catalog_geojson() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        engine.register_catalog("empty_cat", Arc::new(InMemoryCatalog::new(vec![])));
        let cat_ep = MosaicEndpoint::NamedCatalog { name: "empty_cat".into() };

        // 1. POST with both ?zones_url=... and a non-empty body is rejected with BadRequest.
        let pq_zones = parse_query(Some("zones_url=https://example.com/zones.geojson"));
        let req_both = Request::builder()
            .method(Method::POST)
            .uri("/mosaic/empty_cat/statistics?zones_url=https://example.com/zones.geojson")
            .body(Full::new(Bytes::from_static(br#"{"type":"Polygon","coordinates":[]}"#)))
            .unwrap();
        let err = handle_mosaic_statistics(&engine, &cat_ep, &Method::POST, pq_zones, req_both)
            .await
            .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(_)), "expected BadRequest, got {err:?}");

        // 2. Missing ?url= for MosaicJson returns BadRequest.
        let req_mj = Request::builder()
            .method(Method::GET)
            .uri("/mosaicjson/statistics")
            .body(Full::new(Bytes::new()))
            .unwrap();
        let err = handle_mosaic_statistics(
            &engine,
            &MosaicEndpoint::MosaicJson { url: None },
            &Method::GET,
            parse_query(None),
            req_mj,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(_)), "expected BadRequest, got {err:?}");

        // 3. Unknown named catalog returns NotFound.
        let req_missing = Request::builder()
            .method(Method::GET)
            .uri("/mosaic/does_not_exist/statistics")
            .body(Full::new(Bytes::new()))
            .unwrap();
        let err = handle_mosaic_statistics(
            &engine,
            &MosaicEndpoint::NamedCatalog { name: "does_not_exist".into() },
            &Method::GET,
            parse_query(None),
            req_missing,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, EngineError::NotFound(_)), "expected NotFound, got {err:?}");

        // 4. POST with malformed JSON body returns BadRequest.
        let req_bad_json = Request::builder()
            .method(Method::POST)
            .uri("/mosaic/empty_cat/statistics")
            .body(Full::new(Bytes::from_static(b"{not-valid-json")))
            .unwrap();
        let err = handle_mosaic_statistics(
            &engine,
            &cat_ep,
            &Method::POST,
            parse_query(None),
            req_bad_json,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(_)), "expected BadRequest, got {err:?}");

        // 5. POST with valid GeoJSON Feature on empty catalog exercises empty-polygon stats path.
        let feature = serde_json::json!({
            "type": "Feature",
            "id": "zone-1",
            "properties": { "name": "zone-1" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
            }
        });
        let req_poly = Request::builder()
            .method(Method::POST)
            .uri("/mosaic/empty_cat/statistics")
            .body(Full::new(Bytes::from(feature.to_string())))
            .unwrap();
        let resp = handle_mosaic_statistics(
            &engine,
            &cat_ep,
            &Method::POST,
            parse_query(None),
            req_poly,
        )
        .await
        .expect("empty catalog polygon stats should succeed");
        let (st, hdrs, body) = read_resp_bytes(resp).await;
        assert_eq!(st, StatusCode::OK);
        assert!(hdrs.get(CONTENT_TYPE).unwrap().to_str().unwrap().contains("json"));
        let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["type"], "Feature");
        assert_eq!(val["properties"]["name"], "zone-1");
        assert!(val["properties"]["statistics"].is_object());

        // 6. POST FeatureCollection with Accept: application/x-ndjson streams NDJSON lines.
        let fc = serde_json::json!({
            "type": "FeatureCollection",
            "features": [feature]
        });
        let req_ndjson = Request::builder()
            .method(Method::POST)
            .uri("/mosaic/empty_cat/statistics")
            .header(ACCEPT, "application/x-ndjson")
            .body(Full::new(Bytes::from(fc.to_string())))
            .unwrap();
        let resp_nd = handle_mosaic_statistics(
            &engine,
            &cat_ep,
            &Method::POST,
            parse_query(None),
            req_ndjson,
        )
        .await
        .expect("empty catalog NDJSON stats should succeed");
        let (st_nd, hdrs_nd, body_nd) = read_resp_bytes(resp_nd).await;
        assert_eq!(st_nd, StatusCode::OK);
        assert!(hdrs_nd.get(CONTENT_TYPE).unwrap().to_str().unwrap().contains("ndjson"));
        let line: serde_json::Value =
            serde_json::from_str(std::str::from_utf8(&body_nd).unwrap().trim()).unwrap();
        assert_eq!(line["id"], "zone-1");
        assert!(line["statistics"].is_object());
    }
}
