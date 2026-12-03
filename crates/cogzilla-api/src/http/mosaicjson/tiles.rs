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
use crate::http::array_resolve::{array_asked, attach_x_assets, finalize_image_output, mosaic_array_in_its_type};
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
use crate::tile_cache::{attach_cached_headers, push_redacted_asset_header};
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

    let cached = engine.tile_cache.get_or_render_with_headers(cache_key, || async {
        match plan {
            MosaicTilePlan::OtherTms { epsg, tb, dst_crs, wgs, scenes } => {
                let (mut treq, ct) = build_tile_request_for_tms(Some(engine), pq, &TileRequestParams { tile, scale_opt: sc, ext_opt: ext, default_bands: empty_default_bands(pq), sample_type: cogzilla_tiler::deps::raster::SampleType::Uint8 }, tms, None, true)?;
                validate_mosaic_tile_params(pq, treq.tile_size)?;
                let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
                if auto_fmt { treq.format = OutputFormat::RawRgba; }
                if scenes.is_empty() {
                    let (bytes, ct) = handle_empty_mosaic_tile(&mosaic, &EmptyMosaicTileSpec { tms, tile, tile_wgs: wgs, empty_as_200, fmt: treq.format, ct, auto_fmt, out_dim, bbox: tb, epsg }, &treq.style, pq)?;
                    return Ok((bytes, ct, Vec::new()));
                }
                let (data, used, failed) = render_mosaic_scenes_bbox_composite(engine, &scenes, &MosaicCompositeTarget { bbox: tb, dst_crs: &dst_crs, out_w: out_dim, out_h: out_dim, poly_mask: None, fmt: treq.format, ct: if auto_fmt { "application/octet-stream" } else { ct }, epsg }, pq).await?;
                let mut extra_headers = Vec::new();
                push_redacted_asset_header(&mut extra_headers, "x-assets", &used);
                push_redacted_asset_header(&mut extra_headers, "x-failed-assets", &failed);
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
                    return Ok((bytes, ct, Vec::new()));
                }

                let first_cogs = open_first_mosaic_scene_cogs(engine, &scenes).await?;
                let (db, mut st) = scene_data_bands_and_dtype(&first_cogs);
                let first_has_colormap = first_cogs.len() == 1 && first_cogs[0].index.color_map.is_some();
                let first_on_one_grid = first_cogs.len() == 1 || cogzilla_tiler::mosaic::engine::on_one_grid(&first_cogs);
                let (mut treq, ct) = build_tile_request(Some(engine), pq, &TileRequestParams { tile, scale_opt: sc, ext_opt: ext, default_bands: db, sample_type: st }, false, Some(&first_cogs[0]))?;
                validate_mosaic_tile_params(pq, treq.tile_size)?;
                if scenes.len() > 1
                    && (matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy)
                        || ct == crate::http::format::GEOTIFF_CONTENT_TYPE
                        || ct == "image/png")
                {
                    for later_scene in scenes.iter().skip(1).take(63) {
                        for href in later_scene {
                            if let Ok(cog) = engine.tiler.open_cog(href).await {
                                st = cogzilla_tiler::array_type::wider_type(st, cog.index.full_res().sample_type);
                            }
                        }
                    }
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
                    treq.format = OutputFormat::RawF32;
                }
                let (fmt, out_dim) = (treq.format, (ts as f32 + 2.0 * pq.buffer).round() as u32);
                let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, ts);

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
                    if let Some(report) = reader.try_render_fast_scenes(&scenes, &geobox, &plan).await? {
                        debug_assert_ne!(report.output.path, RenderPath::Generic);
                        failed = report.failed_assets;
                        report.output.bytes
                    } else {
                        render_mosaic_scenes_styled(engine, &scenes, treq, pq, first_has_colormap, first_on_one_grid, &mut failed).await?
                    }
                } else {
                    render_mosaic_scenes_styled(engine, &scenes, treq, pq, first_has_colormap, first_on_one_grid, &mut failed).await?
                };
                let mut extra_headers = Vec::new();
                push_redacted_asset_header(&mut extra_headers, "x-failed-assets", &failed);
                let ok_assets: Vec<String> = flat_used.iter().filter(|a| !failed.contains(a)).cloned().collect();
                push_redacted_asset_header(&mut extra_headers, "x-assets", &ok_assets);
                let (data, ct) = finalize_image_output(b, ct, fmt, auto_fmt, out_dim, out_dim, buf_bbox, 3857, pq.jpeg_quality, pq.return_mask, pq.geotiff_write_options());
                Ok((mosaic_array_in_its_type(engine, array_asked(pq, last_seg.as_ref()), &flat_used, pq.pixel_selection, data).await, ct, extra_headers))
            }
        }
    }).await;

    let extra_headers = cached.as_ref().ok().map(|t| Arc::clone(&t.extra_headers));
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    if let Some(extra) = extra_headers {
        attach_cached_headers(&mut resp, &extra);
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
