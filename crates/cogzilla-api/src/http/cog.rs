//! Thin `/cog/*` HTTP route family handler backed by [`CogReader`] / [`MultiCogReader`]
//! (`DatasetReader`) for tile, bbox, preview, map, point, and bounds queries, delegating
//! COG analytics, STAC-item assembly, and DEM stats to `cogzilla-tiler`.

use cogzilla_tiler::deps::proj::TileCoord;
use crate::http::{analytics, contours};
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::{OutputFormat, ResampleMode};
use cogzilla_tiler::bbox::render_wgs84_bbox_stats_with_ortho;
use crate::api::metadata::build_tilejson_with_ortho;
use cogzilla_tiler::metadata::{build_cog_info_geojson_with_ortho, build_cog_info_with_ortho, build_cog_validate};
use cogzilla_tiler::statistics::compute_statistics_with_options_and_ortho;
use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::http::{RequestCtx, Resp};
use crate::http::array_resolve::{ArrayAsked, array_asked, cog_array_in_its_type, cog_tile_in_its_type, finalize_image_output_with_nodata, geotiff_stage_options};
use crate::http::band_request::{BboxDimsQuery, apply_unscale_cogs, aspect_preserving_dims, build_band_request_from_style, build_render_style, resolve_bbox_query_dims_with_ortho, resolve_resample};
use crate::http::format::{GEOTIFF_CONTENT_TYPE, data_band_count, geotiff_render_format, target_grid_cog, wants_u16_png, widest_sample_type, wrap_geotiff_fmt_with_nodata};
use crate::http::geo::{bbox_to_wgs84, cog_native_epsg_and_bounds, coord_to_lonlat, dataset_native_crs_and_bounds_with_ortho, reproject_wgs84_bounds, tile_intersects_cog_with_ortho};
use crate::http::ogc::{FinalizeOutputSpec, OgcTilesetParams, OutputStyleSpec, PreparedRenderStyle, PreparedStyleSpec, TileRequestParams, apply_point_filters, build_ogc_tileset_json, build_ogc_tilesets_list, build_resolved_style_for_output, build_resolved_tile_request_for_tms, build_stats_options, build_stats_options_with_bands, effective_bbox_max_size, finalize_prepared_render_style, reads_type, resolve_geotiff_nodata, utc_now_rfc3339};
use crate::http::parsing::{apply_info_bounds_crs_with_native, apply_tilejson_overrides, filter_tile_template_query, parse_bbox4, parse_ext_format, parse_point_coord, parse_u32_like, parse_u8_like, parse_wxh_ext, parse_y_scale_ext, percent_decode, project_bounds_to_crs, query_key, resolve_input_bbox, resolve_query_dims, resolve_query_dims_f64, resolve_zoom_range};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{ensure_sources_fresh_for_cache, open_query_urls, open_query_urls_exact, parse_feature_mask_or_null, plain_resp, read_limited_body, resolve_custom_lut, run_feature_collection_stats};
use crate::http::responses::{TileGeoOpts, attach_geo_headers, attach_tile_geo_headers_opts, error_to_http_response, to_http_response, to_http_response_cached};
use crate::http::stac_helpers::resolve_bbox_dst_crs;
use crate::http::wms::handle_cog_wms;
use crate::stats::{PolygonMask, WmtsParams, build_map_html, build_wmts_capabilities, build_wmts_capabilities_multi, compute_f32_band_stats};
use hyper::{Method, Request, StatusCode};
use std::sync::Arc;
use crate::http::query::parse_bool_encoded as parse_bool_param;
use cogzilla_tiler::analytics::{
    CogStacItemOpts, build_cog_stac_item, compute_cog_whole_dem_stats,
    resolve_cog_map_crs_and_bboxes,
};
use cogzilla_tiler::ortho::cog_tms_zoom_range_with_ortho;
use cogzilla_tiler::{
    CogReader, DatasetReader, MultiCogReader, PointOpts, RenderPath, RenderPlan, TilerOutputFormat,
};
use cogzilla_tiler::deps::tms::GeoBox;


fn cog_reader(engine: &TileEngine, cog: &Arc<cogzilla_tiler::deps::io::OpenedCog>) -> CogReader<cogzilla_tiler::deps::io::CogStore> {
    CogReader::from_opened(Arc::clone(&engine.tiler), Arc::clone(cog))
}

/// Normalize `?nodata=` to `None` when it already matches every opened COG's own nodata
/// (including `NaN` on a COG with no declared nodata), keeping downstream fused/passthrough
/// fast paths active.
fn effective_nodata_override(
    cogs: &[Arc<cogzilla_tiler::deps::io::OpenedCog>],
    nodata: Option<f64>,
) -> Option<f64> {
    let nd = nodata?;
    let all_match = !cogs.is_empty()
        && cogs.iter().all(|c| {
            match c.index.nodata_f64.or(c.index.nodata.map(f64::from)) {
                Some(own) => own == nd || (own.is_nan() && nd.is_nan()),
                None => nd.is_nan(),
            }
        });
    if all_match { None } else { Some(nd) }
}

fn cog_bounds(engine: &TileEngine, cog: &Arc<cogzilla_tiler::deps::io::OpenedCog>, ortho: &cogzilla_tiler::OrthoOptions) -> Result<[f64; 4], EngineError> {
    Ok(cog_reader(engine, cog).info_with_ortho(ortho)?.bounds_wgs84)
}

type NativeCrsAndBounds = (cogzilla_tiler::deps::proj::CrsModel, Option<u16>, [f64; 4]);

fn cog_native_crs_and_bounds_opt(
    engine: &TileEngine,
    cog: &cogzilla_tiler::deps::io::OpenedCog,
    ortho: &cogzilla_tiler::OrthoOptions,
) -> Result<Option<NativeCrsAndBounds>, EngineError> {
    if cog.index.full_res().gcp_poly.is_some() {
        return Ok(None);
    }
    Ok(Some(dataset_native_crs_and_bounds_with_ortho(engine, cog, ortho)?))
}

async fn render_cogs_with_plan(
    engine: &TileEngine, cogs: &[Arc<cogzilla_tiler::deps::io::OpenedCog>], geobox: &GeoBox, plan: &RenderPlan,
) -> Result<Bytes, EngineError> {
    let out = if cogs.len() == 1 {
        cog_reader(engine, &cogs[0]).render(geobox, plan).await?
    } else {
        MultiCogReader::new(Arc::clone(&engine.tiler), cogs.to_vec()).render(geobox, plan).await?
    };
    debug_assert_ne!(out.path, RenderPath::Generic);
    Ok(out.bytes)
}

struct PreparedCogRender {
    cogs: Vec<Arc<cogzilla_tiler::deps::io::OpenedCog>>,
    render: PreparedRenderStyle,
    ortho: cogzilla_tiler::ortho::OrthoOptions,
}

struct BboxRenderTarget {
    bbox: [f64; 4],
    crs: cogzilla_tiler::deps::proj::CrsModel,
    w: u32,
    h: u32,
}

impl PreparedCogRender {
    async fn render_bbox(
        &self, engine: &TileEngine, pq: &ParsedQuery, target: BboxRenderTarget, resample: ResampleMode,
    ) -> Result<Bytes, EngineError> {
        let geobox = GeoBox::from_bbox(target.bbox, target.crs, target.w, target.h)?;
        let plan = self.render.to_render_plan(
            pq,
            resample,
            effective_nodata_override(&self.cogs, pq.nodata),
            self.ortho.clone(),
        );
        render_cogs_with_plan(engine, &self.cogs, &geobox, &plan).await
    }
}

async fn prepare_cog_render(
    engine: &TileEngine, pq: &mut ParsedQuery, ext_opt: Option<&str>, auto_fmt: bool,
) -> Result<PreparedCogRender, EngineError> {
    let ortho = pq.ortho_options();
    let cogs = open_query_urls_exact(engine, &pq.urls, pq.nodata, pq.nodata_i64, pq.nodata_u64).await?;
    let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(cogs[0].index.full_res()) };
    let (raw_fmt, ct) = parse_ext_format(ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"), pq.webp_quality, pq.jpeg_quality)?;
    let st = widest_sample_type(&cogs);
    let style = build_resolved_style_for_output(engine, pq, &cogs, &OutputStyleSpec { slot_bands: None, default_bands: db, sample_type: st, fmt: raw_fmt, ct }).await?;
    let render = finalize_prepared_render_style(
        pq,
        &cogs,
        style,
        &PreparedStyleSpec {
            slot_bands: None,
            raw_fmt,
            ct,
            auto_fmt,
            sample_type: st,
            primary_cog: Some(&cogs[0]),
            single_source: true,
        },
    )?;
    Ok(PreparedCogRender { cogs, render, ortho })
}

fn finish_cog_render(
    pq: &ParsedQuery, r: &PreparedCogRender, data: Bytes, spec: FinalizeOutputSpec,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> (Bytes, &'static str) {
    r.render.finalize_output(pq, data, spec, geo_meta)
}

pub(super) async fn handle<B>(
    ctx: RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    mut pq: ParsedQuery,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let RequestCtx { engine, path, raw_query, host, forwarded_prefix, if_none_match } = ctx;
    let engine = Arc::clone(engine);
    let mut geo_meta: Option<([f64; 4], Option<u16>, bool)> = None;
    let cog_array = array_asked(&pq, sub.last());
    let cog_has_typed_retype = matches!(cog_array, Some(ArrayAsked::Typed(..)));
    if (method == Method::GET || method == Method::POST) && sub == ["statistics"] {
        return match handle_cog_statistics(&engine, &method, pq, req, path, raw_query, if_none_match).await {
            Ok(r) => r,
            Err(e) => error_to_http_response(&e),
        };
    }
    let res: Result<(Bytes, &'static str), EngineError> = match (method.clone(), sub) {
        (Method::GET, ["info"]) => handle_cog_info(&engine, &pq, false).await,
        (Method::GET, ["info.geojson"]) => handle_cog_info(&engine, &pq, true).await,
        (Method::GET, ["bounds"]) => async {
            let ortho = pq.ortho_options();
            let cogs = open_query_urls(&engine, &pq.urls, None).await?;
            let bounds = cog_bounds(&engine, &cogs[0], &ortho)?;
            let bounds = match pq.bounds_crs {
                Some((ref dst, dst_epsg)) => {
                    let native = cog_native_crs_and_bounds_opt(&engine, &cogs[0], &ortho)?;
                    let native_ref = native.as_ref().map(|(c, e, b)| (c, *e, *b));
                    project_bounds_to_crs(bounds, native_ref, dst, dst_epsg)?
                }
                None => bounds,
            };
            Ok((Bytes::from(crate::http::geo::bounds_document(bounds, pq.bounds_crs.as_ref()).to_string()), "application/json"))
        }.await,
        (Method::GET, ["validate"]) => async {
            let cogs = open_query_urls(&engine, &pq.urls, None).await?;
            let url = pq.urls.first().map(String::as_str).unwrap_or("");
            Ok((Bytes::from(build_cog_validate(&engine.tiler, &cogs[0], url, pq.strict)?.to_string()), "application/json"))
        }.await,
        (Method::GET, ["tiles"]) => async {
            let ortho = pq.ortho_options();
            let bounds = if !pq.urls.is_empty() {
                crate::engine::tolerate_asset_failure(open_query_urls(&engine, &pq.urls, None).await)?
                    .and_then(|cogs| cog_bounds(&engine, &cogs[0], &ortho).ok())
            } else { None };
            Ok((Bytes::from(build_ogc_tilesets_list(host, forwarded_prefix, "cog", raw_query, bounds).to_string()), "application/json"))
        }.await,
        (Method::GET, ["tiles", tms]) => handle_cog_tileset(&engine, &pq, host, forwarded_prefix, tms, raw_query).await,
        (Method::GET, ["tiles", _, zs, xs, ys]) | (Method::GET, ["tiles", zs, xs, ys]) => {
            let tms = if sub.len() == 5 { sub[1] } else { "WebMercatorQuad" };
            return handle_cog_tile(
                &engine,
                pq,
                &CogTileReq { tms, zs, xs, ys, path, raw_query, if_none_match },
                cog_array,
                cog_has_typed_retype,
            ).await;
        }
        (Method::GET, [_, "tilejson.json"]) | (Method::GET, ["tilejson.json"]) => async {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            let cogs = open_query_urls(&engine, &pq.urls, None).await?;
            let mut json = build_tilejson_with_ortho(&engine.tiler, &cogs[0], host, tms, raw_query, &pq.ortho_options())?;
            apply_tilejson_overrides(&mut json, &pq, host, "cog", tms, raw_query);
            Ok((Bytes::from(json.to_string()), "application/json"))
        }.await,
        (Method::GET, [_, "map.html"]) | (Method::GET, ["map.html"]) | (Method::GET, ["viewer"]) => {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            Ok((Bytes::from(build_map_html(&format!("{forwarded_prefix}/cog/{tms}/tilejson.json?{raw_query}"))), "text/html; charset=utf-8"))
        }
        (Method::GET, ["stac"]) => handle_cog_stac(&engine, &pq, raw_query).await,
        (Method::GET, ["map"]) => handle_cog_map(&engine, &mut pq, cog_has_typed_retype, &mut geo_meta).await,
        (Method::GET, ["wms"]) => return handle_cog_wms(&engine, host, raw_query, &pq, if_none_match).await,
        (Method::GET, [_, "WMTSCapabilities.xml"]) | (Method::GET, ["WMTSCapabilities.xml"]) => {
            handle_cog_wmts(&engine, &pq, host, raw_query, (sub.len() == 2).then_some(sub[0])).await
        }
        (Method::POST, ["points"]) => async {
            analytics::handle_cog_points(&engine, &pq, &read_limited_body(req.into_body()).await?).await
        }.await,
        (Method::POST, ["profile"]) => async {
            analytics::handle_cog_profile(&engine, &pq, raw_query, &read_limited_body(req.into_body()).await?).await
        }.await,
        (Method::GET, ["contours"]) => contours::handle_cog_contours(&engine, &pq).await,
        (Method::GET, ["point", coord]) => handle_cog_point(&engine, &pq, coord).await,
        (Method::GET, [p]) if *p == "preview" || p.starts_with("preview.") => {
            handle_cog_preview(&engine, &mut pq, p.strip_prefix("preview."), None, cog_has_typed_retype, &mut geo_meta).await
        }
        (Method::GET, ["preview", dims_ext]) => match parse_wxh_ext(dims_ext) {
            Ok((w, h, ext_opt)) => handle_cog_preview(&engine, &mut pq, ext_opt, Some((w, h)), cog_has_typed_retype, &mut geo_meta).await,
            Err(e) => Err(EngineError::BadRequest(e.to_string())),
        },
        (Method::GET, ["bbox", bbox_seg]) => match parse_bbox4(bbox_seg) {
            Some((raw_bbox, ext_opt)) => handle_cog_bbox(&engine, &mut pq, raw_bbox, ext_opt, None, cog_has_typed_retype, &mut geo_meta).await,
            None => Err(EngineError::BadRequest("expected /cog/bbox/{minx},{miny},{maxx},{maxy}.{ext}".into())),
        },
        (Method::GET, ["bbox", bbox_seg, dims_ext]) => match (parse_bbox4(bbox_seg), parse_wxh_ext(dims_ext)) {
            (Some((raw_bbox, _)), Ok((w, h, ext_opt))) => handle_cog_bbox(&engine, &mut pq, raw_bbox, ext_opt, Some((w, h)), cog_has_typed_retype, &mut geo_meta).await,
            (None, _) => Err(EngineError::BadRequest("invalid bbox coordinates".into())),
            (_, Err(e)) => Err(EngineError::BadRequest(e.to_string())),
        },
        (Method::POST, [f]) if *f == "feature" || f.starts_with("feature.") => {
            handle_cog_feature(&engine, &mut pq, req, f.strip_prefix("feature."), None, cog_has_typed_retype, &mut geo_meta).await
        }
        (Method::POST, ["feature", dims_ext]) => match parse_wxh_ext(dims_ext) {
            Ok((w, h, ext_opt)) => handle_cog_feature(&engine, &mut pq, req, ext_opt, Some((w, h)), cog_has_typed_retype, &mut geo_meta).await,
            Err(e) => Err(EngineError::BadRequest(e.to_string())),
        },
        (_, ["statistics"]) => Err(EngineError::MethodNotAllowed("GET, POST, HEAD")),
        (_, [f]) if *f == "feature" || f.starts_with("feature.") => Err(EngineError::MethodNotAllowed("POST")),
        (_, ["feature", _]) | (_, ["points"]) | (_, ["profile"]) => Err(EngineError::MethodNotAllowed("POST")),
        (_, ["info"] | ["info.geojson"] | ["bounds"] | ["validate"] | ["stac"] | ["tiles"] | ["tiles", ..] | ["contours"] | ["point", _] | ["preview", ..] | ["bbox", ..] | ["map"] | ["wms"] | ["viewer"] | ["tilejson.json"] | [_, "tilejson.json"] | ["map.html"] | [_, "map.html"] | ["WMTSCapabilities.xml"] | [_, "WMTSCapabilities.xml"]) => {
            Err(EngineError::MethodNotAllowed("GET, HEAD"))
        }
        _ => Err(EngineError::NotFound(path.to_string())),
    };
    let res = match res {
        Ok((data, ct)) => Ok((cog_array_in_its_type(&engine, cog_array, &pq.urls, data).await, ct)),
        Err(e) => Err(e),
    };
    let mut resp = to_http_response(&engine, res, if_none_match);
    if let Some((bbox, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
    }
    resp
}

async fn handle_cog_info(engine: &Arc<TileEngine>, pq: &ParsedQuery, as_geojson: bool) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let mut json = if as_geojson {
        build_cog_info_geojson_with_ortho(&engine.tiler, &cogs[0], &ortho)?
    } else {
        build_cog_info_with_ortho(&engine.tiler, &cogs[0], &ortho)?
    };
    if pq.bounds_crs.is_some() {
        let wgs84 = cog_bounds(engine, &cogs[0], &ortho)?;
        let native = cog_native_crs_and_bounds_opt(engine, &cogs[0], &ortho)?;
        let native_ref = native.as_ref().map(|(c, e, b)| (c, *e, *b));
        let target = if as_geojson { &mut json["properties"] } else { &mut json };
        apply_info_bounds_crs_with_native(target, wgs84, native_ref, pq.bounds_crs.as_ref())?;
    }
    Ok((Bytes::from(json.to_string()), if as_geojson { "application/geo+json" } else { "application/json" }))
}

async fn handle_cog_tileset(
    engine: &Arc<TileEngine>, pq: &ParsedQuery, host: &str, forwarded_prefix: &str, tms: &str, raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let tms_def = cogzilla_tiler::deps::tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let (bounds, minz, maxz) = if !pq.urls.is_empty()
        && let Some(cogs) = crate::engine::tolerate_asset_failure(open_query_urls(engine, &pq.urls, None).await)?
        && let Ok(info) = cog_reader(engine, &cogs[0]).info_with_ortho(&ortho)
        && let Ok((dmin, dmax)) = if tms == "WebMercatorQuad" {
            Ok((info.minzoom, info.maxzoom))
        } else {
            cog_tms_zoom_range_with_ortho(&engine.tiler, &cogs[0], tms, &ortho)
        }
    {
        let (mn, mx) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
        (Some(info.bounds_wgs84), Some(mn), Some(mx))
    } else {
        (None, pq.minzoom, pq.maxzoom)
    };
    Ok((
        Bytes::from(
            build_ogc_tileset_json(&OgcTilesetParams {
                host,
                forwarded_prefix,
                route_prefix: "cog",
                tms_def,
                raw_query,
                bounds,
                minzoom: minz,
                maxzoom: maxz,
            })
            .to_string(),
        ),
        "application/json",
    ))
}

#[derive(Debug, Clone, Copy)]
struct CogTileReq<'a> {
    tms: &'a str,
    zs: &'a str,
    xs: &'a str,
    ys: &'a str,
    path: &'a str,
    raw_query: &'a str,
    if_none_match: Option<&'a str>,
}

async fn handle_cog_tile(
    engine: &Arc<TileEngine>, pq: ParsedQuery, req: &CogTileReq<'_>,
    cog_array: Option<ArrayAsked>, cog_has_typed_retype: bool,
) -> Resp {
    let CogTileReq { tms, zs, xs, ys, path, raw_query, if_none_match } = *req;
    let cache_key = format!("{path}?{raw_query}");
    // When the encoded tile cache is enabled, validate freshness before looking up a warm entry
    // so overwritten/deleted local files and TTL-expired remote sources invalidate cached tiles.
    // When tile caching is disabled (max_bytes == 0), every request renders via `open_query_urls`,
    // which already checks freshness on `open_uri` — skipping `ensure_uris_fresh` avoids a
    // duplicate stat/freshness check per tile request.
    if engine.tile_cache.max_bytes() > 0
        && let Err(e) = ensure_sources_fresh_for_cache(engine, &pq.urls, pq.dem_url.as_deref()).await
    {
        return error_to_http_response(&EngineError::Io(e));
    }
    let parsed_xyz = parse_u8_like(zs).zip(parse_u32_like(xs)).zip(parse_y_scale_ext(ys));
    if let Some(((z, x), (y, sc, Some(ext)))) = parsed_xyz
        && let Some(vfmt) = cogzilla_tiler::vector::VectorTileFormat::from_ext(ext)
    {
        let cached = engine.tile_cache.get_or_render(cache_key, || {
            contours::handle_cog_vector_tile(engine, &pq, tms, TileCoord { z, x, y }, sc, vfmt)
        }).await;
        return to_http_response_cached(engine, cached, if_none_match);
    }
    let geo_opts = TileGeoOpts::from_pq(&pq);
    let array_urls = if cog_array.is_some() { pq.urls.clone() } else { Vec::new() };
    let cached = engine.tile_cache.get_or_render_with_etag(cache_key, || {
        cog_tile_in_its_type(engine, cog_array, &array_urls, async {
            render_cog_raster_tile(engine, pq, tms, parsed_xyz, cog_has_typed_retype).await
        })
    }).await;
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    if let Some(((z, x), (y, sc, _))) = parsed_xyz {
        attach_tile_geo_headers_opts(&mut resp, tms, z, x, y, sc, geo_opts);
    }
    resp
}

type ParsedTileXyz<'a> = ((u8, u32), (u32, Option<u32>, Option<&'a str>));

async fn render_cog_raster_tile(
    engine: &Arc<TileEngine>, mut pq: ParsedQuery, tms: &str,
    parsed_xyz: Option<ParsedTileXyz<'_>>,
    cog_has_typed_retype: bool,
) -> Result<(Bytes, &'static str, Option<String>), EngineError> {
    let cogs = open_query_urls_exact(engine, &pq.urls, pq.nodata, pq.nodata_i64, pq.nodata_u64).await?;
    let Some(((z, x), (y, sc, ext))) = parsed_xyz else {
        return Err(EngineError::BadRequest("invalid z/x/y tile coord".into()));
    };
    let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(cogs[0].index.full_res()) };
    let st = widest_sample_type(&cogs);
    let (mut treq, ct, auto_etag) = build_resolved_tile_request_for_tms(
        engine, &mut pq, &cogs, None,
        &TileRequestParams { tile: TileCoord { z, x, y }, scale_opt: sc, ext_opt: ext, default_bands: db, sample_type: st },
        tms, true,
    ).await?;
    if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
        treq.format = geotiff_render_format(treq.format, ct, &pq, Some(&cogs[0]), &treq.style, st, true);
    }
    let ortho = pq.ortho_options();
    let mut any_intersects = false;
    for c in &cogs {
        if tile_intersects_cog_with_ortho(engine, c, tms, TileCoord { z, x, y }, pq.buffer, treq.tile_size, &ortho)? {
            any_intersects = true;
            break;
        }
    }
    if !any_intersects {
        let b = cog_bounds(engine, &cogs[0], &ortho).unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        return Err(EngineError::NotFound(format!("Tile {tms}/{z}/{x}/{y} is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]", b[0], b[1], b[2], b[3])));
    }

    let auto_fmt = ext.is_none() && pq.format_param.is_none();
    if auto_fmt {
        treq.format = OutputFormat::RawRgba;
    } else if wants_u16_png(treq.format, ct, &pq, Some(&cogs[0]), &treq.style, st) {
        treq.format = cogzilla_tiler::output::select::u16_png_render_format(Some(&cogs[0]), pq.return_mask);
    }
    let custom_lut = resolve_custom_lut(&pq, &cogs[0], &treq.style)?;
    let cf = pq.parse_color_formula()?;
    let tms_def = cogzilla_tiler::deps::tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::BadRequest(format!("unsupported TMS '{tms}'")))?;

    let oob = || EngineError::NotFound(format!("Tile {z}/{x}/{y} is outside {tms} matrix"));
    let (geobox, buffer_px, out_dim, out_bbox) = if pq.buffer.fract() == 0.0 {
        let gb = GeoBox::from_tms_tile(tms_def, z, x, y, Some(treq.tile_size)).map_err(|_| oob())?;
        let buf_px = pq.buffer as u32;
        let (dim, bbox) = if buf_px == 0 {
            (treq.tile_size, gb.bounds())
        } else {
            let p = gb.pad_pixels(buf_px)?;
            (p.width, p.bounds())
        };
        (gb, buf_px, dim, bbox)
    } else {
        let bbox = tms_def.tile_bounds(z, x, y, pq.buffer, treq.tile_size).ok_or_else(oob)?;
        let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
        (GeoBox::from_bbox(bbox, tms_def.crs_model()?, out_dim, out_dim)?.try_with_epsg(tms_def.epsg)?, 0, out_dim, bbox)
    };

    let mut plan = RenderPlan {
        style: treq.style,
        format: if auto_fmt { TilerOutputFormat::Auto } else { TilerOutputFormat::Raster(treq.format) },
        resample: treq.resample,
        unscale: pq.unscale,
        nodata_override: effective_nodata_override(&cogs, pq.nodata),
        return_mask: pq.return_mask,
        buffer_px,
        custom_colormap: custom_lut,
        color_formula: cf,
        ortho,
    };
    if auto_fmt
        && cogs.len() == 1
        && let Some(out) = cog_reader(engine, &cogs[0])
            .try_auto_jpeg_passthrough(&geobox, &plan)
            .await?
    {
        return Ok((out.bytes, out.content_type, auto_etag));
    }
    if auto_fmt {
        plan.format = TilerOutputFormat::Raster(treq.format);
    }
    let data = render_cogs_with_plan(engine, &cogs, &geobox, &plan).await?;
    let geotiff_nodata = resolve_geotiff_nodata(&pq, cogs.first().map(Arc::as_ref));
    let (out_bytes, out_ct) = finalize_image_output_with_nodata(
        data, ct, treq.format, auto_fmt, out_dim, out_dim, out_bbox, tms_def.epsg,
        pq.jpeg_quality, pq.return_mask, geotiff_nodata.as_deref(),
        geotiff_stage_options(&pq, treq.format, ct, cog_has_typed_retype),
    );
    Ok((out_bytes, out_ct, auto_etag))
}

async fn handle_cog_stac(engine: &Arc<TileEngine>, pq: &ParsedQuery, raw_query: &str) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let mut opts = CogStacItemOpts {
        id: None, collection: None, collection_url: None, asset_name: None, asset_href: None,
        asset_media_type: None, asset_roles: Vec::new(), extensions: Vec::new(),
        datetime: String::new(), with_proj: true, with_raster: true, with_eo: true,
    };
    for (k, v) in raw_query.split('&').filter_map(|p| p.split_once('=')) {
        let dec = percent_decode(v);
        match query_key(k).as_ref() {
            "id" if !dec.is_empty() => opts.id = Some(dec),
            "collection" if !dec.is_empty() => opts.collection = Some(dec),
            "collection_url" if !dec.is_empty() => opts.collection_url = Some(dec),
            "asset_name" if !dec.is_empty() => opts.asset_name = Some(dec),
            "asset_href" if !dec.is_empty() => opts.asset_href = Some(dec),
            "asset_media_type" if !dec.is_empty() => opts.asset_media_type = Some(dec),
            "asset_roles" => opts.asset_roles.extend(dec.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from)),
            "extensions" => opts.extensions.extend(dec.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from)),
            "datetime" if !dec.is_empty() => opts.datetime = dec,
            "with_proj" => opts.with_proj = parse_bool_param(v).ok_or_else(|| EngineError::BadRequest(format!("invalid with_proj={dec}: expected boolean")))?,
            "with_raster" => opts.with_raster = parse_bool_param(v).ok_or_else(|| EngineError::BadRequest(format!("invalid with_raster={dec}: expected boolean")))?,
            "with_eo" => opts.with_eo = parse_bool_param(v).ok_or_else(|| EngineError::BadRequest(format!("invalid with_eo={dec}: expected boolean")))?,
            _ => {}
        }
    }
    if opts.datetime.is_empty() {
        opts.datetime = utc_now_rfc3339();
    }
    Ok((Bytes::from(build_cog_stac_item(&engine.tiler, &cogs[0], &ortho, opts).await?.to_string()), "application/geo+json"))
}

async fn handle_cog_map(
    engine: &Arc<TileEngine>, pq: &mut ParsedQuery, cog_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let r = prepare_cog_render(engine, pq, None, false).await?;
    let rpc_active = cogzilla_tiler::ortho::resolve_cog_rpc(&r.cogs[0], &r.ortho)?.is_some();
    let full = r.cogs[0].index.full_res();
    let resolved_raw = pq.bbox_param.map(|raw| resolve_input_bbox(raw, pq.bbox_crs.as_ref().map(|(c, _)| c))).transpose()?;
    let (native_crs, native_epsg, native_bounds) = dataset_native_crs_and_bounds_with_ortho(engine, &r.cogs[0], &r.ortho)?;
    let (dst_crs, dst_epsg, used_native_crs, wgs_bbox, out_bbox) = resolve_cog_map_crs_and_bboxes(
        &engine.tiler, &r.cogs[0], &r.ortho, native_crs, native_epsg, native_bounds,
        pq.dst_crs.clone().or_else(|| pq.bounds_crs.clone()), r.render.ct == GEOTIFF_CONTENT_TYPE, resolved_raw, pq.bbox_crs.as_ref(),
    )?;
    let (out_w, out_h) = if used_native_crs && !rpc_active {
        let px_x = full.pixel_to_crs.a.hypot(full.pixel_to_crs.d).max(1e-12);
        let px_y = full.pixel_to_crs.b.hypot(full.pixel_to_crs.e).max(1e-12);
        let (nat_w_f, nat_h_f) = ((out_bbox[2] - out_bbox[0]).abs() / px_x, (out_bbox[3] - out_bbox[1]).abs() / px_y);
        if pq.width.is_some() || pq.height.is_some() {
            resolve_query_dims_f64(nat_w_f, nat_h_f, pq.width, pq.height)
        } else {
            let (nat_w, nat_h) = (nat_w_f.round().clamp(1.0, 4096.0) as u32, nat_h_f.round().clamp(1.0, 4096.0) as u32);
            let cap = pq.max_size.clamp(1, 4096);
            if nat_w.max(nat_h) <= cap { (nat_w, nat_h) }
            else if nat_w >= nat_h { (cap, ((nat_h as f64 / nat_w as f64) * cap as f64).ceil().clamp(1.0, cap as f64) as u32) }
            else { (((nat_w as f64 / nat_h as f64) * cap as f64).ceil().clamp(1.0, cap as f64) as u32, cap) }
        }
    } else {
        resolve_bbox_query_dims_with_ortho(engine, &r.cogs[0], &BboxDimsQuery { dst_crs: &dst_crs, wgs_bbox, dst_bbox: out_bbox, max_dim: pq.max_size, q_w: pq.width, q_h: pq.height, ortho: &r.ortho })
    };
    let resample = resolve_resample(Some(engine), pq, Some(&r.cogs[0]), dst_epsg.unwrap_or(0));
    let data = r.render_bbox(engine, pq, BboxRenderTarget { bbox: out_bbox, crs: dst_crs, w: out_w, h: out_h }, resample).await?;
    let data = wrap_geotiff_fmt_with_nodata(
        data, r.render.ct, r.render.fmt, out_w, out_h, out_bbox, dst_epsg.unwrap_or(4326),
        pq.return_mask, r.render.geotiff_nodata.as_deref(),
        geotiff_stage_options(pq, r.render.fmt, r.render.ct, cog_has_typed_retype),
    );
    *geo_meta = Some((out_bbox, dst_epsg, false));
    Ok((data, r.render.ct))
}

async fn handle_cog_wmts(
    engine: &Arc<TileEngine>, pq: &ParsedQuery, host: &str, raw_query: &str, explicit_tms: Option<&str>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    if let Some(tms) = explicit_tms && cogzilla_tiler::deps::tms::lookup_tms(tms).is_none() {
        return Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")));
    }
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let bounds = cog_bounds(engine, &cogs[0], &ortho)?;
    let (fmt, scale, tile_q) = (pq.tile_format.as_deref().unwrap_or("png"), pq.tile_scale.unwrap_or(1), filter_tile_template_query(raw_query));
    let wmts_params = WmtsParams {
        host,
        family: "cog",
        title: "Cloud Optimized GeoTIFF",
        bounds,
        tile_format: fmt,
        tile_scale: scale,
        tile_query: &tile_q,
        capabilities_query: raw_query,
        use_epsg: pq.use_epsg,
    };
    let xml = if let Some(tms) = explicit_tms {
        let (dmin, dmax) = cog_tms_zoom_range_with_ortho(&engine.tiler, &cogs[0], tms, &ortho)?;
        let (minz, maxz) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
        build_wmts_capabilities(tms, minz, maxz, &wmts_params)
    } else {
        let entries: Vec<(&str, u8, u8)> = cogzilla_tiler::deps::tms::ALL_TMS.iter().filter_map(|t| {
            cog_tms_zoom_range_with_ortho(&engine.tiler, &cogs[0], t.id, &ortho).ok().map(|(dmin, dmax)| {
                let (z0, z1) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
                (t.id, z0, z1)
            })
        }).collect();
        build_wmts_capabilities_multi(&entries, None, &wmts_params)
    };
    Ok((Bytes::from(xml), "application/xml"))
}

async fn handle_cog_point(engine: &Arc<TileEngine>, pq: &ParsedQuery, coord: &str) -> Result<(Bytes, &'static str), EngineError> {
    let cogs = open_query_urls_exact(engine, &pq.urls, pq.nodata, pq.nodata_i64, pq.nodata_u64).await?;
    let Some((x, y)) = parse_point_coord(coord) else {
        return Err(EngineError::BadRequest("expected /cog/point/{lon},{lat}".into()));
    };
    let json = cog_point_json(engine, pq, cogs, (x, y), pq.coord_crs.as_ref()).await?;
    Ok((Bytes::from(json.to_string()), "application/json"))
}

/// The body of `/cog/point` for the point `(x, y)` of `coord_crs` (longitude and latitude when
/// `None`) in the datasets of the query. WMS `GetFeatureInfo` answers from it too.
pub(super) async fn cog_point_json(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    cogs: Vec<Arc<cogzilla_tiler::deps::io::OpenedCog>>,
    (x, y): (f64, f64),
    coord_crs: Option<&cogzilla_tiler::deps::proj::CrsModel>,
) -> Result<serde_json::Value, EngineError> {
    let (lon, lat) = coord_to_lonlat(x, y, coord_crs)?;
    let opts = PointOpts { unscale: pq.unscale, nodata_override: effective_nodata_override(&cogs, pq.nodata), ortho: pq.ortho_options() };
    let pt = if cogs.len() == 1 {
        cog_reader(engine, &cogs[0]).point(lon, lat, &opts).await?
    } else {
        MultiCogReader::new(Arc::clone(&engine.tiler), cogs).point(lon, lat, &opts).await?
    };
    let mut json = serde_json::json!({
        "coordinates": if coord_crs.is_some() { [x, y] } else { pt.coordinates },
        "values": pt.values,
        "band_names": pt.band_names,
        "band_descriptions": pt.band_names,
    });
    apply_point_filters(&mut json, pq.expr_raw.as_deref(), &pq.bidx)?;
    Ok(json)
}

async fn handle_cog_preview(
    engine: &Arc<TileEngine>, pq: &mut ParsedQuery, ext_opt: Option<&str>, explicit_dims: Option<(u32, u32)>,
    cog_has_typed_retype: bool, geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let r = prepare_cog_render(engine, pq, ext_opt, auto_fmt).await?;
    let grid_cog = target_grid_cog(&r.cogs, &r.render.style);
    let full = grid_cog.index.full_res();
    let is_georef = grid_cog.index.is_georeferenced;
    if !is_georef && pq.dst_crs.is_some() {
        let _ = engine.get_or_build_crs(grid_cog)?;
    }
    let rpc_active = cogzilla_tiler::ortho::resolve_cog_rpc(grid_cog, &r.ortho)?.is_some();
    let (crs_opt, bbox) = if is_georef {
        (Some(engine.get_or_build_crs(grid_cog)?), cog_bounds(engine, grid_cog, &r.ortho)?)
    } else {
        (None, [0.0, 0.0, full.width as f64, full.height as f64])
    };
    let (data, out_bbox, out_w, out_h, out_epsg) = if let Some((ref dst_crs, dst_epsg)) = pq.dst_crs {
        let dst_bbox = reproject_wgs84_bounds(bbox, dst_crs)?;
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            resolve_bbox_query_dims_with_ortho(engine, grid_cog, &BboxDimsQuery { dst_crs, wgs_bbox: bbox, dst_bbox, max_dim: pq.max_size, q_w: pq.width, q_h: pq.height, ortho: &r.ortho })
        });
        let rs = resolve_resample(Some(engine), pq, Some(grid_cog), dst_epsg);
        let d = r.render_bbox(engine, pq, BboxRenderTarget { bbox: dst_bbox, crs: dst_crs.clone(), w: out_w, h: out_h }, rs).await?;
        (d, dst_bbox, out_w, out_h, dst_epsg)
    } else {
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            let scale = (pq.max_size as f64) / (full.width.max(full.height) as f64);
            resolve_query_dims(((full.width as f64 * scale.min(1.0)).ceil() as u32).max(1), ((full.height as f64 * scale.min(1.0)).ceil() as u32).max(1), pq.width, pq.height)
        });
        let (nat_epsg, nat_bbox) = cog_native_epsg_and_bounds(grid_cog);
        let north_up = full.pixel_to_crs.is_axis_aligned() && full.pixel_to_crs.a > 0.0 && full.pixel_to_crs.e < 0.0;
        if !is_georef {
            if r.render.ct == GEOTIFF_CONTENT_TYPE {
                return Err(EngineError::BadRequest("GeoTIFF output requires a georeferenced dataset; use .png, .jpg, .webp, or .npy".into()));
            }
            let d = cogzilla_tiler::bbox::render_native_preview_style(&engine.tiler, &r.cogs, bbox, out_w, out_h, &r.render.style, pq.resample, r.render.fmt, effective_nodata_override(&r.cogs, pq.nodata), r.render.custom_lut.as_ref(), r.render.cf.as_ref(), pq.return_mask, pq.unscale).await?;
            (d, bbox, out_w, out_h, 4326)
        } else if (r.render.ct == GEOTIFF_CONTENT_TYPE && (nat_epsg.is_none() || rpc_active)) || (rpc_active && r.ortho.is_explicitly_requested()) {
            let rs = resolve_resample(Some(engine), pq, Some(grid_cog), 4326);
            let d = r.render_bbox(engine, pq, BboxRenderTarget { bbox, crs: cogzilla_tiler::deps::proj::CrsModel::Geographic, w: out_w, h: out_h }, rs).await?;
            (d, bbox, out_w, out_h, 4326)
        } else if r.render.ct == GEOTIFF_CONTENT_TYPE && !north_up {
            let crs = crs_opt.ok_or_else(|| {
                EngineError::Io(cogzilla_tiler::deps::io::IoError::Fs(std::io::Error::other(
                    "expected CRS for georeferenced GeoTIFF render",
                )))
            })?;
            let d = r.render_bbox(engine, pq, BboxRenderTarget { bbox: nat_bbox, crs, w: out_w, h: out_h }, pq.resample).await?;
            (d, nat_bbox, out_w, out_h, nat_epsg.unwrap_or(4326))
        } else {
            let mut preview_style = r.render.style.clone();
            if pq.unscale && !preview_style.needs_source_unscale(r.render.fmt) {
                apply_unscale_cogs(&mut preview_style, &r.cogs, None);
            }
            let d = cogzilla_tiler::bbox::render_native_preview_style(&engine.tiler, &r.cogs, bbox, out_w, out_h, &preview_style, pq.resample, r.render.fmt, effective_nodata_override(&r.cogs, pq.nodata), r.render.custom_lut.as_ref(), r.render.cf.as_ref(), pq.return_mask, pq.unscale).await?;
            (d, nat_bbox, out_w, out_h, nat_epsg.unwrap_or(4326))
        }
    };
    Ok(finish_cog_render(pq, &r, data, FinalizeOutputSpec { out_w, out_h, out_bbox, out_epsg, has_typed_retype: cog_has_typed_retype, set_geo_meta: is_georef }, geo_meta))
}

async fn handle_cog_bbox(
    engine: &Arc<TileEngine>, pq: &mut ParsedQuery, raw_bbox: [f64; 4], ext_opt: Option<&str>,
    explicit_dims: Option<(u32, u32)>, cog_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let r = prepare_cog_render(engine, pq, ext_opt, auto_fmt).await?;
    let grid_cog = target_grid_cog(&r.cogs, &r.render.style);
    let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
    let bbox_max = effective_bbox_max_size(pq);
    let target_dst = resolve_bbox_dst_crs(pq).filter(|(_, e)| *e != 4326 && *e != 3857).or_else(|| pq.dst_crs.clone());

    let (dst_crs, out_bbox, epsg) = if let Some((dst_crs, dst_epsg)) = target_dst {
        let dst_bbox = if pq.coord_crs_epsg == Some(dst_epsg) { bbox } else { reproject_wgs84_bounds(wgs_bbox, &dst_crs)? };
        (dst_crs, dst_bbox, dst_epsg)
    } else if pq.coord_crs_3857 {
        (cogzilla_tiler::deps::proj::CrsModel::Epsg3857, bbox, 3857u16)
    } else {
        (cogzilla_tiler::deps::proj::CrsModel::Geographic, wgs_bbox, 4326u16)
    };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        resolve_bbox_query_dims_with_ortho(engine, grid_cog, &BboxDimsQuery { dst_crs: &dst_crs, wgs_bbox, dst_bbox: out_bbox, max_dim: bbox_max, q_w: pq.width, q_h: pq.height, ortho: &r.ortho })
    });
    let rs = resolve_resample(Some(engine), pq, Some(grid_cog), epsg);
    let data = r.render_bbox(engine, pq, BboxRenderTarget { bbox: out_bbox, crs: dst_crs, w: out_w, h: out_h }, rs).await?;
    Ok(finish_cog_render(pq, &r, data, FinalizeOutputSpec { out_w, out_h, out_bbox, out_epsg: epsg, has_typed_retype: cog_has_typed_retype, set_geo_meta: true }, geo_meta))
}

async fn handle_cog_feature<B>(
    engine: &Arc<TileEngine>, pq: &mut ParsedQuery, req: Request<B>, ext_opt: Option<&str>,
    explicit_dims: Option<(u32, u32)>, cog_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let body_bytes = read_limited_body(req.into_body()).await?;
    let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let r = prepare_cog_render(engine, pq, ext_opt, auto_fmt).await?;
    let grid_cog = target_grid_cog(&r.cogs, &r.render.style);
    let eff_dst = resolve_bbox_dst_crs(pq);
    let (dst_crs, out_bbox, out_epsg) = if let Some((dst_crs, dst_epsg)) = eff_dst {
        let dst_bbox = if pq.coord_crs_epsg == Some(dst_epsg) { mask.raw_bbox }
            else if let Some(b) = mask.bbox_in_crs(&dst_crs) { b }
            else { reproject_wgs84_bounds(bbox, &dst_crs)? };
        (dst_crs, dst_bbox, dst_epsg)
    } else {
        (cogzilla_tiler::deps::proj::CrsModel::Geographic, bbox, 4326u16)
    };
    let resample = resolve_resample(Some(engine), pq, Some(grid_cog), out_epsg);
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        resolve_bbox_query_dims_with_ortho(engine, grid_cog, &BboxDimsQuery { dst_crs: &dst_crs, wgs_bbox: bbox, dst_bbox: out_bbox, max_dim: effective_bbox_max_size(pq), q_w: pq.width, q_h: pq.height, ortho: &r.ortho })
    });
    let eff_nodata = effective_nodata_override(&r.cogs, pq.nodata);
    let data = if pq.shape_mask {
        let mut mask_style = r.render.style.clone();
        if pq.unscale && !mask_style.needs_source_unscale(r.render.fmt) {
            apply_unscale_cogs(&mut mask_style, &r.cogs, None);
        }
        cogzilla_tiler::bbox::render_crs_bbox_style_with_ortho(&engine.tiler, &r.cogs, out_bbox, &dst_crs, out_w, out_h, Some(&mask), &mask_style, resample, r.render.fmt, eff_nodata, r.render.custom_lut.as_ref(), r.render.cf.as_ref(), pq.return_mask, pq.unscale, &r.ortho).await?
    } else {
        r.render_bbox(engine, pq, BboxRenderTarget { bbox: out_bbox, crs: dst_crs, w: out_w, h: out_h }, resample).await?
    };
    Ok(finish_cog_render(pq, &r, data, FinalizeOutputSpec { out_w, out_h, out_bbox, out_epsg, has_typed_retype: cog_has_typed_retype, set_geo_meta: true }, geo_meta))
}

fn build_dem_bands(pq: &ParsedQuery, cogs: &[Arc<cogzilla_tiler::deps::io::OpenedCog>]) -> Result<BandRequest, EngineError> {
    let full = cogs[0].index.full_res();
    let mut style = build_render_style(pq, data_band_count(full), full.sample_type)?;
    if pq.unscale {
        apply_unscale_cogs(&mut style, cogs, None);
    }
    build_band_request_from_style(&style)
}

async fn compute_whole_cog_statistics_json(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let cogs = open_query_urls_exact(engine, &pq.urls, pq.nodata, pq.nodata_i64, pq.nodata_u64).await?;
    let full = cogs[0].index.full_res();
    let db = data_band_count(full);
    let dem_def = pq.algorithm.as_deref().and_then(cogzilla_tiler::algorithms::lookup_algorithm);
    if let Some(def) = dem_def && def.is_visual_only() {
        return Err(EngineError::BadRequest(format!(
            "algorithm '{}' produces visual colorized RGB and is not supported on /statistics",
            def.name
        )));
    }
    let is_dem_alg = dem_def.is_some_and(|d| {
        matches!(d.kind, cogzilla_tiler::algorithms::AlgorithmKind::Dem | cogzilla_tiler::algorithms::AlgorithmKind::Windowed)
            || matches!(d.id, cogzilla_tiler::algorithms::AlgorithmId::LuptonRgb | cogzilla_tiler::algorithms::AlgorithmId::Pansharpen)
    });
    let ortho = pq.ortho_options();
    let json = if is_dem_alg {
        let bbox = cog_bounds(engine, &cogs[0], &ortho)?;
        let scale = (pq.max_size as f64) / (full.width.max(full.height) as f64);
        let (out_w, out_h) = resolve_query_dims(
            ((full.width as f64 * scale.min(1.0)).ceil() as u32).max(1),
            ((full.height as f64 * scale.min(1.0)).ceil() as u32).max(1),
            pq.width,
            pq.height,
        );
        let bands = build_dem_bands(pq, &cogs)?;
        let stats_opts = build_stats_options(pq, false)?;
        compute_cog_whole_dem_stats(
            &engine.tiler,
            &cogs,
            bbox,
            out_w,
            out_h,
            &bands,
            pq.resample,
            effective_nodata_override(&cogs, pq.nodata),
            pq.unscale,
            pq.algorithm.as_deref().unwrap_or("algorithm"),
            &stats_opts,
            &ortho,
        )
        .await?
    } else {
        let stats_opts = build_stats_options_with_bands(pq, true, db, Some(reads_type(&cogs)))?;
        compute_statistics_with_options_and_ortho(
            &engine.tiler,
            &cogs[0],
            pq.max_size,
            None,
            pq.unscale,
            effective_nodata_override(&cogs, pq.nodata),
            &stats_opts,
            &ortho,
        )
        .await?
    };
    Ok((Bytes::from(json.to_string()), "application/json"))
}

async fn handle_cog_statistics<B>(
    engine: &Arc<TileEngine>, method: &Method, pq: ParsedQuery, req: Request<B>,
    path: &str, raw_query: &str, if_none_match: Option<&str>,
) -> Result<Resp, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let accept_hdr = req.headers().get(hyper::header::ACCEPT).and_then(|v| v.to_str().ok()).map(str::to_string);
    let ndjson = super::statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST { read_limited_body(req.into_body()).await? } else { Bytes::new() };
    super::statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    // Whole-dataset GET /cog/statistics: route through singleflight + generation-keyed cache
    // with ETag opt-in, while keeping POST bodies, zones_url, streamed NDJSON, and errors uncached.
    if *method == Method::GET && pq.zones_url.is_none() {
        ensure_sources_fresh_for_cache(engine, &pq.urls, pq.dem_url.as_deref())
            .await
            .map_err(EngineError::Io)?;
        let generation = engine.store.invalidation_epoch.load(std::sync::atomic::Ordering::Acquire);
        let cache_key = format!("GET:{path}?{raw_query}#repr=application/json#gen={generation}");
        let cached = engine
            .tile_cache
            .get_or_render_with_forced_etag(cache_key, || compute_whole_cog_statistics_json(engine, &pq))
            .await;
        return Ok(to_http_response_cached(engine, cached, if_none_match));
    }

    if body_bytes.is_empty() && pq.zones_url.is_none() {
        let (bytes, ct) = compute_whole_cog_statistics_json(engine, &pq).await?;
        return Ok(plain_resp(StatusCode::OK, bytes, ct));
    }

    let cogs = open_query_urls_exact(engine, &pq.urls, pq.nodata, pq.nodata_i64, pq.nodata_u64).await?;
    let full = cogs[0].index.full_res();
    let db = data_band_count(full);
    let dem_def = pq.algorithm.as_deref().and_then(cogzilla_tiler::algorithms::lookup_algorithm);
    if let Some(def) = dem_def && def.is_visual_only() {
        return Err(EngineError::BadRequest(format!("algorithm '{}' produces visual colorized RGB and is not supported on /statistics", def.name)));
    }
    let is_dem_alg = dem_def.is_some_and(|d| {
        matches!(d.kind, cogzilla_tiler::algorithms::AlgorithmKind::Dem | cogzilla_tiler::algorithms::AlgorithmKind::Windowed)
            || matches!(d.id, cogzilla_tiler::algorithms::AlgorithmId::LuptonRgb | cogzilla_tiler::algorithms::AlgorithmId::Pansharpen)
    });
    let ortho = pq.ortho_options();

    if let Some(zones_url) = pq.zones_url.as_deref() {
        let stats_opts = if is_dem_alg { build_stats_options(&pq, false)? } else { build_stats_options_with_bands(&pq, true, db, Some(reads_type(&cogs)))? };
        let ds_bounds = cog_bounds(engine, &cogs[0], &ortho).ok();
        let (eng_c, cogs_c, pq_c, ortho_c) = (Arc::clone(engine), cogs.clone(), Arc::new(pq.clone()), ortho.clone());
        return super::statistics::execute_zones_statistics(
            engine,
            &super::statistics::ZonesStatsRequest {
                zones_url,
                id_field: pq.id_field.as_deref(),
                columns: pq.columns.as_deref(),
                return_geometry: pq.return_geometry,
                explicit_coord_crs: pq.coord_crs.as_ref(),
                dataset_wgs84_bounds: ds_bounds,
                bbox_param: pq.bbox_param,
                bbox_crs: pq.bbox_crs.as_ref().map(|(c, _)| c),
                ndjson,
            },
            move |mask, bbox| {
                let (eng, cogs_i, opts_i, pq_i, ortho_i) = (Arc::clone(&eng_c), cogs_c.clone(), stats_opts.clone(), Arc::clone(&pq_c), ortho_c.clone());
                async move {
                    if is_dem_alg {
                        let alg_name = pq_i.algorithm.as_deref().unwrap_or("algorithm");
                        if mask.is_empty() {
                            return Ok((serde_json::json!({ "b1": compute_f32_band_stats(&[], alg_name, &opts_i) }), Vec::new()));
                        }
                        let (def_w, def_h) = aspect_preserving_dims(bbox, pq_i.max_size);
                        let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq_i.width, pq_i.height);
                        let bands = build_dem_bands(&pq_i, &cogs_i)?;
                        let stat = render_wgs84_bbox_stats_with_ortho(&eng.tiler, &cogs_i, bbox, out_w, out_h, Some(&mask), &bands, pq_i.resample, effective_nodata_override(&cogs_i, pq_i.nodata), pq_i.unscale, alg_name, &opts_i, &ortho_i).await?;
                        return Ok((serde_json::json!({ "b1": stat }), Vec::new()));
                    }
                    let stats = compute_statistics_with_options_and_ortho(&eng.tiler, &cogs_i[0], pq_i.max_size, Some(&mask), pq_i.unscale, effective_nodata_override(&cogs_i, pq_i.nodata), &opts_i, &ortho_i).await?;
                    Ok((stats, Vec::new()))
                }
            },
        ).await;
    }

    let stats_opts = build_stats_options_with_bands(&pq, true, db, Some(reads_type(&cogs)))?;
    let mut geojson = super::request_helpers::parse_bounded_geojson(&body_bytes)?;
    if geojson.get("type").and_then(|v| v.as_str()) == Some("FeatureCollection") {
        let fc_crs = match pq.coord_crs.as_ref() { Some(c) => Some(c.clone()), None => crate::stats::extract_geojson_crs(&geojson)? };
        let (eng_c, cog_c, opts_c, ortho_c) = (Arc::clone(engine), cogs[0].clone(), stats_opts.clone(), ortho.clone());
        let (max_size, unscale, nodata) = (pq.max_size, pq.unscale, effective_nodata_override(&cogs, pq.nodata));
        run_feature_collection_stats(&mut geojson, fc_crs.as_ref(), move |mask, _| {
            let (eng_c, cog_c, opts_c, ortho_c) = (Arc::clone(&eng_c), cog_c.clone(), opts_c.clone(), ortho_c.clone());
            async move {
                Ok((compute_statistics_with_options_and_ortho(&eng_c.tiler, &cog_c, max_size, Some(&mask), unscale, nodata, &opts_c, &ortho_c).await?, ()))
            }
        }).await?;
        Ok(super::statistics::format_statistics_response(geojson, pq.return_geometry, ndjson, None))
    } else {
        let (mask, _) = parse_feature_mask_or_null(&geojson, pq.coord_crs.as_ref())?;
        let stats = compute_statistics_with_options_and_ortho(&engine.tiler, &cogs[0], pq.max_size, Some(&mask), pq.unscale, effective_nodata_override(&cogs, pq.nodata), &stats_opts, &ortho).await?;
        let feat = if geojson.get("type").and_then(|v| v.as_str()) == Some("Feature") {
            if let Some(props) = geojson.get_mut("properties").and_then(|v| v.as_object_mut()) {
                props.insert("statistics".into(), stats);
            } else if let Some(obj) = geojson.as_object_mut() {
                obj.insert("properties".into(), serde_json::json!({ "statistics": stats }));
            }
            geojson
        } else {
            serde_json::json!({ "type": "Feature", "geometry": geojson, "properties": { "statistics": stats } })
        };
        Ok(super::statistics::format_statistics_response(feat, pq.return_geometry, ndjson, None))
    }
}

#[cfg(test)]
mod bounds_crs_tests {
    use std::sync::Arc;

    use bytes::Bytes;
    use cogzilla_tiler::deps::proj::CrsModel;
    use cogzilla_tiler::deps::raster::SampleType;
    use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
    use http_body_util::{BodyExt, Full};
    use hyper::{Method, Request, StatusCode};

    use crate::engine::TileEngine;
    use crate::http::handle_request;

    async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> serde_json::Value {
        let req = Request::builder()
            .method(Method::GET)
            .uri(uri)
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = handle_request(Arc::clone(engine), req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "GET {uri} failed");
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    fn json_bounds(v: &serde_json::Value) -> [f64; 4] {
        let arr = v.as_array().expect("bounds array");
        assert_eq!(arr.len(), 4);
        [
            arr[0].as_f64().unwrap(),
            arr[1].as_f64().unwrap(),
            arr[2].as_f64().unwrap(),
            arr[3].as_f64().unwrap(),
        ]
    }

    #[tokio::test]
    async fn cog_bounds_and_info_return_exact_native_bounds_for_native_crs() {
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        let pid = std::process::id();

        let cases: &[(u16, [f64; 4], u16)] = &[
            (3035, [4_000_000.0, 2_800_000.0, 4_100_000.0, 2_900_000.0], 3857),
            (2193, [1_700_000.0, 5_400_000.0, 1_800_000.0, 5_500_000.0], 3857),
            (26711, [400_000.0, 3_700_000.0, 500_000.0, 3_800_000.0], 3857),
        ];

        for &(epsg, native_bounds, other_epsg) in cases {
            let tmp = std::env::temp_dir().join(format!("cogzilla_issue1272_{epsg}_{pid}.tif"));
            let tif = write_geotiff_typed_f64(
                &[1.0f64; 16],
                1,
                SampleType::Uint8,
                GeoTiffGridSpec::uncompressed(4, 4, native_bounds, epsg, false),
            );
            std::fs::write(&tmp, tif.as_ref()).unwrap();
            let url = tmp.to_string_lossy();

            // 1. /cog/bounds?crs=EPSG:{epsg} returns exact native bounds (0.0 excess).
            let b_native = get_json(&engine, &format!("/cog/bounds?url={url}&crs=EPSG:{epsg}")).await;
            assert_eq!(
                json_bounds(&b_native["bounds"]),
                native_bounds,
                "/cog/bounds?crs=EPSG:{epsg} must return exact native bounds"
            );

            // 2. /cog/info?crs=EPSG:{epsg} returns exact native bounds and CRS URI.
            let info_native = get_json(&engine, &format!("/cog/info?url={url}&crs=EPSG:{epsg}")).await;
            assert_eq!(
                json_bounds(&info_native["bounds"]),
                native_bounds,
                "/cog/info?crs=EPSG:{epsg} must return exact native bounds"
            );
            assert_eq!(
                info_native["crs"],
                serde_json::json!(format!("http://www.opengis.net/def/crs/EPSG/0/{epsg}"))
            );

            // 3. /cog/info.geojson?crs=EPSG:{epsg} returns exact native bounds in properties.
            let gj_native =
                get_json(&engine, &format!("/cog/info.geojson?url={url}&crs=EPSG:{epsg}")).await;
            assert_eq!(
                json_bounds(&gj_native["properties"]["bounds"]),
                native_bounds,
                "/cog/info.geojson?crs=EPSG:{epsg} must return exact native bounds"
            );
            assert_eq!(
                gj_native["properties"]["crs"],
                serde_json::json!(format!("http://www.opengis.net/def/crs/EPSG/0/{epsg}"))
            );

            // 4. /cog/bounds?crs=EPSG:{other_epsg} transforms native footprint directly.
            let b_other =
                get_json(&engine, &format!("/cog/bounds?url={url}&crs=EPSG:{other_epsg}")).await;
            let native_crs = CrsModel::from_epsg(epsg).unwrap();
            let other_crs = CrsModel::from_epsg(other_epsg).unwrap();
            assert_eq!(
                json_bounds(&b_other["bounds"]),
                native_crs.transform_bbox(&other_crs, native_bounds).unwrap(),
                "/cog/bounds?crs=EPSG:{other_epsg} for EPSG:{epsg} must match direct transform_bbox"
            );

            // 5. /cog/bounds?crs=EPSG:4326 matches default /cog/bounds (WGS84).
            let b_default = get_json(&engine, &format!("/cog/bounds?url={url}")).await;
            let b_wgs84 = get_json(&engine, &format!("/cog/bounds?url={url}&crs=EPSG:4326")).await;
            assert_eq!(json_bounds(&b_wgs84["bounds"]), json_bounds(&b_default["bounds"]));

            let _ = std::fs::remove_file(&tmp);
        }
    }
}

#[cfg(test)]
mod cog_unit_tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use cogzilla_tiler::deps::raster::SampleType;
    use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
    use http_body_util::{BodyExt, Full};

    use crate::http::handle_request;

    static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

    struct TempTif {
        path: PathBuf,
    }

    impl TempTif {
        fn create_wgs84(bounds: [f64; 4], values: &[f64], w: u32, h: u32) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("cogzilla_cog_unit_{}_{id}.tif", std::process::id()));
            let tif = write_geotiff_typed_f64(
                values,
                1,
                SampleType::Uint8,
                GeoTiffGridSpec::uncompressed(w, h, bounds, 4326, false),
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

    async fn send_req(
        engine: &Arc<TileEngine>,
        method: Method,
        uri: &str,
        body: &[u8],
        headers: &[(&str, &str)],
    ) -> (StatusCode, hyper::HeaderMap, Bytes) {
        let mut builder = Request::builder().method(method).uri(uri);
        for &(k, v) in headers {
            builder = builder.header(k, v);
        }
        let req = builder.body(Full::new(Bytes::copy_from_slice(body))).unwrap();
        let resp = handle_request(Arc::clone(engine), req).await.unwrap();
        let status = resp.status();
        let hdrs = resp.headers().clone();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, hdrs, bytes)
    }

    #[tokio::test]
    async fn effective_nodata_override_handles_empty_none_nan_and_mismatch() {
        assert_eq!(effective_nodata_override(&[], None), None);
        assert_eq!(effective_nodata_override(&[], Some(0.0)), Some(0.0));

        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[10.0; 16], 4, 4);
        let cogs = open_query_urls(&engine, &[tif.url()], None).await.unwrap();

        // COG without declared nodata: NaN matches (normalized to None), finite value kept.
        assert_eq!(effective_nodata_override(&cogs, None), None);
        assert_eq!(effective_nodata_override(&cogs, Some(f64::NAN)), None);
        assert_eq!(effective_nodata_override(&cogs, Some(0.0)), Some(0.0));
        assert_eq!(effective_nodata_override(&cogs, Some(-9999.0)), Some(-9999.0));
    }

    #[tokio::test]
    async fn cog_method_not_allowed_returns_405_with_allow_headers() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

        // /cog/statistics allows GET, POST, HEAD.
        let (status, hdrs, _) = send_req(&engine, Method::PUT, "/cog/statistics", b"", &[]).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(hdrs.get(hyper::header::ALLOW).and_then(|v| v.to_str().ok()), Some("GET, POST, HEAD"));

        // POST-only endpoints reject GET with Allow: POST.
        for uri in ["/cog/feature", "/cog/feature.png", "/cog/feature/8x8.png", "/cog/points", "/cog/profile"] {
            let (status, hdrs, _) = send_req(&engine, Method::GET, uri, b"", &[]).await;
            assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "GET {uri} should be 405");
            assert_eq!(hdrs.get(hyper::header::ALLOW).and_then(|v| v.to_str().ok()), Some("POST"));
        }

        // GET/HEAD-only endpoints reject POST with Allow: GET, HEAD.
        for uri in [
            "/cog/info", "/cog/info.geojson", "/cog/bounds", "/cog/validate", "/cog/stac",
            "/cog/tiles", "/cog/tiles/WebMercatorQuad", "/cog/tiles/0/0/0.png", "/cog/contours",
            "/cog/point/0,0", "/cog/preview", "/cog/bbox/0,0,1,1.png", "/cog/map", "/cog/wms",
            "/cog/viewer", "/cog/tilejson.json", "/cog/WebMercatorQuad/tilejson.json",
            "/cog/map.html", "/cog/WebMercatorQuad/map.html",
            "/cog/WMTSCapabilities.xml", "/cog/WebMercatorQuad/WMTSCapabilities.xml",
        ] {
            let (status, hdrs, _) = send_req(&engine, Method::POST, uri, b"", &[]).await;
            assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "POST {uri} should be 405");
            assert_eq!(hdrs.get(hyper::header::ALLOW).and_then(|v| v.to_str().ok()), Some("GET, HEAD"));
        }
    }

    #[tokio::test]
    async fn cog_unknown_routes_and_tms_return_expected_errors() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

        // Unknown sub-route returns 404 Not Found.
        let (status, _, _) = send_req(&engine, Method::GET, "/cog/nonexistent", b"", &[]).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // Unknown TileMatrixSet returns 422 (via dispatch TMS validation) and NotFound from direct handlers.
        for uri in [
            "/cog/tiles/NoSuchTMS?url=dummy.tif",
            "/cog/NoSuchTMS/WMTSCapabilities.xml?url=dummy.tif",
        ] {
            let (status, _, _) = send_req(&engine, Method::GET, uri, b"", &[]).await;
            assert!(
                matches!(status, StatusCode::NOT_FOUND | StatusCode::UNPROCESSABLE_ENTITY),
                "GET {uri} expected 404 or 422, got {status}"
            );
        }

        let pq = crate::http::query::parse_query(Some("url=dummy.tif"));
        assert!(matches!(
            handle_cog_tileset(&engine, &pq, "localhost", "", "NoSuchTMS", "url=dummy.tif").await,
            Err(EngineError::NotFound(_))
        ));
        assert!(matches!(
            handle_cog_wmts(&engine, &pq, "localhost", "url=dummy.tif", Some("NoSuchTMS")).await,
            Err(EngineError::NotFound(_))
        ));
    }

    #[tokio::test]
    async fn cog_request_validation_errors_return_400() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[42.0; 16], 4, 4);
        let url = tif.url();

        for (method, uri, body) in [
            (Method::GET, format!("/cog/preview/bad_dims?url={url}"), &b""[..]),
            (Method::GET, format!("/cog/bbox/not_a_bbox?url={url}"), &b""[..]),
            (Method::GET, format!("/cog/bbox/not_a_bbox/8x8.png?url={url}"), &b""[..]),
            (Method::GET, format!("/cog/bbox/0,0,1,1/bad_dims?url={url}"), &b""[..]),
            (Method::POST, format!("/cog/feature/bad_dims?url={url}"), &b"{}"[..]),
            (Method::POST, format!("/cog/feature.png?url={url}"), &b"not-json"[..]),
            (Method::GET, format!("/cog/point/not_a_coord?url={url}"), &b""[..]),
            (Method::GET, format!("/cog/tiles/WebMercatorQuad/notz/0/0.png?url={url}"), &b""[..]),
            (Method::GET, format!("/cog/stac?url={url}&with_proj=maybe"), &b""[..]),
            (Method::GET, format!("/cog/stac?url={url}&with_raster=nope"), &b""[..]),
            (Method::GET, format!("/cog/stac?url={url}&with_eo=2"), &b""[..]),
            (Method::GET, format!("/cog/statistics?url={url}&algorithm=shaded_relief"), &b""[..]),
            (Method::POST, format!("/cog/statistics?url={url}&zones_url=zones.fgb"), &b"{}"[..]),
        ] {
            let (status, _, _) = send_req(&engine, method.clone(), &uri, body, &[]).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{method} {uri} should return 400");
        }
    }

    #[tokio::test]
    async fn cog_html_tilesets_validate_tilejson_and_wmts_endpoints() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[100.0; 16], 4, 4);
        let url = tif.url();

        for uri in ["/cog/map.html?url=test", "/cog/WebMercatorQuad/map.html?url=test", "/cog/viewer?url=test"] {
            let (status, hdrs, body) = send_req(&engine, Method::GET, uri, b"", &[]).await;
            assert_eq!(status, StatusCode::OK, "GET {uri}");
            assert_eq!(hdrs.get(hyper::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()), Some("text/html; charset=utf-8"));
            let html = std::str::from_utf8(&body).unwrap();
            assert!(html.contains("/cog/WebMercatorQuad/tilejson.json?url=test"), "HTML missing tilejson URL for {uri}");
        }

        // /cog/tiles without url and with url
        for uri in ["/cog/tiles".to_string(), format!("/cog/tiles?url={url}")] {
            let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
            assert_eq!(status, StatusCode::OK);
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert!(json["tilesets"].as_array().is_some_and(|a| !a.is_empty()));
        }

        // /cog/tiles/WebMercatorQuad with zoom overrides
        let (status, _, body) = send_req(
            &engine,
            Method::GET,
            &format!("/cog/tiles/WebMercatorQuad?url={url}&minzoom=2&maxzoom=6"),
            b"",
            &[],
        ).await;
        assert_eq!(status, StatusCode::OK);
        let ts: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(ts["tileMatrixSetLimits"].is_array());

        // /cog/validate
        let (status, _, body) = send_req(&engine, Method::GET, &format!("/cog/validate?url={url}"), b"", &[]).await;
        assert_eq!(status, StatusCode::OK);
        let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(val.is_object());

        // /cog/tilejson.json & /cog/WebMercatorQuad/tilejson.json
        for uri in [format!("/cog/tilejson.json?url={url}"), format!("/cog/WebMercatorQuad/tilejson.json?url={url}")] {
            let (status, _, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
            assert_eq!(status, StatusCode::OK);
            let tj: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(tj["tilejson"], "3.0.0");
            assert!(tj["tiles"].as_array().is_some_and(|a| !a.is_empty()));
            assert_eq!(tj["bounds"].as_array().map(Vec::len), Some(4));
        }

        // WMTSCapabilities.xml (both multi-TMS root and explicit TMS)
        for uri in [format!("/cog/WMTSCapabilities.xml?url={url}"), format!("/cog/WebMercatorQuad/WMTSCapabilities.xml?url={url}")] {
            let (status, hdrs, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(hdrs.get(hyper::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()), Some("application/xml"));
            let xml = std::str::from_utf8(&body).unwrap();
            assert!(xml.contains("Capabilities") && xml.contains("WebMercatorQuad"));
        }
    }

    #[tokio::test]
    async fn cog_stac_item_applies_query_overrides_and_returns_geojson() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[55.0; 16], 4, 4);
        let uri = format!(
            "/cog/stac?url={}&id=item-42&collection=col-1&asset_name=band&asset_roles=data,visual&extensions=https://example.com/ext&datetime=2025-05-01T00:00:00Z&with_proj=false&with_raster=false&with_eo=false",
            tif.url()
        );
        let (status, hdrs, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(hdrs.get(hyper::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()), Some("application/geo+json"));
        let stac: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(stac["type"], "Feature");
        assert_eq!(stac["id"], "item-42");
        assert_eq!(stac["collection"], "col-1");
        assert_eq!(stac["properties"]["datetime"], "2025-05-01T00:00:00Z");
        assert_eq!(stac["assets"]["band"]["roles"], serde_json::json!(["data", "visual"]));
        assert!(stac["stac_extensions"].as_array().unwrap().iter().any(|v| v == "https://example.com/ext"));
    }

    #[tokio::test]
    async fn cog_point_and_statistics_support_etag_and_geojson_bodies() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[42.0; 16], 4, 4);
        let url = tif.url();

        // /cog/point/0,0
        let (status, _, body) = send_req(&engine, Method::GET, &format!("/cog/point/0,0?url={url}"), b"", &[]).await;
        assert_eq!(status, StatusCode::OK);
        let pt: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt["coordinates"], serde_json::json!([0.0, 0.0]));
        assert_eq!(pt["values"], serde_json::json!([42.0]));
        assert_eq!(pt["band_names"], pt["band_descriptions"]);

        // GET /cog/statistics emits ETag and honours If-None-Match -> 304 Not Modified.
        let stats_uri = format!("/cog/statistics?url={url}");
        let (status, hdrs, body) = send_req(&engine, Method::GET, &stats_uri, b"", &[]).await;
        assert_eq!(status, StatusCode::OK);
        let stats: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(stats["b1"]["min"], serde_json::json!(42.0));
        assert_eq!(stats["b1"]["max"], serde_json::json!(42.0));
        let etag = hdrs.get(hyper::header::ETAG).and_then(|v| v.to_str().ok()).expect("ETag header").to_string();
        let (status_304, _, _) = send_req(&engine, Method::GET, &stats_uri, b"", &[("if-none-match", &etag)]).await;
        assert_eq!(status_304, StatusCode::NOT_MODIFIED);

        // POST /cog/statistics with raw Polygon geometry wraps into Feature with statistics.
        let poly = br#"{"type":"Polygon","coordinates":[[[-5,-5],[5,-5],[5,5],[-5,5],[-5,-5]]]}"#;
        let (status, hdrs, body) = send_req(&engine, Method::POST, &stats_uri, poly, &[]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(hdrs.get(hyper::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()), Some("application/geo+json"));
        let feat: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(feat["type"], "Feature");
        assert_eq!(feat["properties"]["statistics"]["b1"]["min"], serde_json::json!(42.0));

        // POST /cog/statistics with FeatureCollection populates statistics on each feature.
        let fc = br#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"name":"a"},"geometry":{"type":"Polygon","coordinates":[[[-5,-5],[5,-5],[5,5],[-5,5],[-5,-5]]]}}]}"#;
        let (status, _, body) = send_req(&engine, Method::POST, &stats_uri, fc, &[]).await;
        assert_eq!(status, StatusCode::OK);
        let fc_resp: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(fc_resp["type"], "FeatureCollection");
        assert_eq!(fc_resp["features"][0]["properties"]["name"], "a");
        assert_eq!(fc_resp["features"][0]["properties"]["statistics"]["b1"]["max"], serde_json::json!(42.0));
    }

    #[tokio::test]
    async fn cog_preview_bbox_map_feature_render_png_and_oob_tile_returns_404() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create_wgs84([-10.0, -10.0, 10.0, 10.0], &[120.0; 16], 4, 4);
        let url = tif.url();
        const PNG_MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";

        for uri in [
            format!("/cog/preview.png?url={url}"),
            format!("/cog/preview/8x8.png?url={url}"),
            format!("/cog/bbox/-5,-5,5,5.png?url={url}"),
            format!("/cog/bbox/-5,-5,5,5/8x8.png?url={url}"),
            format!("/cog/map?url={url}&width=8&height=8&f=png"),
        ] {
            let (status, hdrs, body) = send_req(&engine, Method::GET, &uri, b"", &[]).await;
            assert_eq!(status, StatusCode::OK, "GET {uri}");
            assert_eq!(hdrs.get(hyper::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()), Some("image/png"));
            assert!(body.starts_with(PNG_MAGIC), "GET {uri} did not return PNG bytes");
        }

        let poly = br#"{"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[-5,-5],[5,-5],[5,5],[-5,5],[-5,-5]]]}}"#;
        let (status, hdrs, body) = send_req(&engine, Method::POST, &format!("/cog/feature.png?url={url}"), poly, &[]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(hdrs.get(hyper::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()), Some("image/png"));
        assert!(body.starts_with(PNG_MAGIC));

        // Tile 5/0/0 is in the far northwest corner, completely outside [-10,-10,10,10].
        let (status, _, body) = send_req(&engine, Method::GET, &format!("/cog/tiles/WebMercatorQuad/5/0/0.png?url={url}"), b"", &[]).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(std::str::from_utf8(&body).unwrap_or("").contains("outside dataset bounds"));
    }
}
