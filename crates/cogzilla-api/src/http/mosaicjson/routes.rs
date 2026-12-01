//! Thin registration, metadata, bbox, feature, point, and dynamic `/mosaic/tiles` handlers
//! backed by [`MosaicReader`](cogzilla_tiler::MosaicReader) (`DatasetReader`).

use cogzilla_tiler::mosaic::catalog_ops::{ResolvedMosaic, flatten_grouped_hrefs};
use crate::http::mosaic_render::filter_params_from_pq;
use crate::http::mosaicjson::{MosaicEndpoint, mosaic_reader, query_scenes_wgs84, tiles};
use cogzilla_tiler::deps::proj::TileCoord;
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::OutputFormat;
use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
use cogzilla_tiler::deps::proj::mercator::lonlat_deg_to_mercator;
use crate::engine::{EngineError, TileEngine};
use crate::http::Resp;
use crate::http::array_resolve::{array_asked, finalize_image_output, mosaic_array_in_its_type};
use crate::http::format::{data_band_count, geotiff_render_format, wants_u16_png};
use crate::http::geo::{bbox_to_wgs84, coord_to_lonlat};
use crate::http::mosaic_composite::{MosaicCompositeTarget, render_mosaic_scenes_bbox_composite};
use crate::http::mosaic_render::{prepare_mosaic_pq, render_mosaic_tile_styled, validate_mosaic_tile_params};
use crate::http::ogc::{TileRequestParams, apply_point_filters, build_ogc_tileset_json, build_ogc_tilesets_list, build_tile_request, strip_null_object_fields};
use crate::http::parsing::{apply_info_bounds_crs, apply_tilejson_overrides, filter_tile_template_query, parse_bbox4, parse_ext_format, parse_point_coord, parse_u32_like, parse_u8_like, parse_y_scale_ext, resolve_input_bbox, resolve_zoom_range};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{open_first_mosaic_cog, read_limited_body, web_mercator_buffered_3857_bbox};
use crate::http::responses::{attach_tile_geo_headers, to_http_response, to_http_response_cached};
use crate::http::stac_helpers::{parse_dims_and_ext, resolve_bbox_dst_crs};
use crate::stats::{PolygonMask, WmtsParams, build_map_html, build_wmts_capabilities_multi};
use crate::tile_cache::{attach_cached_headers, push_redacted_asset_header};
use hyper::Request;
use std::sync::Arc;
use crate::api::build_register_response_json;
use cogzilla_tiler::mosaic::catalog_ops::{
    build_mosaic_bounds_json, build_mosaic_info_geojson, build_mosaic_tilejson,
    query_mosaic_point_assets, query_mosaic_tile_assets,
    resolve_catalog_from_register_spec, resolve_mosaic_bbox_grid, resolve_mosaic_feature_grid,
    validate_catalog_name, validate_dynamic_mosaic_tile_urls, validate_mosaicjson_bytes,
};
use cogzilla_tiler::{DatasetReader, PointOpts};


pub(super) async fn handle_register<B>(engine: &TileEngine, forwarded_prefix: &str, req: Request<B>) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let body_bytes = read_limited_body(req.into_body()).await?;
    let spec: serde_json::Value = serde_json::from_slice(&body_bytes).map_err(|e| EngineError::BadRequest(format!("invalid JSON body: {e}")))?;
    let name = validate_catalog_name(&spec)?;
    let catalog = resolve_catalog_from_register_spec(&engine.store, &spec).await?;
    let (count, bounds) = (catalog.len(), catalog.bounds_wgs84());
    if engine.catalog_count() >= 256 && engine.get_catalog(&name).is_none() {
        return Err(EngineError::BadRequest("maximum registered mosaic catalogs (256) reached".into()));
    }
    engine.register_catalog(name.clone(), catalog);
    engine.tile_cache.clear();
    Ok((Bytes::from(build_register_response_json(&name, count, bounds, forwarded_prefix).to_string()), "application/json"))
}

pub(super) async fn handle_dynamic_mosaic_tiles(
    engine: &Arc<TileEngine>, segs: &[&str], pq: &ParsedQuery, path: &str, raw_query: &str, if_none_match: Option<&str>,
) -> Resp {
    let parsed = match segs {
        ["mosaic", "tiles", tms, zs, xs, ys] => Some((*tms, *zs, *xs, *ys)),
        ["mosaic", "tiles", zs, xs, ys] => Some(("WebMercatorQuad", *zs, *xs, *ys)),
        _ => None,
    }.map(|(tms, zs, xs, ys)| (tms, zs, xs, ys, parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)));
    if pq.urls.len() == 1 && cogzilla_tiler::deps::catalog::geoparquet::is_geoparquet_catalog_uri(&pq.urls[0])
        && let Some((tms, zs, xs, ys, Some(_), Some(_), Some(_))) = parsed
    {
        return tiles::render_mosaic_endpoint_tile(
            engine,
            &MosaicEndpoint::StatelessGeoParquet { url: pq.urls[0].clone() },
            &tiles::MosaicTileReq { tms, zs, xs, ys, path, raw_query, last_seg: segs.last().copied(), if_none_match },
            pq,
        ).await;
    }
    let Some(("WebMercatorQuad", _, _, _, Some(z), Some(x), Some((y, sc, ext)))) = parsed else {
        return to_http_response(engine, Err(EngineError::BadRequest("invalid /mosaic/tiles coordinate path".into())), if_none_match);
    };
    if let Err(e) = validate_dynamic_mosaic_tile_urls(z, &pq.urls) { return to_http_response(engine, Err(e), if_none_match); }
    if let Err(e) = engine.store.ensure_uris_fresh(&pq.urls).await {
        engine.sync_tile_cache_epoch();
        if !matches!(e.root(), cogzilla_tiler::deps::io::IoError::Fs(io) if io.kind() == std::io::ErrorKind::NotFound) {
            return to_http_response(engine, Err(EngineError::Io(e)), if_none_match);
        }
    } else { engine.sync_tile_cache_epoch(); }

    let cached = engine.tile_cache.get_or_render_with_headers(format!("{path}?{raw_query}"), || async {
        let first_cog = open_first_mosaic_cog(engine, &pq.urls).await?;
        let (db, st) = (data_band_count(first_cog.index.full_res()), first_cog.index.full_res().sample_type);
        let (mut treq, ct) = build_tile_request(Some(engine), pq, &TileRequestParams { tile: TileCoord { z, x, y }, scale_opt: sc, ext_opt: ext, default_bands: db, sample_type: st }, false, Some(&first_cog))?;
        validate_mosaic_tile_params(pq, treq.tile_size)?;
        if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            treq.format = geotiff_render_format(treq.format, ct, pq, Some(&first_cog), &treq.style, st, pq.return_mask && pq.pixel_selection == Selection::First);
        }
        let auto_fmt = ext.is_none() && pq.format_param.is_none();
        if auto_fmt {
            treq.format = OutputFormat::RawRgba;
        } else if wants_u16_png(treq.format, ct, pq, Some(&first_cog), &treq.style, st) {
            treq.format = OutputFormat::RawF32;
        }
        let (ts, fmt) = (treq.tile_size, treq.format);
        let (out_dim, buf_bbox) = ((ts as f32 + 2.0 * pq.buffer).round() as u32, web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, ts));
        let mut failed = Vec::new();
        let b = render_mosaic_tile_styled(engine, &pq.urls, treq, pq, first_cog.index.color_map.is_some(), &mut failed).await?;
        let mut extra_headers = Vec::new();
        push_redacted_asset_header(&mut extra_headers, "x-failed-assets", &failed);
        let ok_assets: Vec<String> = pq.urls.iter().filter(|a| !failed.contains(a)).cloned().collect();
        push_redacted_asset_header(&mut extra_headers, "x-assets", &ok_assets);
        let (data, out_ct) = finalize_image_output(b, ct, fmt, auto_fmt, out_dim, out_dim, buf_bbox, 3857, pq.jpeg_quality, pq.return_mask, pq.geotiff_write_options());
        Ok((mosaic_array_in_its_type(engine, array_asked(pq, segs.last()), &pq.urls, pq.pixel_selection, data).await, out_ct, extra_headers))
    }).await;

    let extra_headers = cached.as_ref().ok().map(|t| Arc::clone(&t.extra_headers));
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    if let Some(extra) = extra_headers {
        attach_cached_headers(&mut resp, &extra);
    }
    attach_tile_geo_headers(&mut resp, "WebMercatorQuad", z, x, y, sc, pq);
    resp
}

pub(super) async fn handle_validate<B>(req: Request<B>) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let raw = validate_mosaicjson_bytes(&read_limited_body(req.into_body()).await?)?;
    Ok((Bytes::from(strip_null_object_fields(raw).to_string()), "application/json"))
}

struct MosaicCompositeReq<'a> {
    out_bbox: [f64; 4],
    dst_crs: &'a cogzilla_tiler::deps::proj::CrsModel,
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    mask: Option<&'a PolygonMask>,
    ext: &'a str,
    last_seg: Option<&'a str>,
}

async fn composite_and_attach(
    engine: &TileEngine,
    scenes: &[Vec<String>],
    req: &MosaicCompositeReq<'_>,
    pq: &ParsedQuery,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError> {
    let MosaicCompositeReq { out_bbox, dst_crs, dst_epsg, out_w, out_h, mask, ext, last_seg } = *req;
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let (data, used) = render_mosaic_scenes_bbox_composite(
        engine,
        scenes,
        &MosaicCompositeTarget { bbox: out_bbox, dst_crs, out_w, out_h, poly_mask: mask, fmt, ct, epsg: dst_epsg },
        pq,
    ).await?;
    let data = mosaic_array_in_its_type(engine, array_asked(pq, last_seg.as_ref()), &used, pq.pixel_selection, data).await;
    *x_assets = used;
    *geo_meta = Some((out_bbox, Some(dst_epsg), false));
    Ok((data, ct))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MosaicFeaturePath<'a> {
    pub(super) dims_ext_opt: Option<&'a str>,
    pub(super) feat_ext_opt: Option<&'a str>,
    pub(super) last_seg: Option<&'a str>,
}

pub(super) async fn handle_mosaic_feature<B>(
    engine: &TileEngine, endpoint: &MosaicEndpoint, pq: &ParsedQuery, path: &MosaicFeaturePath<'_>,
    req: Request<B>, geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>, x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (explicit_dims, ext_opt) = parse_dims_and_ext(path.dims_ext_opt, path.feat_ext_opt)?;
    let mosaic = endpoint.resolve(engine).await?;
    let geojson: serde_json::Value = serde_json::from_slice(&read_limited_body(req.into_body()).await?).map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let (_, scenes) = query_scenes_wgs84(&mosaic, bbox, pq, None).await?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) = resolve_mosaic_feature_grid(&mask, bbox, resolve_bbox_dst_crs(pq), pq.coord_crs_epsg, explicit_dims, pq.max_size, pq.width, pq.height)?;
    composite_and_attach(
        engine,
        &scenes,
        &MosaicCompositeReq { out_bbox, dst_crs: &dst_crs, dst_epsg, out_w, out_h, mask: pq.shape_mask.then_some(&mask), ext: ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"), last_seg: path.last_seg },
        pq, geo_meta, x_assets,
    ).await
}

#[derive(Debug, Clone, Copy)]
struct MosaicBboxPath<'a> {
    bbox_seg: &'a str,
    dims_ext_opt: Option<&'a str>,
    last_seg: Option<&'a str>,
}

async fn handle_mosaic_bbox(
    engine: &TileEngine, endpoint: &MosaicEndpoint, pq: &ParsedQuery, path: &MosaicBboxPath<'_>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>, x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError> {
    let Some((raw_bbox, bbox_ext)) = parse_bbox4(path.bbox_seg) else { return Err(EngineError::BadRequest("invalid bbox".into())); };
    let (bbox, (explicit_dims, ext_opt)) = (resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?, parse_dims_and_ext(path.dims_ext_opt, bbox_ext)?);
    let (mosaic, wgs_bbox) = (endpoint.resolve(engine).await?, bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?);
    let (_, scenes) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) = resolve_mosaic_bbox_grid(bbox, wgs_bbox, resolve_bbox_dst_crs(pq), pq.coord_crs_epsg, pq.coord_crs_3857, explicit_dims, pq.max_size, pq.width, pq.height)?;
    composite_and_attach(
        engine,
        &scenes,
        &MosaicCompositeReq { out_bbox, dst_crs: &dst_crs, dst_epsg, out_w, out_h, mask: None, ext: ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"), last_seg: path.last_seg },
        pq, geo_meta, x_assets,
    ).await
}

async fn handle_tile_assets(engine: &TileEngine, endpoint: &MosaicEndpoint, pq: &ParsedQuery, tms: &str, (zs, xs, ys): (&str, &str, &str)) -> Result<(Bytes, &'static str), EngineError> {
    let mosaic = endpoint.resolve(engine).await?;
    let (Some(z), Some(x), Some(y)) = (parse_u8_like(zs), parse_u32_like(xs), parse_u32_like(ys)) else { return Err(EngineError::BadRequest("invalid z/x/y tile coord".into())); };
    Ok((Bytes::from(serde_json::json!(query_mosaic_tile_assets(&mosaic, tms, z, x, y, pq.buffer, 256, &filter_params_from_pq(pq)).await?).to_string()), "application/json"))
}

pub(super) async fn handle_mosaic_get(
    ctx: crate::http::RequestCtx<'_>, endpoint: &MosaicEndpoint, sub: &[&str], pq: &ParsedQuery,
    last_seg: Option<&str>, geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>, x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError> {
    let crate::http::RequestCtx { engine, path, raw_query, host, forwarded_prefix, .. } = ctx;
    let prefix = endpoint.prefix();
    match sub {
        [] => match endpoint.resolve(engine).await? {
            ResolvedMosaic::MosaicJson(mj) => Ok((Bytes::from(strip_null_object_fields(mj.raw_json.clone()).to_string()), "application/json")),
            ResolvedMosaic::Catalog { catalog } => Ok((Bytes::from(catalog.info_json().to_string()), "application/json")),
        },
        ["viewer"] | [_, "map.html"] | ["map.html"] => {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            if let MosaicEndpoint::NamedCatalog { ref name } = *endpoint && engine.get_catalog(name).is_none() {
                return Err(EngineError::NotFound(format!("mosaic catalog '{name}'")));
            }
            Ok((Bytes::from(build_map_html(&format!("{forwarded_prefix}/{prefix}/{tms}/tilejson.json?{raw_query}"))), "text/html; charset=utf-8"))
        }
        ["info"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let mut info = mosaic.info_json();
            if let Some(b) = mosaic.bounds_wgs84() { apply_info_bounds_crs(&mut info, b, pq.bounds_crs.as_ref())?; }
            Ok((Bytes::from(info.to_string()), "application/json"))
        }
        ["info.geojson"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let reader = mosaic_reader(engine, &mosaic, pq);
            let (mut props, b) = (mosaic.info_json(), reader.info().bounds_wgs84);
            apply_info_bounds_crs(&mut props, b, pq.bounds_crs.as_ref())?;
            Ok((Bytes::from(build_mosaic_info_geojson(b, props).to_string()), "application/geo+json"))
        }
        ["assets"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let wgs_bbox = match pq.bbox_param {
                Some(b) => bbox_to_wgs84(resolve_input_bbox(b, pq.coord_crs.as_ref())?, pq.coord_crs.as_ref())?,
                None => mosaic_reader(engine, &mosaic, pq).info().bounds_wgs84,
            };
            let (_, grouped) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
            Ok((Bytes::from(serde_json::json!(flatten_grouped_hrefs(&grouped)).to_string()), "application/json"))
        }
        ["bounds"] => Ok((Bytes::from(build_mosaic_bounds_json(&endpoint.resolve(engine).await?, pq.bounds_crs.as_ref().map(|(c, _)| c))?.to_string()), "application/json")),
        ["bbox", bbox_seg] => handle_mosaic_bbox(engine, endpoint, pq, &MosaicBboxPath { bbox_seg, dims_ext_opt: None, last_seg }, geo_meta, x_assets).await,
        ["bbox", bbox_seg, "assets"] => {
            let Some((raw_bbox, _)) = parse_bbox4(bbox_seg) else { return Err(EngineError::BadRequest("invalid bbox".into())); };
            let (mosaic, wgs_bbox) = (endpoint.resolve(engine).await?, bbox_to_wgs84(resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?, pq.coord_crs.as_ref())?);
            let (_, grouped) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
            Ok((Bytes::from(serde_json::json!(flatten_grouped_hrefs(&grouped)).to_string()), "application/json"))
        }
        ["bbox", bbox_seg, dims_ext] => handle_mosaic_bbox(engine, endpoint, pq, &MosaicBboxPath { bbox_seg, dims_ext_opt: Some(dims_ext), last_seg }, geo_meta, x_assets).await,
        ["tiles"] => Ok((Bytes::from(build_ogc_tilesets_list(host, forwarded_prefix, &prefix, raw_query, endpoint.resolve_optional(engine).await?.and_then(|m| m.bounds_wgs84())).to_string()), "application/json")),
        ["tiles", tms] => {
            let tms_def = cogzilla_tiler::deps::tms::lookup_tms(tms).ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
            let (bounds, minz, maxz) = match endpoint.resolve_optional(engine).await? {
                Some(m) => {
                    let info = mosaic_reader(engine, &m, pq).info();
                    (m.bounds_wgs84(), pq.minzoom.or(Some(info.minzoom)), pq.maxzoom.or(Some(info.maxzoom)))
                }
                None => (None, pq.minzoom, pq.maxzoom),
            };
            Ok((Bytes::from(build_ogc_tileset_json(host, forwarded_prefix, &prefix, tms_def, raw_query, bounds, minz, maxz).to_string()), "application/json"))
        }
        ["point", coord] => {
            let mosaic = endpoint.resolve(engine).await?;
            let Some((x, y)) = parse_point_coord(coord) else { return Err(EngineError::BadRequest(format!("expected /{prefix}/point/{{lon}},{{lat}}"))); };
            let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
            let (mx, my) = if pq.coord_crs_3857 { (x, y) } else { lonlat_deg_to_mercator(lon, lat) };
            let eff_pq = prepare_mosaic_pq(pq)?;
            let reader = mosaic_reader(engine, &mosaic, &eff_pq);
            let opts = PointOpts { unscale: pq.unscale, nodata_override: pq.nodata.map(|v| v as f32), ortho: cogzilla_tiler::ortho::OrthoOptions::default() };
            let raw_pts = reader.point_assets(lon, lat, mx, my, &opts).await?;
            let mut assets_out = Vec::with_capacity(raw_pts.len());
            for ap in raw_pts {
                let mut pt = serde_json::json!({
                    "values": ap.values,
                    "band_names": ap.band_names,
                    "band_descriptions": ap.band_descriptions,
                });
                apply_point_filters(&mut pt, eff_pq.expr_raw.as_deref(), &pq.bidx)?;
                let vals = pt["values"].clone();
                let names = pt["band_names"].clone();
                let descs = pt.get("band_descriptions").cloned().unwrap_or_else(|| names.clone());
                assets_out.push(serde_json::json!({
                    "name": ap.name,
                    "values": vals,
                    "band_names": names,
                    "band_descriptions": descs,
                }));
            }
            let body = serde_json::json!({ "coordinates": [x, y], "assets": assets_out });
            Ok((Bytes::from(body.to_string()), "application/json"))
        }
        ["point", coord, "assets"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let Some((x, y)) = parse_point_coord(coord) else { return Err(EngineError::BadRequest(format!("expected /{prefix}/point/{{lon}},{{lat}}/assets"))); };
            let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
            Ok((Bytes::from(serde_json::json!(query_mosaic_point_assets(&mosaic, lon, lat, &filter_params_from_pq(pq)).await?).to_string()), "application/json"))
        }
        [_, "WMTSCapabilities.xml"] | ["WMTSCapabilities.xml"] => {
            let explicit_tms = (sub.len() == 2).then_some(sub[0]);
            if let Some(tms) = explicit_tms && cogzilla_tiler::deps::tms::lookup_tms(tms).is_none() { return Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'"))); }
            let mosaic = endpoint.resolve(engine).await?;
            let reader = mosaic_reader(engine, &mosaic, pq);
            let info = reader.info();
            let (bounds, (minz, maxz)) = (info.bounds_wgs84, resolve_zoom_range(info.minzoom, info.maxzoom, pq.minzoom, pq.maxzoom));
            let (fmt, scale, tile_q, title) = (pq.tile_format.as_deref().unwrap_or("png"), pq.tile_scale.unwrap_or(1), filter_tile_template_query(raw_query), endpoint.wmts_title());
            let xml = if let Some(tms) = explicit_tms {
                crate::http::dataset::serve_dataset_wmts_with_zooms(
                    &reader,
                    &crate::http::dataset::DatasetWmtsRequest {
                        host,
                        prefix: &prefix,
                        tms_id: tms,
                        layer_title: title,
                        minzoom: Some(minz),
                        maxzoom: Some(maxz),
                        tile_format: fmt,
                        tile_scale: scale,
                        tile_query: &tile_q,
                        capabilities_query: raw_query,
                        use_epsg: pq.use_epsg,
                    },
                )
            } else {
                let entries: Vec<(&str, u8, u8)> = cogzilla_tiler::deps::tms::ALL_TMS.iter().map(|t| (t.id, minz, maxz)).collect();
                build_wmts_capabilities_multi(
                    &entries,
                    None,
                    &WmtsParams {
                        host,
                        family: &prefix,
                        title,
                        bounds,
                        tile_format: fmt,
                        tile_scale: scale,
                        tile_query: &tile_q,
                        capabilities_query: raw_query,
                        use_epsg: pq.use_epsg,
                    },
                )
            };
            Ok((Bytes::from(xml), "application/xml"))
        }
        [_, "tilejson.json"] | ["tilejson.json"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let info = mosaic_reader(engine, &mosaic, pq).info();
            let mut tj = build_mosaic_tilejson(mosaic.doc_version(), info.bounds_wgs84, info.minzoom, info.maxzoom);
            apply_tilejson_overrides(&mut tj, pq, host, &prefix, if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" }, raw_query);
            Ok((Bytes::from(tj.to_string()), "application/json"))
        }
        ["tiles", tms, zs, xs, ys, "assets"] => handle_tile_assets(engine, endpoint, pq, tms, (zs, xs, ys)).await,
        ["tiles", zs, xs, ys, "assets"] | [zs, xs, ys, "assets"] => handle_tile_assets(engine, endpoint, pq, "WebMercatorQuad", (zs, xs, ys)).await,
        _ => Err(EngineError::NotFound(path.to_string())),
    }
}
