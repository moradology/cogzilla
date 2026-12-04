
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::{CustomColormap, OutputFormat, ResampleMode};
use cogzilla_tiler::deps::pmtiles::{TerrainEncoding, TileType};
use cogzilla_tiler::TilerError;
use cogzilla_tiler::pmtiles::{OpenedPmTiles, PmTilesPointValues, PmTilesRenderParams, PmTilesState, ext_matches_tile_type, fetch_passthrough_tile, is_source_changed, open_pmtiles, render_pmtiles_decoded, sample_pmtiles_point, tile_type_image_hint};
use crate::engine::{EngineError, TileEngine};
use crate::http::format::{GEOTIFF_CONTENT_TYPE, geotiff_render_format};
use crate::http::geo::reproject_wgs84_bounds;
use crate::http::ogc::apply_point_filters;
use crate::http::parsing::{apply_tilejson_overrides, parse_ext_format, parse_point_coord, parse_u32_like, parse_u8_like, parse_y_scale_ext, percent_decode};
use crate::http::pmtiles::{finalize_pmtiles_output, pmtiles_error_to_response};
use crate::http::query::{ParsedQuery, PmTilesParams};
use crate::http::request_helpers::plain_resp;
use crate::http::responses::{attach_tile_geo_headers, cache_control_header, etag_matches};
use crate::stats::{WmtsParams, build_map_html, build_wmts_capabilities};
use http_body_util::Full;
use hyper::{Method, Response, StatusCode};
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderValue};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::Ordering;
pub(in crate::http) async fn handle<B>(
    ctx: super::super::RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    pq: ParsedQuery,
    pp: PmTilesParams,
    _req: hyper::Request<B>,
) -> super::super::Resp
where
    B: hyper::body::Body,
{
    let super::super::RequestCtx { engine, path, raw_query, host, if_none_match, .. } = ctx;
    if method != Method::GET {
        return crate::http::ogc::method_not_allowed_resp("GET, HEAD");
    }
    if let Some(err) = pq.errors.first() {
        return pmtiles_error_to_response(&TilerError::BadRequest(err.message.clone()));
    }
    if let Some(err_msg) = pp.first_error() {
        return pmtiles_error_to_response(&TilerError::BadRequest(err_msg.to_string()));
    }
    if pq.unscale {
        return pmtiles_error_to_response(&TilerError::BadRequest(
            "unscale=true is not supported on /pmtiles (PMTiles tiles have no scale/offset metadata)".into(),
        ));
    }
    let url = pq.urls.last().map(String::as_str).unwrap_or("");
    let pmtiles = &engine.tiler.pmtiles;
    let res = match sub {
        ["info"] => handle_info(&engine.store, pmtiles, url, &pq, &pp, false).await,
        ["info.geojson"] => handle_info(&engine.store, pmtiles, url, &pq, &pp, true).await,
        ["bounds"] => handle_bounds(&engine.store, pmtiles, url, &pq).await,
        ["tilejson.json"] => handle_tilejson(&engine.store, pmtiles, url, "WebMercatorQuad", host, raw_query, &pq).await,
        [tms, "tilejson.json"] => handle_tilejson(&engine.store, pmtiles, url, tms, host, raw_query, &pq).await,
        ["WMTSCapabilities.xml"] => handle_wmts(&engine.store, pmtiles, url, "WebMercatorQuad", host, raw_query, &pq).await,
        [tms, "WMTSCapabilities.xml"] => handle_wmts(&engine.store, pmtiles, url, tms, host, raw_query, &pq).await,
        ["map.html"] => handle_map_html(&engine.store, pmtiles, url, "WebMercatorQuad", host, raw_query).await,
        [tms, "map.html"] => handle_map_html(&engine.store, pmtiles, url, tms, host, raw_query).await,
        ["tiles", zs, xs, ys] => {
            Box::pin(handle_tile(engine, &PmTileRoute { url, path, tms_id: "WebMercatorQuad", zs, xs, ys, raw_query, if_none_match }, &pq, &pp)).await
        }
        ["tiles", tms, zs, xs, ys] => {
            Box::pin(handle_tile(engine, &PmTileRoute { url, path, tms_id: tms, zs, xs, ys, raw_query, if_none_match }, &pq, &pp)).await
        }
        ["point", coords] => handle_point(&engine.store, pmtiles, url, &percent_decode(coords), &pq, &pp).await,
        _ => Err(TilerError::NotFound(format!("unknown PMTiles route {path}"))),
    };
    match res {
        Ok(resp) => resp,
        Err(e) => pmtiles_error_to_response(&e),
    }
}

use crate::http::responses::json_ok;

fn require_pmtiles_tms(tms_id: &str) -> Result<(), TilerError> {
    if cogzilla_tiler::deps::tms::lookup_tms(tms_id).is_none() {
        return Err(TilerError::BadRequest(format!(
            "tile matrix set '{tms_id}' is not supported (see /tileMatrixSets)"
        )));
    }
    if tms_id != "WebMercatorQuad" {
        return Err(TilerError::BadRequest(format!(
            "PMTiles archives only support WebMercatorQuad, got '{tms_id}'"
        )));
    }
    Ok(())
}

fn attach_optional_meta(obj: &mut Value, meta: &cogzilla_tiler::deps::pmtiles::PmTilesMetadata, include_name: bool) {
    if include_name && let Some(ref name) = meta.name { obj["name"] = json!(name); }
    if let Some(ref desc) = meta.description { obj["description"] = json!(desc); }
    if let Some(ref attr) = meta.attribution { obj["attribution"] = json!(attr); }
    if let Some(ref vl) = meta.vector_layers { obj["vector_layers"] = vl.clone(); }
}

async fn open_archive_and_metadata(
    io: &cogzilla_tiler::deps::io::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
) -> Result<(Arc<OpenedPmTiles>, Arc<cogzilla_tiler::deps::pmtiles::PmTilesMetadata>), TilerError> {
    for attempt in 0..2 {
        let archive = match open_pmtiles(io, pmtiles, url).await {
            Ok(a) => a,
            Err(e) if attempt == 0 && is_source_changed(&e) => continue,
            Err(e) => return Err(e),
        };
        match archive.metadata(pmtiles).await {
            Ok(meta) => return Ok((archive, meta)),
            Err(e) if attempt == 0 && is_source_changed(&e) => {
                pmtiles
                    .archive_cache
                    .remove_if_same(io.store_id(), url.trim(), &archive);
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!("metadata open loop returns on attempt 0 or 1")
}

async fn handle_info(
    io: &cogzilla_tiler::deps::io::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
    as_geojson: bool,
) -> Result<super::super::Resp, TilerError> {
    let (archive, meta) = open_archive_and_metadata(io, pmtiles, url).await?;
    let wgs84 = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let (bounds, crs_uri) = if let Some((ref dst, dst_epsg)) = pq.bounds_crs {
        (
            reproject_wgs84_bounds(wgs84, dst)?,
            format!("http://www.opengis.net/def/crs/EPSG/0/{dst_epsg}"),
        )
    } else {
        (wgs84, "http://www.opengis.net/def/crs/OGC/1.3/CRS84".to_string())
    };
    let mut info = json!({
        "bounds": bounds,
        "wgs84_bounds": wgs84,
        "center": meta.center.unwrap_or_else(|| archive.header.center()),
        "minzoom": archive.header.min_zoom,
        "maxzoom": archive.header.max_zoom,
        "tile_type": archive.header.tile_type.as_str(),
        "tile_compression": archive.header.tile_compression.as_str(),
        "internal_compression": archive.header.internal_compression.as_str(),
        "terrain_encoding": pp.terrain_encoding.or(meta.terrain_encoding).map(TerrainEncoding::as_str),
        "clustered": archive.header.clustered,
        "addressed_tiles_count": archive.header.addressed_tiles_count,
        "tile_entries_count": archive.header.tile_entries_count,
        "tile_contents_count": archive.header.tile_contents_count,
        "crs": crs_uri,
        "driver": "PMTiles",
        "metadata": meta.raw,
    });
    attach_optional_meta(&mut info, &meta, true);
    if as_geojson {
        let [w, s, e, n] = wgs84;
        let gj = json!({
            "type": "Feature",
            "bbox": wgs84,
            "geometry": { "type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]] },
            "properties": info,
        });
        Ok(json_ok(&gj, "application/geo+json"))
    } else {
        Ok(json_ok(&info, "application/json"))
    }
}

async fn handle_bounds(
    io: &cogzilla_tiler::deps::io::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
    pq: &ParsedQuery,
) -> Result<super::super::Resp, TilerError> {
    let (archive, meta) = open_archive_and_metadata(io, pmtiles, url).await?;
    let wgs84 = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let bounds = if let Some((ref dst, _)) = pq.bounds_crs {
        reproject_wgs84_bounds(wgs84, dst)?
    } else {
        wgs84
    };
    Ok(json_ok(&crate::http::geo::bounds_document(bounds, pq.bounds_crs.as_ref()), "application/json"))
}

async fn handle_tilejson(
    io: &cogzilla_tiler::deps::io::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::super::Resp, TilerError> {
    require_pmtiles_tms(tms_id)?;
    let (archive, meta) = open_archive_and_metadata(io, pmtiles, url).await?;
    let mut tj = json!({
        "tilejson": "3.0.0",
        "name": meta.name.as_deref().unwrap_or(url),
        "version": "1.0.0",
        "scheme": "xyz",
        "tiles": [],
        "minzoom": archive.header.min_zoom,
        "maxzoom": archive.header.max_zoom,
        "bounds": meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds()),
        "center": meta.center.unwrap_or_else(|| archive.header.center()),
    });
    attach_optional_meta(&mut tj, &meta, false);
    let mut pq_tj = pq.clone();
    if pq_tj.tile_format.is_none()
        && archive.header.tile_type == TileType::Mvt
        && let Some(ext) = archive.header.tile_type.default_ext()
    {
        pq_tj.tile_format = Some(ext.to_string());
    }
    apply_tilejson_overrides(&mut tj, &pq_tj, host, "pmtiles", tms_id, raw_query);
    Ok(json_ok(&tj, "application/json"))
}

async fn handle_map_html(
    io: &cogzilla_tiler::deps::io::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<super::super::Resp, TilerError> {
    require_pmtiles_tms(tms_id)?;
    let _archive = match open_pmtiles(io, pmtiles, url).await {
        Ok(a) => a,
        Err(e) if is_source_changed(&e) => open_pmtiles(io, pmtiles, url).await?,
        Err(e) => return Err(e),
    };
    let origin = crate::api::normalize_http_origin(host);
    let qs = if raw_query.is_empty() { String::new() } else { format!("?{raw_query}") };
    let html = build_map_html(&format!("{origin}/pmtiles/{tms_id}/tilejson.json{qs}"));
    Ok(plain_resp(StatusCode::OK, Bytes::from(html), "text/html; charset=utf-8"))
}

async fn handle_wmts(
    io: &cogzilla_tiler::deps::io::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::super::Resp, TilerError> {
    require_pmtiles_tms(tms_id)?;
    let (archive, meta) = open_archive_and_metadata(io, pmtiles, url).await?;
    let bounds = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let (def_min, def_max) = (archive.header.min_zoom, archive.header.max_zoom);
    let (minzoom, maxzoom) = match (pq.minzoom, pq.maxzoom) {
        (Some(mn), Some(mx)) => (mn, mx.max(mn)),
        (Some(mn), None) => (mn, def_max.max(mn)),
        (None, Some(mx)) => (def_min.min(mx), mx),
        (None, None) => (def_min, def_max),
    };
    let tile_format = pq
        .tile_format
        .as_deref()
        .or(pq.format_param.as_deref())
        .unwrap_or_else(|| archive.header.tile_type.default_ext().unwrap_or("png"));
    let tile_scale = pq.tile_scale.unwrap_or(1).clamp(1, 4);
    let tile_query = crate::http::parsing::filter_tile_template_query(raw_query);
    let xml = build_wmts_capabilities(
        tms_id,
        minzoom,
        maxzoom,
        &WmtsParams {
            host,
            family: "pmtiles",
            title: meta.name.as_deref().unwrap_or(url),
            bounds,
            tile_format,
            tile_scale,
            tile_query: &tile_query,
            capabilities_query: raw_query,
            use_epsg: pq.use_epsg,
        },
    );
    Ok(plain_resp(StatusCode::OK, Bytes::from(xml), "application/xml"))
}

async fn handle_point(
    io: &cogzilla_tiler::deps::io::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
    coords: &str,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
) -> Result<super::super::Resp, TilerError> {
    let Some((px, py)) = parse_point_coord(coords) else {
        return Err(TilerError::BadRequest(format!(
            "invalid point coordinate '{coords}', expected {{lon}},{{lat}}"
        )));
    };
    let (lon, lat) = pq.coord_crs.as_ref().map_or((px, py), |c| c.to_lonlat_deg(px, py));
    let Some(norm_lon) = cogzilla_tiler::deps::proj::normalize_geographic_lon(lon)
        .filter(|_| lat.is_finite() && lat.abs() <= cogzilla_tiler::deps::proj::WEB_MERCATOR_MAX_LAT)
    else {
        return Err(TilerError::NotFound(format!("point ({px}, {py}) is outside WebMercator bounds")));
    };
    let sample = sample_pmtiles_point(
        io, pmtiles, url, px, py, norm_lon, lat, pp.z, pp.terrain_encoding, pq.nodata,
    )
    .await?;
    let (values_json, band_names, band_descriptions): (Vec<Value>, Vec<String>, Vec<String>) =
        match sample.values {
            PmTilesPointValues::Elevation(elev) => (
                vec![if elev.is_finite() { json!(elev) } else { Value::Null }],
                vec!["b1".to_owned()],
                vec!["elevation_m".to_owned()],
            ),
            PmTilesPointValues::Raster(vals) => {
                let names: Vec<String> = (1..=vals.len()).map(|i| format!("b{i}")).collect();
                let values = vals
                    .into_iter()
                    .map(|v| if v.is_finite() { json!(v) } else { Value::Null })
                    .collect();
                (values, names.clone(), names)
            }
        };
    let mut pt = json!({
        "coordinates": [px, py],
        "values": values_json,
        "band_names": band_names,
        "band_descriptions": band_descriptions,
        "zoom": sample.zoom,
    });
    apply_point_filters(&mut pt, pq.expr_raw.as_deref(), &pq.bidx)?;
    Ok(json_ok(&pt, "application/json"))
}

fn has_explicit_tilesize(pq: &ParsedQuery) -> bool {
    pq.keys.iter().any(|k| matches!(k.as_str(), "tile_size" | "tilesize" | "size" | "scale"))
}

fn can_zero_decode_passthrough(
    archive: &OpenedPmTiles,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
) -> bool {
    if scale_opt.is_some_and(|s| s != 1)
        || has_explicit_tilesize(pq)
        || pq.buffer > 0.0
        || pq.algorithm.is_some()
        || pq.expr_raw.is_some()
        || !pq.rescale.is_empty()
        || pq.colormap_explicit
        || pq.custom_colormap_json.is_some()
        || pq.color_formula.is_some()
        || pq.nodata.is_some()
        || pq.unscale
        || !pq.bidx.is_empty()
        || !pq.return_mask
        || pp.terrain_encoding.is_some()
        || pq.resample != ResampleMode::Nearest
        || pq.reproject != ResampleMode::Nearest
    {
        return false;
    }
    match ext_opt.or(pq.format_param.as_deref()) {
        None => archive.header.tile_type.content_type().is_some(),
        Some(ext) => ext_matches_tile_type(&ext.to_ascii_lowercase(), archive.header.tile_type),
    }
}

#[derive(Debug, Clone, Copy)]
struct PmTileCacheMeta<'a> {
    validator: &'a str,
    tms_id: &'a str,
    z: u8,
    x: u32,
    y: u32,
    scale_opt: Option<u32>,
    if_none_match: Option<&'a str>,
}

fn finish_cached_tile(
    engine: &TileEngine,
    rendered: Result<crate::tile_cache::CachedTile, EngineError>,
    meta: &PmTileCacheMeta<'_>,
    pq: &ParsedQuery,
) -> Result<super::super::Resp, TilerError> {
    match rendered {
        Ok(cached) => {
            engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
            let etag = crate::tile_cache::compute_tile_etag(Some(meta.validator), &cached.bytes);
            let mut resp = cached_resp_with_etag(engine, cached.bytes, cached.content_type, etag, meta.if_none_match);
            attach_tile_geo_headers(&mut resp, meta.tms_id, meta.z, meta.x, meta.y, meta.scale_opt, pq);
            Ok(resp)
        }
        Err(e) => Err(e),
    }
}

fn cached_resp_with_etag(
    engine: &TileEngine,
    bytes: Bytes,
    content_type: &'static str,
    etag_hv: HeaderValue,
    if_none_match: Option<&str>,
) -> super::super::Resp {
    let cc = cache_control_header().clone();
    if let Some(inm) = if_none_match && etag_hv.to_str().is_ok_and(|s| etag_matches(inm, s)) {
        engine.stats.http_304_not_modified.fetch_add(1, Ordering::Relaxed);
        let mut resp = Response::new(super::super::RespBody::empty());
        *resp.status_mut() = StatusCode::NOT_MODIFIED;
        resp.headers_mut().insert(ETAG, etag_hv);
        resp.headers_mut().insert(CACHE_CONTROL, cc);
        resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
        return resp;
    }
    let mut resp = Response::new(super::super::RespBody::Full(Full::new(bytes)));
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut().insert(ETAG, etag_hv);
    resp.headers_mut().insert(CACHE_CONTROL, cc);
    resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}

#[derive(Debug, Clone, Copy)]
struct PmTileRoute<'a> {
    url: &'a str,
    path: &'a str,
    tms_id: &'a str,
    zs: &'a str,
    xs: &'a str,
    ys: &'a str,
    raw_query: &'a str,
    if_none_match: Option<&'a str>,
}

async fn handle_tile(
    engine: &Arc<TileEngine>,
    route: &PmTileRoute<'_>,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
) -> Result<super::super::Resp, TilerError> {
    let PmTileRoute { url, path, tms_id, zs, xs, ys, raw_query, if_none_match } = *route;
    require_pmtiles_tms(tms_id)?;
    let (Some(z), Some(x), Some((y, scale_opt, ext_opt))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    else {
        return Err(TilerError::BadRequest(format!("invalid tile coordinate z={zs} x={xs} y={ys}")));
    };
    if let Some(sc) = scale_opt && !(1..=4).contains(&sc) {
        return Err(TilerError::BadRequest(format!("invalid tile scale @{sc}x (expected 1..=4)")));
    }
    if !pq.buffer.is_finite() || pq.buffer < 0.0 || pq.buffer > 256.0 {
        return Err(TilerError::BadRequest(format!("buffer {} out of allowed range 0..=256", pq.buffer)));
    }

    let pmtiles = &engine.tiler.pmtiles;
    let color_formula = pq.parse_color_formula()?;
    let custom_cmap = pq
        .custom_colormap_json
        .as_deref()
        .map(|j| CustomColormap::parse_opt(j, !pq.rescale.is_empty(), pq.colormap_type_linear))
        .transpose()
        .map_err(TilerError::BadRequest)?
        .flatten();

    for attempt in 0..2 {
        let archive = match open_pmtiles(&engine.store, pmtiles, url).await {
            Ok(a) => a,
            Err(e) if attempt == 0 && is_source_changed(&e) => continue,
            Err(e) => return Err(e),
        };
        if !archive.header.tile_within_bounds(z, x, y) {
            return Err(TilerError::NotFound(format!(
                "tile {z}/{x}/{y} is outside PMTiles archive zoom range ({}..={}) or bounds",
                archive.header.min_zoom, archive.header.max_zoom
            )));
        }

        let cache_key = format!("{path}?{raw_query}#{}", archive.validator);

        // 1. Zero-decode pass-through fast path (re-evaluated per archive on retry so format
        //    changes such as PNG -> JPEG on a .png request fall back to decoded re-encoding).
        if can_zero_decode_passthrough(&archive, scale_opt, ext_opt, pq, pp) {
            let ct = archive
                .header
                .tile_type
                .content_type()
                .ok_or_else(|| TilerError::NotImplemented("unsupported PMTiles tile_type".into()))?;
            let rendered = engine
                .tile_cache
                .get_or_render(cache_key, || {
                    let arch = Arc::clone(&archive);
                    async move {
                        let bytes = fetch_passthrough_tile(pmtiles, &arch, z, x, y).await?;
                        engine.stats.passthrough_hits.fetch_add(1, Ordering::Relaxed);
                        Ok((bytes, ct))
                    }
                })
                .await;
            if let Err(ref e) = rendered
                && attempt == 0
                && is_source_changed(e)
            {
                pmtiles
                    .archive_cache
                    .remove_if_same(engine.store.store_id(), url.trim(), &archive);
                continue;
            }
            return finish_cached_tile(
                engine,
                rendered,
                &PmTileCacheMeta {
                    validator: &archive.validator,
                    tms_id,
                    z,
                    x,
                    y,
                    scale_opt,
                    if_none_match,
                },
                pq,
            );
        }

        // 2. Decode -> BandSource -> cogzilla-kernel / cogzilla-gpu rendering path
        let _ = tile_type_image_hint(archive.header.tile_type)?;
        let terrain_encoding = match pp.terrain_encoding {
            Some(enc) => Some(enc),
            None => match archive.metadata(pmtiles).await {
                Ok(m) => m.terrain_encoding,
                Err(ref e) if attempt == 0 && is_source_changed(e) => {
                    pmtiles
                        .archive_cache
                        .remove_if_same(engine.store.store_id(), url.trim(), &archive);
                    continue;
                }
                Err(e) => return Err(e),
            },
        };
        if let Some(ref alg_name) = pq.algorithm
            && let Some(def) = cogzilla_tiler::algorithms::lookup_algorithm(alg_name)
            && def.kind == cogzilla_tiler::algorithms::AlgorithmKind::Dem
            && terrain_encoding.is_none()
        {
            return Err(TilerError::BadRequest(format!(
                "algorithm '{alg_name}' requires terrain PMTiles encoding ('terrarium' or 'terrainrgb' in archive metadata or ?terrain_encoding=)"
            )));
        }

        let req_ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
        let (base_fmt, content_type) =
            parse_ext_format(req_ext, pq.webp_quality, pq.jpeg_quality)?;
        let use_terrain_decode = terrain_encoding.is_some()
            && (pq.algorithm.is_some()
                || !pq.rescale.is_empty()
                || pq.colormap_explicit
                || pq.custom_colormap_json.is_some()
                || pq.expr_raw.is_some()
                || matches!(base_fmt, OutputFormat::RawF32 | OutputFormat::Npy)
                || content_type == GEOTIFF_CONTENT_TYPE);

        let render_params = PmTilesRenderParams {
            z, x, y, scale_opt,
            has_explicit_ts: has_explicit_tilesize(pq),
            requested_tile_size: pq.tile_size,
            max_ts: crate::config::Config::global().max_tilesize,
            buffer: pq.buffer,
            resample: pq.resample,
            nodata: pq.nodata,
            return_mask: pq.return_mask,
            algorithm: pq.algorithm.as_deref(),
            expr_raw: pq.expr_raw.as_deref(),
            terrain_encoding,
            use_terrain_decode,
            color_formula: color_formula.as_ref(),
            custom_cmap: custom_cmap.as_ref(),
        };

        let rendered = engine
            .tile_cache
            .get_or_render(cache_key, || {
                let arch = Arc::clone(&archive);
                let params = &render_params;
                async move {
                    let out = render_pmtiles_decoded(
                        pmtiles,
                        engine.gpu.as_deref(),
                        &engine.stats,
                        engine.tiler.cpu_render_semaphore(),
                        &arch,
                        params,
                        |data_bands, sample_type| {
                            let style = crate::http::band_request::build_render_style(pq, data_bands, sample_type)?;
                            let eff_fmt = geotiff_render_format(base_fmt, content_type, pq, None, &style, sample_type, false);
                            if !matches!(
                                eff_fmt,
                                OutputFormat::RawF32
                                    | OutputFormat::RawF64
                                    | OutputFormat::Npy
                                    | OutputFormat::NpyF64
                            ) {
                                match style {
                                    cogzilla_tiler::RenderStyle::MultiBand { .. } => {
                                        return Err(TilerError::BadRequest(
                                            "multi-band bidx (2 or 4..=15 bands) is only supported for numeric .tif, .npy, or .f32 output"
                                                .into(),
                                        ));
                                    }
                                    cogzilla_tiler::RenderStyle::ExprMulti { .. } => {
                                        return Err(TilerError::BadRequest(
                                            "multi-expression output (2 or 4..=15 expressions) is only supported for numeric .tif, .npy, or .f32 output"
                                                .into(),
                                        ));
                                    }
                                    _ => {}
                                }
                            }
                            let bands = crate::http::band_request::build_band_request_from_style(&style)?;
                            Ok((bands, eff_fmt))
                        },
                    )
                    .await?;
                    let final_bytes = finalize_pmtiles_output(
                        out.raw_bytes, content_type, out.eff_fmt, out.out_dim, out.bbox_3857, pq,
                    );
                    Ok((final_bytes, content_type))
                }
            })
            .await;

        if let Err(ref e) = rendered
            && attempt == 0
            && is_source_changed(e)
        {
            pmtiles
                .archive_cache
                .remove_if_same(engine.store.store_id(), url.trim(), &archive);
            continue;
        }

        return finish_cached_tile(
            engine,
            rendered,
            &PmTileCacheMeta {
                validator: &archive.validator,
                tms_id,
                z,
                x,
                y,
                scale_opt,
                if_none_match,
            },
            pq,
        );
    }
    unreachable!("tile handler loop returns on attempt 0 or 1")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query;
    use crate::http::router::handle_request;
    use crate::tile_cache::CachedTile;
    use cogzilla_tiler::deps::pmtiles::{PmTilesBuilder, PmTilesMetadata, TerrainEncoding, TileType};
    use cogzilla_tiler::encode::encode_rgba_output;
    use http_body_util::BodyExt;
    use hyper::Request;
    use hyper::header::ALLOW;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempPmTiles {
        path: PathBuf,
    }

    impl TempPmTiles {
        fn write(tag: &str, bytes: &[u8]) -> Self {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cogzilla_pmtiles_routes_{tag}_{}_{seq}.pmtiles",
                std::process::id()
            ));
            std::fs::write(&path, bytes).expect("write temp pmtiles");
            Self { path }
        }

        fn url(&self) -> &str {
            self.path.to_str().expect("utf-8 temp path")
        }
    }

    impl Drop for TempPmTiles {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn solid_rgba_png(dim: usize, rgba: [u8; 4]) -> Vec<u8> {
        let mut pixels = Vec::with_capacity(dim * dim * 4);
        for _ in 0..(dim * dim) {
            pixels.extend_from_slice(&rgba);
        }
        encode_rgba_output(dim, dim, &pixels, OutputFormat::Png, true).to_vec()
    }

    async fn send_req(
        engine: &Arc<TileEngine>,
        method: Method,
        uri: &str,
        if_none_match: Option<&str>,
    ) -> (StatusCode, hyper::HeaderMap, Bytes) {
        let mut builder = Request::builder().method(method).uri(uri);
        if let Some(inm) = if_none_match {
            builder = builder.header("if-none-match", inm);
        }
        let req = builder.body(Full::new(Bytes::new())).expect("build request");
        let resp = handle_request(Arc::clone(engine), req)
            .await
            .expect("handle_request");
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = resp
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        (status, headers, body)
    }

    #[test]
    fn require_pmtiles_tms_accepts_web_mercator_and_rejects_others() {
        assert!(require_pmtiles_tms("WebMercatorQuad").is_ok());

        let err_other = require_pmtiles_tms("WorldCRS84Quad").unwrap_err();
        match err_other {
            TilerError::BadRequest(msg) => {
                assert!(msg.contains("only support WebMercatorQuad"), "unexpected msg: {msg}");
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }

        let err_unknown = require_pmtiles_tms("NonExistentQuad99").unwrap_err();
        match err_unknown {
            TilerError::BadRequest(msg) => {
                assert!(msg.contains("is not supported"), "unexpected msg: {msg}");
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    #[test]
    fn attach_optional_meta_respects_include_name_and_skips_none() {
        let meta = PmTilesMetadata {
            name: Some("My Archive".into()),
            description: Some("Synthetic description".into()),
            attribution: Some("Test Attribution".into()),
            vector_layers: Some(json!([{"id": "roads"}])),
            ..PmTilesMetadata::default()
        };

        let mut with_name = json!({"driver": "PMTiles"});
        attach_optional_meta(&mut with_name, &meta, true);
        assert_eq!(with_name["name"], json!("My Archive"));
        assert_eq!(with_name["description"], json!("Synthetic description"));
        assert_eq!(with_name["attribution"], json!("Test Attribution"));
        assert_eq!(with_name["vector_layers"], json!([{"id": "roads"}]));

        let mut without_name = json!({"name": "fallback"});
        attach_optional_meta(&mut without_name, &meta, false);
        assert_eq!(without_name["name"], json!("fallback"));
        assert_eq!(without_name["description"], json!("Synthetic description"));
        assert_eq!(without_name["attribution"], json!("Test Attribution"));
        assert_eq!(without_name["vector_layers"], json!([{"id": "roads"}]));

        let empty_meta = PmTilesMetadata::default();
        let mut untouched = json!({"driver": "PMTiles"});
        attach_optional_meta(&mut untouched, &empty_meta, true);
        assert_eq!(untouched, json!({"driver": "PMTiles"}));
    }

    #[test]
    fn has_explicit_tilesize_detects_all_size_and_scale_keys() {
        for qs in ["tile_size=512", "tilesize=256", "size=128", "scale=2"] {
            let pq = parse_query(Some(qs));
            assert!(has_explicit_tilesize(&pq), "expected true for '{qs}'");
        }
        for qs in ["", "url=foo.pmtiles", "buffer=4&rescale=0,255"] {
            let pq = parse_query((!qs.is_empty()).then_some(qs));
            assert!(!has_explicit_tilesize(&pq), "expected false for '{qs}'");
        }
    }

    #[tokio::test]
    async fn can_zero_decode_passthrough_checks_format_and_all_disqualifiers() {
        let mut png_builder = PmTilesBuilder::new(TileType::Png);
        png_builder.add_tile(0, 0, 0, solid_rgba_png(2, [10, 20, 30, 255])).unwrap();
        let png_file = TempPmTiles::write("passthrough_png", &png_builder.build().unwrap());

        let mut mvt_builder = PmTilesBuilder::new(TileType::Mvt);
        mvt_builder.add_tile(0, 0, 0, vec![0x1a, 0x00]).unwrap();
        let mvt_file = TempPmTiles::write("passthrough_mvt", &mvt_builder.build().unwrap());

        let engine = TileEngine::new(0);
        let png_arch = open_pmtiles(&engine.store, &engine.tiler.pmtiles, png_file.url())
            .await
            .unwrap();
        let mvt_arch = open_pmtiles(&engine.store, &engine.tiler.pmtiles, mvt_file.url())
            .await
            .unwrap();

        let empty_pq = parse_query(None);
        let default_pp = PmTilesParams::default();

        // Allowed passthrough cases
        assert!(can_zero_decode_passthrough(&png_arch, None, None, &empty_pq, &default_pp));
        assert!(can_zero_decode_passthrough(&png_arch, Some(1), Some("png"), &empty_pq, &default_pp));
        assert!(can_zero_decode_passthrough(&png_arch, None, Some("PNG"), &empty_pq, &default_pp));
        assert!(can_zero_decode_passthrough(
            &png_arch,
            None,
            None,
            &parse_query(Some("format=png")),
            &default_pp
        ));
        assert!(can_zero_decode_passthrough(&mvt_arch, None, None, &empty_pq, &default_pp));
        assert!(can_zero_decode_passthrough(&mvt_arch, None, Some("pbf"), &empty_pq, &default_pp));
        assert!(can_zero_decode_passthrough(&mvt_arch, None, Some("mvt"), &empty_pq, &default_pp));

        // Mismatched format
        assert!(!can_zero_decode_passthrough(&png_arch, None, Some("webp"), &empty_pq, &default_pp));
        assert!(!can_zero_decode_passthrough(
            &png_arch,
            None,
            None,
            &parse_query(Some("format=jpeg")),
            &default_pp
        ));

        // Scale != 1 disqualifies passthrough
        assert!(!can_zero_decode_passthrough(&png_arch, Some(2), Some("png"), &empty_pq, &default_pp));

        // Terrain encoding param disqualifies passthrough
        let terrain_pp = PmTilesParams {
            terrain_encoding: Some(TerrainEncoding::Terrarium),
            ..PmTilesParams::default()
        };
        assert!(!can_zero_decode_passthrough(&png_arch, None, Some("png"), &empty_pq, &terrain_pp));

        // Each query-level processing option disqualifies passthrough
        let disqualifying_queries = [
            "tile_size=256",
            "tilesize=256",
            "size=256",
            "scale=1",
            "buffer=4",
            "algorithm=hillshade",
            "expression=b1*2",
            "rescale=0,255",
            "colormap_name=viridis",
            "colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D",
            "color_formula=Gamma%20R%201.5",
            "nodata=0",
            "unscale=true",
            "bidx=1",
            "return_mask=false",
            "resampling=bilinear",
            "reproject=cubic",
        ];
        for qs in disqualifying_queries {
            let pq = parse_query(Some(qs));
            assert!(
                !can_zero_decode_passthrough(&png_arch, None, Some("png"), &pq, &default_pp),
                "query '{qs}' should disqualify zero-decode passthrough"
            );
        }
    }

    #[tokio::test]
    async fn cached_resp_with_etag_and_finish_cached_tile_handle_200_304_and_errors() {
        let engine = TileEngine::new(0);
        let pq = parse_query(None);
        let payload = Bytes::from_static(b"synthetic-tile-bytes");

        let make_cached = |bytes: Bytes| CachedTile {
            bytes,
            content_type: "image/png",
            etag: None,
            has_failed_assets: false,
            extra_headers: Arc::from([]),
        };

        let meta_200 = PmTileCacheMeta {
            validator: "etag-v1",
            tms_id: "WebMercatorQuad",
            z: 1,
            x: 0,
            y: 0,
            scale_opt: None,
            if_none_match: None,
        };
        let resp_200 = finish_cached_tile(&engine, Ok(make_cached(payload.clone())), &meta_200, &pq).unwrap();
        assert_eq!(resp_200.status(), StatusCode::OK);
        assert_eq!(resp_200.headers().get(CONTENT_TYPE).unwrap(), "image/png");
        assert_eq!(resp_200.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(), "*");
        assert!(resp_200.headers().contains_key(CACHE_CONTROL));
        let etag = resp_200.headers().get(ETAG).unwrap().to_str().unwrap().to_owned();
        let body_200 = resp_200.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(body_200, payload);
        assert_eq!(engine.stats.tiles_served.load(Ordering::Relaxed), 1);
        assert_eq!(engine.stats.http_304_not_modified.load(Ordering::Relaxed), 0);

        // Matching If-None-Match -> 304 Not Modified with empty body
        let meta_304 = PmTileCacheMeta { if_none_match: Some(&etag), ..meta_200 };
        let resp_304 = finish_cached_tile(&engine, Ok(make_cached(payload.clone())), &meta_304, &pq).unwrap();
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(resp_304.headers().get(ETAG).unwrap(), etag.as_str());
        assert_eq!(resp_304.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(), "*");
        let body_304 = resp_304.into_body().collect().await.unwrap().to_bytes();
        assert!(body_304.is_empty());
        assert_eq!(engine.stats.tiles_served.load(Ordering::Relaxed), 2);
        assert_eq!(engine.stats.http_304_not_modified.load(Ordering::Relaxed), 1);

        // Non-matching If-None-Match -> 200 OK without incrementing 304 counter
        let meta_miss = PmTileCacheMeta { if_none_match: Some("\"different\""), ..meta_200 };
        let resp_miss = finish_cached_tile(&engine, Ok(make_cached(payload)), &meta_miss, &pq).unwrap();
        assert_eq!(resp_miss.status(), StatusCode::OK);
        assert_eq!(engine.stats.http_304_not_modified.load(Ordering::Relaxed), 1);

        // Error propagates without incrementing tiles_served
        let before = engine.stats.tiles_served.load(Ordering::Relaxed);
        let err = finish_cached_tile(&engine, Err(EngineError::NotFound("missing".into())), &meta_200, &pq)
            .unwrap_err();
        assert!(matches!(err, TilerError::NotFound(_)));
        assert_eq!(engine.stats.tiles_served.load(Ordering::Relaxed), before);
    }

    #[tokio::test]
    async fn handle_rejects_non_get_query_errors_encoding_error_and_unknown_routes() {
        let engine = Arc::new(TileEngine::new(0));

        // Non-GET -> 405 with Allow: GET, HEAD
        let (status, headers, _) = send_req(&engine, Method::POST, "/pmtiles/info", None).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(headers.get(ALLOW).unwrap(), "GET, HEAD");

        // Invalid numeric query parameter -> 422 Unprocessable Entity (unified with /cog, /stac, /zarr, #1682)
        let (status, _, _) = send_req(&engine, Method::GET, "/pmtiles/info?buffer=notanumber", None).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

        // Invalid terrain_encoding -> 400 Bad Request
        let (status, _, body) = send_req(&engine, Method::GET, "/pmtiles/info?terrain_encoding=bogus", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            std::str::from_utf8(&body).unwrap().contains("terrain_encoding"),
            "expected terrain_encoding error message"
        );

        // Unknown PMTiles sub-route -> 404 Not Found
        let (status, _, _) = send_req(&engine, Method::GET, "/pmtiles/no/such/route", None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn handle_bounds_tilejson_wmts_and_map_html_end_to_end() {
        let mut png_builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
            "name": "test-raster",
            "description": "synthetic png archive",
            "attribution": "cogzilla-tests",
            "bounds": [-10.0, 40.0, 10.0, 55.0],
            "center": [0.0, 47.5, 2]
        }));
        png_builder.add_tile(1, 0, 0, solid_rgba_png(4, [20, 40, 60, 255])).unwrap();
        png_builder.add_tile(3, 4, 2, solid_rgba_png(4, [20, 40, 60, 255])).unwrap();
        let png_file = TempPmTiles::write("routes_meta_png", &png_builder.build().unwrap());

        let mut mvt_builder = PmTilesBuilder::new(TileType::Mvt).with_metadata(json!({
            "name": "test-vector",
            "vector_layers": [{"id": "buildings", "fields": {}}]
        }));
        mvt_builder.add_tile(0, 0, 0, vec![0x1a, 0x00]).unwrap();
        let mvt_file = TempPmTiles::write("routes_meta_mvt", &mvt_builder.build().unwrap());

        let engine = Arc::new(TileEngine::new(0));
        let png_url = png_file.url();
        let mvt_url = mvt_file.url();

        // /pmtiles/bounds (default CRS84 and reprojected EPSG:3857)
        let (status, _, body) = send_req(&engine, Method::GET, &format!("/pmtiles/bounds?url={png_url}"), None).await;
        assert_eq!(status, StatusCode::OK);
        let bounds_doc: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(bounds_doc["bounds"], json!([-10.0, 40.0, 10.0, 55.0]));

        let (status, _, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/bounds?url={png_url}&crs=EPSG:3857"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let bounds_3857: Value = serde_json::from_slice(&body).unwrap();
        assert!(bounds_3857["bounds"][0].as_f64().unwrap() < -1_000_000.0);

        // /pmtiles/tilejson.json and explicit TMS
        for uri in [
            format!("/pmtiles/tilejson.json?url={png_url}"),
            format!("/pmtiles/WebMercatorQuad/tilejson.json?url={png_url}"),
        ] {
            let (status, _, body) = send_req(&engine, Method::GET, &uri, None).await;
            assert_eq!(status, StatusCode::OK, "GET {uri}");
            let tj: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(tj["tilejson"], json!("3.0.0"));
            assert_eq!(tj["name"], json!("test-raster"));
            assert_eq!(tj["description"], json!("synthetic png archive"));
            assert_eq!(tj["attribution"], json!("cogzilla-tests"));
            assert_eq!(tj["minzoom"], json!(1));
            assert_eq!(tj["maxzoom"], json!(3));
            let tile_tpl = tj["tiles"][0].as_str().unwrap();
            assert!(tile_tpl.contains("/pmtiles/tiles/WebMercatorQuad/{z}/{x}/{y}"), "tile_tpl={tile_tpl}");
        }

        // MVT tilejson defaults tile template to .mvt and includes vector_layers
        let (status, _, body) =
            send_req(&engine, Method::GET, &format!("/pmtiles/tilejson.json?url={mvt_url}"), None).await;
        assert_eq!(status, StatusCode::OK);
        let mvt_tj: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(mvt_tj["vector_layers"][0]["id"], json!("buildings"));
        assert!(
            mvt_tj["tiles"][0].as_str().unwrap().contains("{y}.mvt"),
            "expected .mvt in MVT tilejson template: {}",
            mvt_tj["tiles"][0]
        );

        // Unsupported TMS on tilejson, WMTS, map.html -> 400
        for bad_uri in [
            format!("/pmtiles/WorldCRS84Quad/tilejson.json?url={png_url}"),
            format!("/pmtiles/WorldCRS84Quad/WMTSCapabilities.xml?url={png_url}"),
            format!("/pmtiles/WorldCRS84Quad/map.html?url={png_url}"),
        ] {
            let (status, _, _) = send_req(&engine, Method::GET, &bad_uri, None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "expected 400 for {bad_uri}");
        }

        // WMTSCapabilities.xml rejects inverted minzoom > maxzoom (#1682)
        let (status, _, _) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/WMTSCapabilities.xml?url={png_url}&minzoom=3&maxzoom=1&tile_scale=2"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

        // WMTSCapabilities.xml with valid minzoom/maxzoom and tile_scale=2
        let (status, headers, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/WMTSCapabilities.xml?url={png_url}&minzoom=1&maxzoom=3&tile_scale=2"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "application/xml");
        let xml = std::str::from_utf8(&body).unwrap();
        assert!(xml.contains("<Capabilities"));
        assert!(xml.contains("test-raster"));
        assert!(xml.contains("@2x.png"), "expected @2x.png in WMTS XML: {xml}");

        // map.html embeds the tilejson URL with query string
        let (status, headers, body) =
            send_req(&engine, Method::GET, &format!("/pmtiles/map.html?url={png_url}"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "text/html; charset=utf-8");
        let html = std::str::from_utf8(&body).unwrap();
        assert!(html.contains("/pmtiles/WebMercatorQuad/tilejson.json?url="));
    }

    #[tokio::test]
    async fn handle_tile_validation_passthrough_304_and_decoded_paths() {
        let tile_png = solid_rgba_png(4, [100, 150, 200, 255]);
        let mut builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
            "name": "tile-path-test"
        }));
        builder.add_tile(1, 0, 0, tile_png.clone()).unwrap();
        let file = TempPmTiles::write("routes_tile", &builder.build().unwrap());
        let url = file.url();
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

        // Validation errors -> 400
        for bad_uri in [
            format!("/pmtiles/tiles/bad/0/0.png?url={url}"),
            format!("/pmtiles/tiles/1/0/notay.png?url={url}"),
            format!("/pmtiles/tiles/1/0/0@5x.png?url={url}"),
            format!("/pmtiles/tiles/1/0/0@0x.png?url={url}"),
            format!("/pmtiles/tiles/WorldCRS84Quad/1/0/0.png?url={url}"),
        ] {
            let (status, _, _) = send_req(&engine, Method::GET, &bad_uri, None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "expected 400 for {bad_uri}");
        }

        // Direct handle_tile guard for out-of-range / non-finite buffer -> BadRequest
        for bad_buf in [-1.0_f32, 300.0_f32, f32::NAN] {
            let mut bad_pq = parse_query(None);
            bad_pq.buffer = bad_buf;
            let err_buf = handle_tile(
                &engine,
                &PmTileRoute {
                    url,
                    path: "/pmtiles/tiles/1/0/0.png",
                    tms_id: "WebMercatorQuad",
                    zs: "1",
                    xs: "0",
                    ys: "0.png",
                    raw_query: "",
                    if_none_match: None,
                },
                &bad_pq,
                &PmTilesParams::default(),
            )
            .await
            .unwrap_err();
            assert!(matches!(err_buf, TilerError::BadRequest(_)), "expected BadRequest for buffer={bad_buf}");
        }

        // Outside archive zoom range -> 404
        let (status, _, _) = send_req(&engine, Method::GET, &format!("/pmtiles/tiles/5/0/0.png?url={url}"), None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // Zero-decode passthrough fast path -> exact bytes, ETag, passthrough_hits == 1
        let tile_uri = format!("/pmtiles/tiles/1/0/0.png?url={url}");
        let (status, headers, body) = send_req(&engine, Method::GET, &tile_uri, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "image/png");
        assert_eq!(body.as_ref(), tile_png.as_slice());
        assert_eq!(engine.stats.passthrough_hits.load(Ordering::Relaxed), 1);
        assert_eq!(engine.stats.tiles_served.load(Ordering::Relaxed), 1);
        let etag = headers.get(ETAG).unwrap().to_str().unwrap().to_owned();

        // Repeat with matching If-None-Match -> 304 Not Modified
        let (status, _, body_304) = send_req(&engine, Method::GET, &tile_uri, Some(&etag)).await;
        assert_eq!(status, StatusCode::NOT_MODIFIED);
        assert!(body_304.is_empty());
        assert_eq!(engine.stats.http_304_not_modified.load(Ordering::Relaxed), 1);

        // Decoded path: DEM algorithm without terrain_encoding -> 400
        let (status, _, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/tiles/1/0/0.png?url={url}&algorithm=hillshade"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(std::str::from_utf8(&body).unwrap().contains("requires terrain PMTiles encoding"));

        // Decoded path: multi-band bidx (comma-separated and repeated query params) on PNG -> 400
        for bidx_qs in ["bidx=1,2", "bidx=1&bidx=2"] {
            let (status, _, body) = send_req(
                &engine,
                Method::GET,
                &format!("/pmtiles/tiles/1/0/0.png?url={url}&{bidx_qs}"),
                None,
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "expected 400 for {bidx_qs}");
            assert!(
                std::str::from_utf8(&body).unwrap().contains("multi-band bidx"),
                "expected multi-band bidx error for {bidx_qs}, got {:?}",
                std::str::from_utf8(&body)
            );
        }

        // Decoded path: multi-expression on PNG -> 400
        let (status, _, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/tiles/1/0/0.png?url={url}&expression=b1;b2"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(std::str::from_utf8(&body).unwrap().contains("multi-expression output"));

        // Decoded path: rescale=0,255 -> 200 OK with valid PNG bytes
        let (status, headers, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/tiles/1/0/0.png?url={url}&rescale=0,255"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "image/png");
        assert!(body.starts_with(b"\x89PNG"));
    }

    #[tokio::test]
    async fn handle_point_validation_and_terrarium_elevation_sampling() {
        // Terrarium elevation = (R * 256 + G + B / 256) - 32768.
        // R=128, G=100, B=0 => 32768 + 100 - 32768 = 100.0 m.
        let terrain_png = solid_rgba_png(4, [128, 100, 0, 255]);
        let mut builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
            "name": "terrarium-dem",
            "terrain_encoding": "terrarium"
        }));
        builder.add_tile(1, 0, 0, terrain_png).unwrap();
        let file = TempPmTiles::write("routes_point", &builder.build().unwrap());
        let url = file.url();
        let engine = Arc::new(TileEngine::new(0));

        // Malformed coordinate -> 400
        let (status, _, _) = send_req(&engine, Method::GET, &format!("/pmtiles/point/not-a-coord?url={url}"), None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // Latitude beyond WebMercator limits -> 404
        let (status, _, _) = send_req(&engine, Method::GET, &format!("/pmtiles/point/0,89.9?url={url}"), None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // Valid point inside z=1, x=0, y=0 (lon in [-180, 0], lat in [0, 85.05])
        let (status, _, body) =
            send_req(&engine, Method::GET, &format!("/pmtiles/point/-90,45?url={url}"), None).await;
        assert_eq!(status, StatusCode::OK);
        let pt: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt["coordinates"], json!([-90.0, 45.0]));
        assert_eq!(pt["band_names"], json!(["b1"]));
        assert_eq!(pt["band_descriptions"], json!(["elevation_m"]));
        assert_eq!(pt["zoom"], json!(1));
        let elev = pt["values"][0].as_f64().expect("finite elevation");
        assert!((elev - 100.0).abs() < 1e-3, "expected ~100.0m, got {elev}");
    }

    #[tokio::test]
    async fn handle_tile_serves_z30_tile_with_tight_e7_bounds() {
        let tile_png = solid_rgba_png(4, [42, 84, 126, 255]);
        let mut builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
            "name": "z30-tight-bounds-test"
        }));
        let (z, x, y) = (30u8, 536_870_912u32, 536_870_912u32);
        builder.add_tile(z, x, y, tile_png.clone()).unwrap();
        let file = TempPmTiles::write("routes_tile_z30_tight_bounds", &builder.build().unwrap());
        let url = file.url();
        let engine = Arc::new(TileEngine::new(0));

        // Stored z30 tile with tight E7-rounded bounds must return 200 OK with exact bytes.
        let (status, headers, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/tiles/{z}/{x}/{y}.png?url={url}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "image/png");
        assert_eq!(body.as_ref(), tile_png.as_slice());

        // Adjacent boundary-touching z30 neighbor must still return 404 Not Found.
        let (status, _, _) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/tiles/{z}/{}/{y}.png?url={url}", x - 1),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn handle_point_rgb_rgba_mvt_and_filters_issue_1875() {
        // 1. Exact #1875 repro: 3-channel RGB PNG with [100, 150, 200] at 1/1/0, no terrain encoding.
        let mut rgb_px = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            rgb_px.extend_from_slice(&[100, 150, 200, 255]);
        }
        let rgb_png = encode_rgba_output(4, 4, &rgb_px, OutputFormat::Png, false).to_vec();
        let mut rgb_builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
            "name": "ordinary-rgb"
        }));
        rgb_builder.add_tile(1, 1, 0, rgb_png).unwrap();
        let rgb_file = TempPmTiles::write("routes_point_rgb_1875", &rgb_builder.build().unwrap());
        let rgb_url = rgb_file.url();
        let engine = Arc::new(TileEngine::new(0));

        // Plain RGB point query -> 200 OK with [100, 150, 200]
        let (status, _, body) =
            send_req(&engine, Method::GET, &format!("/pmtiles/point/45,30?url={rgb_url}"), None).await;
        assert_eq!(status, StatusCode::OK);
        let pt: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt["coordinates"], json!([45.0, 30.0]));
        assert_eq!(pt["values"], json!([100.0, 150.0, 200.0]));
        assert_eq!(pt["band_names"], json!(["b1", "b2", "b3"]));
        assert_eq!(pt["band_descriptions"], json!(["b1", "b2", "b3"]));
        assert_eq!(pt["zoom"], json!(1));

        // bidx filtering on RGB point
        let (status, _, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/point/45,30?url={rgb_url}&bidx=3&bidx=1"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let pt_bidx: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt_bidx["values"], json!([200.0, 100.0]));
        assert_eq!(pt_bidx["band_names"], json!(["b3", "b1"]));
        assert_eq!(pt_bidx["band_descriptions"], json!(["b3", "b1"]));

        // expression filtering on RGB point
        let (status, _, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/point/45,30?url={rgb_url}&expression=(b1%2Bb2%2Bb3)/3"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let pt_expr: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt_expr["values"], json!([150.0]));
        assert_eq!(pt_expr["band_names"], json!(["b1"]));
        assert_eq!(pt_expr["band_descriptions"], json!(["(b1+b2+b3)/3"]));

        // nodata filtering on RGB point
        let (status, _, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/point/45,30?url={rgb_url}&nodata=150"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let pt_nd: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt_nd["values"], json!([100.0, null, 200.0]));

        // Control: terrain_encoding=terrarium still returns elevation in meters
        let (status, _, body) = send_req(
            &engine,
            Method::GET,
            &format!("/pmtiles/point/45,30?url={rgb_url}&terrain_encoding=terrarium"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let pt_terr: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt_terr["band_names"], json!(["b1"]));
        assert_eq!(pt_terr["band_descriptions"], json!(["elevation_m"]));
        let elev = pt_terr["values"][0].as_f64().expect("finite elevation");
        assert!((elev - (-7017.21875)).abs() < 1e-3, "expected ~-7017.21875, got {elev}");

        // Point outside single-tile archive bounds -> 404 Not Found
        let (status, _, _) =
            send_req(&engine, Method::GET, &format!("/pmtiles/point/-90,45?url={rgb_url}"), None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // Interior sparse hole (1/0/0 absent inside bounds spanning 1/1/0 and 1/0/1) -> 204 No Content
        let mut sparse_builder = PmTilesBuilder::new(TileType::Png);
        let sparse_png = encode_rgba_output(4, 4, &rgb_px, OutputFormat::Png, false).to_vec();
        sparse_builder.add_tile(1, 1, 0, sparse_png.clone()).unwrap();
        sparse_builder.add_tile(1, 0, 1, sparse_png).unwrap();
        let sparse_file = TempPmTiles::write("routes_point_rgb_sparse_1875", &sparse_builder.build().unwrap());
        let sparse_url = sparse_file.url();
        let (status, _, _) =
            send_req(&engine, Method::GET, &format!("/pmtiles/point/-90,45?url={sparse_url}"), None).await;
        assert_eq!(status, StatusCode::NO_CONTENT);

        // 2. RGBA PNG with opaque left half and transparent right half
        let mut rgba_px = Vec::with_capacity(4 * 4 * 4);
        for _y in 0..4 {
            for x in 0..4 {
                if x < 2 {
                    rgba_px.extend_from_slice(&[10, 20, 30, 255]);
                } else {
                    rgba_px.extend_from_slice(&[10, 20, 30, 0]);
                }
            }
        }
        let rgba_png = encode_rgba_output(4, 4, &rgba_px, OutputFormat::Png, true).to_vec();
        let mut rgba_builder = PmTilesBuilder::new(TileType::Png);
        rgba_builder.add_tile(0, 0, 0, rgba_png).unwrap();
        let rgba_file = TempPmTiles::write("routes_point_rgba_1875", &rgba_builder.build().unwrap());
        let rgba_url = rgba_file.url();

        let (status, _, body) =
            send_req(&engine, Method::GET, &format!("/pmtiles/point/-90,0?url={rgba_url}"), None).await;
        assert_eq!(status, StatusCode::OK);
        let pt_opaque: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt_opaque["values"], json!([10.0, 20.0, 30.0]));
        assert_eq!(pt_opaque["band_names"], json!(["b1", "b2", "b3"]));

        let (status, _, body) =
            send_req(&engine, Method::GET, &format!("/pmtiles/point/90,0?url={rgba_url}"), None).await;
        assert_eq!(status, StatusCode::OK);
        let pt_trans: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt_trans["values"], json!([null, null, null]));
        assert_eq!(pt_trans["band_names"], json!(["b1", "b2", "b3"]));

        // 3. MVT vector archive -> 400 Bad Request
        let mut mvt_builder = PmTilesBuilder::new(TileType::Mvt);
        mvt_builder.add_tile(0, 0, 0, vec![0x1a, 0x00]).unwrap();
        let mvt_file = TempPmTiles::write("routes_point_mvt_1875", &mvt_builder.build().unwrap());
        let mvt_url = mvt_file.url();
        let (status, _, _) =
            send_req(&engine, Method::GET, &format!("/pmtiles/point/0,0?url={mvt_url}"), None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
}
