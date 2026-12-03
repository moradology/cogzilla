
use bytes::Bytes;
use cogzilla_tiler::deps::io::IoError;
use cogzilla_tiler::deps::kernel::{CustomColormap, OutputFormat, ResampleMode};
use cogzilla_tiler::deps::pmtiles::{TerrainEncoding, TileType};
use cogzilla_tiler::TilerError;
use cogzilla_tiler::pmtiles::{OpenedPmTiles, PmTilesRenderParams, PmTilesState, ext_matches_tile_type, fetch_passthrough_tile, is_source_changed, open_pmtiles, render_pmtiles_decoded, sample_pmtiles_point_elevation, tile_type_image_hint};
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
    if let Some(ref err_msg) = pp.encoding_error {
        return pmtiles_error_to_response(&TilerError::BadRequest(err_msg.clone()));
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
            handle_tile(engine, &PmTileRoute { url, path, tms_id: "WebMercatorQuad", zs, xs, ys, raw_query, if_none_match }, &pq, &pp).await
        }
        ["tiles", tms, zs, xs, ys] => {
            handle_tile(engine, &PmTileRoute { url, path, tms_id: tms, zs, xs, ys, raw_query, if_none_match }, &pq, &pp).await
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
    let archive = open_pmtiles(io, pmtiles, url).await?;
    match archive.metadata(pmtiles).await {
        Ok(meta) => Ok((archive, meta)),
        Err(e) if is_source_changed(&e) => {
            pmtiles.archive_cache.remove_entry(io.store_id(), url.trim());
            let fresh = open_pmtiles(io, pmtiles, url).await?;
            let meta = fresh.metadata(pmtiles).await?;
            Ok((fresh, meta))
        }
        Err(e) => Err(e),
    }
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
    let _archive = open_pmtiles(io, pmtiles, url).await?;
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
    let sample = sample_pmtiles_point_elevation(
        io, pmtiles, url, px, py, norm_lon, lat, pp.z, pp.terrain_encoding, pq.nodata,
    )
    .await?;
    let val_json = if sample.elevation.is_finite() { json!(sample.elevation) } else { Value::Null };
    let mut pt = json!({
        "coordinates": [px, py],
        "values": [val_json],
        "band_names": ["b1"],
        "band_descriptions": ["elevation_m"],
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
    let archive = open_pmtiles(&engine.store, pmtiles, url).await?;
    if !archive.header.tile_within_bounds(z, x, y) {
        return Err(TilerError::NotFound(format!(
            "tile {z}/{x}/{y} is outside PMTiles archive zoom range ({}..={}) or bounds",
            archive.header.min_zoom, archive.header.max_zoom
        )));
    }

    let cache_key = format!("{path}?{raw_query}#{}", archive.validator);

    // 1. Zero-decode pass-through fast path
    if can_zero_decode_passthrough(&archive, scale_opt, ext_opt, pq, pp) {
        let mut active_archive = archive;
        let ct = active_archive
            .header
            .tile_type
            .content_type()
            .ok_or_else(|| TilerError::NotImplemented("unsupported PMTiles tile_type".into()))?;
        let mut rendered = engine
            .tile_cache
            .get_or_render(cache_key, || {
                let arch = Arc::clone(&active_archive);
                async move {
                    let bytes = fetch_passthrough_tile(pmtiles, &arch, z, x, y).await?;
                    engine.stats.passthrough_hits.fetch_add(1, Ordering::Relaxed);
                    Ok((bytes, ct))
                }
            })
            .await;
        if let Err(EngineError::Io(ref io_e)) = rendered
            && matches!(io_e.root(), IoError::SourceChanged { .. })
        {
            pmtiles
                .archive_cache
                .remove_entry(engine.store.store_id(), url.trim());
            active_archive = open_pmtiles(&engine.store, pmtiles, url).await?;
            if !active_archive.header.tile_within_bounds(z, x, y) {
                return Err(TilerError::NotFound(format!(
                    "tile {z}/{x}/{y} is outside PMTiles archive zoom range ({}..={}) or bounds",
                    active_archive.header.min_zoom, active_archive.header.max_zoom
                )));
            }
            let fresh_ct = active_archive
                .header
                .tile_type
                .content_type()
                .ok_or_else(|| TilerError::NotImplemented("unsupported PMTiles tile_type".into()))?;
            let fresh_key = format!("{path}?{raw_query}#{}", active_archive.validator);
            rendered = engine
                .tile_cache
                .get_or_render(fresh_key, || {
                    let arch = Arc::clone(&active_archive);
                    async move {
                        let bytes = fetch_passthrough_tile(pmtiles, &arch, z, x, y).await?;
                        engine.stats.passthrough_hits.fetch_add(1, Ordering::Relaxed);
                        Ok((bytes, fresh_ct))
                    }
                })
                .await;
        }
        return finish_cached_tile(
            engine,
            rendered,
            &PmTileCacheMeta {
                validator: &active_archive.validator,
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
        None => archive.metadata(pmtiles).await?.terrain_encoding,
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

    let color_formula = pq.parse_color_formula()?;
    let custom_cmap = pq
        .custom_colormap_json
        .as_deref()
        .map(|j| CustomColormap::from_json_str_with_type(j, !pq.rescale.is_empty(), pq.colormap_type_linear))
        .transpose()
        .map_err(TilerError::BadRequest)?;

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

    let render_once = |arch: &Arc<OpenedPmTiles>| {
        let arch = Arc::clone(arch);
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
    };

    let mut active_archive = archive;
    let mut rendered = engine.tile_cache.get_or_render(cache_key, || render_once(&active_archive)).await;
    if let Err(EngineError::Io(ref io_e)) = rendered
        && matches!(io_e.root(), IoError::SourceChanged { .. })
    {
        pmtiles.archive_cache.remove_entry(engine.store.store_id(), url.trim());
        active_archive = open_pmtiles(&engine.store, pmtiles, url).await?;
        if !active_archive.header.tile_within_bounds(z, x, y) {
            return Err(TilerError::NotFound(format!(
                "tile {z}/{x}/{y} is outside PMTiles archive zoom range ({}..={}) or bounds",
                active_archive.header.min_zoom, active_archive.header.max_zoom
            )));
        }
        let fresh_key = format!("{path}?{raw_query}#{}", active_archive.validator);
        rendered = engine.tile_cache.get_or_render(fresh_key, || render_once(&active_archive)).await;
    }

    finish_cached_tile(engine, rendered, &PmTileCacheMeta { validator: &active_archive.validator, tms_id, z, x, y, scale_opt, if_none_match }, pq)
}
