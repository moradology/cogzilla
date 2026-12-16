use crate::engine::TileEngine;
use crate::http::format::{
    GEOTIFF_CONTENT_TYPE, ScientificJxlKind, geotiff_render_format, wants_scientific_jxl,
};
use crate::http::geo::reproject_wgs84_bounds;
use crate::http::ogc::apply_point_filters;
use crate::http::parsing::{
    apply_tilejson_overrides, parse_point_coord, parse_pq_ext_format, parse_tile_path,
    percent_decode, resolve_zoom_range,
};
use crate::http::pmtiles::{finalize_pmtiles_output, pmtiles_error_to_response};
use crate::http::query::{ParsedQuery, PmTilesParams};
use crate::http::request_helpers::plain_resp;
use crate::http::responses::{
    attach_tile_geo_headers, cache_control_header, cached_binary_response,
};
use crate::stats::{build_map_html, build_wmts_capabilities};
use bytes::Bytes;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::pmtiles::{
    OpenedPmTiles, PmTilesPointValues, PmTilesRenderParams, PmTilesState, ext_matches_tile_type,
    fetch_passthrough_tile, is_source_changed, open_pmtiles, render_pmtiles_decoded,
    sample_pmtiles_point, tile_type_image_hint,
};
use cogzilla_tiler::pmtiles::{TerrainEncoding, TileType};
use cogzilla_tiler::{OutputFormat, ResampleMode};
use hyper::{Method, StatusCode};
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
    let super::super::RequestCtx {
        engine,
        path,
        raw_query,
        host,
        if_none_match,
        ..
    } = ctx;
    if method != Method::GET {
        return crate::http::ogc::method_not_allowed_resp("GET, HEAD");
    }
    if let Some(err) = pq.errors.first() {
        return pmtiles_error_to_response(&TilerError::BadRequest(err.message.clone()));
    }
    let terrain_encoding = match pp.terrain_encoding.transpose() {
        Ok(value) => value,
        Err(msg) => return pmtiles_error_to_response(&TilerError::BadRequest(msg)),
    };
    let z = match pp.z.transpose() {
        Ok(value) => value,
        Err(msg) => return pmtiles_error_to_response(&TilerError::BadRequest(msg)),
    };
    if pq.unscale {
        return pmtiles_error_to_response(&TilerError::BadRequest(
            "unscale=true is not supported on /pmtiles (PMTiles tiles have no scale/offset metadata)".into(),
        ));
    }
    let url = pq.urls.last().map(String::as_str).unwrap_or("");
    let pmtiles = &engine.tiler.pmtiles;
    let res = match sub {
        ["info"] => handle_info(&engine.store, pmtiles, url, &pq, terrain_encoding, false).await,
        ["info.geojson"] => {
            handle_info(&engine.store, pmtiles, url, &pq, terrain_encoding, true).await
        }
        ["bounds"] => handle_bounds(&engine.store, pmtiles, url, &pq).await,
        ["tiles"] | ["tiles", _] => {
            handle_tileset(
                &engine.store,
                pmtiles,
                url,
                sub.get(1).copied(),
                host,
                raw_query,
                &pq,
            )
            .await
        }
        ["tilejson.json"] => {
            handle_tilejson(
                &engine.store,
                pmtiles,
                url,
                "WebMercatorQuad",
                host,
                raw_query,
                &pq,
            )
            .await
        }
        [tms, "tilejson.json"] => {
            handle_tilejson(&engine.store, pmtiles, url, tms, host, raw_query, &pq).await
        }
        ["WMTSCapabilities.xml"] => {
            handle_wmts(
                &engine.store,
                pmtiles,
                url,
                "WebMercatorQuad",
                host,
                raw_query,
                &pq,
            )
            .await
        }
        [tms, "WMTSCapabilities.xml"] => {
            handle_wmts(&engine.store, pmtiles, url, tms, host, raw_query, &pq).await
        }
        ["map.html"] => {
            handle_map_html(
                &engine.store,
                pmtiles,
                url,
                "WebMercatorQuad",
                host,
                raw_query,
            )
            .await
        }
        [tms, "map.html"] => {
            handle_map_html(&engine.store, pmtiles, url, tms, host, raw_query).await
        }
        ["tiles", zs, xs, ys] => {
            Box::pin(handle_tile(
                engine,
                &PmTileRoute {
                    url,
                    path,
                    tms_id: "WebMercatorQuad",
                    zs,
                    xs,
                    ys,
                    raw_query,
                    if_none_match,
                },
                &pq,
                terrain_encoding,
            ))
            .await
        }
        ["tiles", tms, zs, xs, ys] => {
            Box::pin(handle_tile(
                engine,
                &PmTileRoute {
                    url,
                    path,
                    tms_id: tms,
                    zs,
                    xs,
                    ys,
                    raw_query,
                    if_none_match,
                },
                &pq,
                terrain_encoding,
            ))
            .await
        }
        ["point", coords] => {
            handle_point(
                &engine.store,
                pmtiles,
                url,
                &percent_decode(coords),
                &pq,
                terrain_encoding,
                z,
            )
            .await
        }
        _ => Err(TilerError::NotFound(format!(
            "unknown PMTiles route {path}"
        ))),
    };
    match res {
        Ok(resp) => resp,
        Err(e) => pmtiles_error_to_response(&e),
    }
}

use crate::http::responses::json_ok;

fn require_pmtiles_tms(tms_id: &str) -> Result<(), TilerError> {
    if cogzilla_tiler::lookup_tms(tms_id).is_none() {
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

fn optional_meta(
    meta: &cogzilla_tiler::pmtiles::PmTilesMetadata,
    include_name: bool,
) -> Vec<(&'static str, Value)> {
    let mut fields = Vec::new();
    if include_name && let Some(ref name) = meta.name {
        fields.push(("name", json!(name)));
    }
    if let Some(ref desc) = meta.description {
        fields.push(("description", json!(desc)));
    }
    if let Some(ref attr) = meta.attribution {
        fields.push(("attribution", json!(attr)));
    }
    if let Some(ref layers) = meta.vector_layers {
        fields.push(("vector_layers", layers.clone()));
    }
    fields
}

async fn open_archive_and_metadata(
    io: &cogzilla_tiler::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
) -> Result<
    (
        Arc<OpenedPmTiles>,
        Arc<cogzilla_tiler::pmtiles::PmTilesMetadata>,
    ),
    TilerError,
> {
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
    io: &cogzilla_tiler::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
    pq: &ParsedQuery,
    terrain_encoding: Option<TerrainEncoding>,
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
        (
            wgs84,
            "http://www.opengis.net/def/crs/OGC/1.3/CRS84".to_string(),
        )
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
        "terrain_encoding": terrain_encoding.or(meta.terrain_encoding).map(TerrainEncoding::as_str),
        "clustered": archive.header.clustered,
        "addressed_tiles_count": archive.header.addressed_tiles_count,
        "tile_entries_count": archive.header.tile_entries_count,
        "tile_contents_count": archive.header.tile_contents_count,
        "crs": crs_uri,
        "driver": "PMTiles",
        "metadata": meta.raw,
    });
    for (key, value) in optional_meta(&meta, true) {
        info[key] = value;
    }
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
    io: &cogzilla_tiler::CogStore,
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
    Ok(json_ok(
        &crate::http::geo::bounds_document(bounds, pq.bounds_crs.as_ref()),
        "application/json",
    ))
}

// A vector archive only supports passthrough. Scaling is a raster operation.
fn metadata_format(native: TileType, pq: &ParsedQuery) -> Result<&str, TilerError> {
    let ext = pq
        .tile_format
        .as_deref()
        .or(pq.format_param.as_deref())
        .filter(|f| *f != "auto")
        .or_else(|| native.default_ext())
        .unwrap_or("png");
    if native == TileType::Mvt {
        if !ext_matches_tile_type(ext, native) || pq.tile_scale.unwrap_or(1) != 1 {
            return Err(TilerError::BadRequest(
                "vector PMTiles require mvt or pbf and tile_scale=1".into(),
            ));
        }
    } else if crate::api::representation::media_type(ext).is_none()
        || cogzilla_tiler::vector::VectorTileFormat::from_ext(ext).is_some()
    {
        return Err(TilerError::BadRequest(format!(
            "unsupported raster PMTiles format '{ext}'"
        )));
    }
    Ok(ext)
}

async fn handle_tileset(
    io: &cogzilla_tiler::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
    tms_id: Option<&str>,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::super::Resp, TilerError> {
    let id = tms_id.unwrap_or("WebMercatorQuad");
    require_pmtiles_tms(id)?;
    let (archive, meta) = open_archive_and_metadata(io, pmtiles, url).await?;
    let header = &archive.header;
    let ext = metadata_format(header.tile_type, pq)?;
    let (min, max) = resolve_zoom_range(header.min_zoom, header.max_zoom, pq.minzoom, pq.maxzoom);
    let doc = crate::api::ogc::tileset_with_default(
        &crate::api::ogc::OgcTilesetParams {
            host,
            forwarded_prefix: "",
            route_prefix: "pmtiles",
            tms_def: crate::http::ogc::lookup_tms_or_404(id)?,
            raw_query,
            bounds: Some(meta.bounds.unwrap_or_else(|| header.wgs84_bounds())),
            minzoom: Some(min),
            maxzoom: Some(max),
        },
        ext,
    );
    let doc = if tms_id.is_some() {
        doc
    } else {
        crate::api::ogc_docs::build_ogc_tilesets_list_doc([doc])
    };
    Ok(json_ok(&doc, "application/json"))
}

async fn handle_tilejson(
    io: &cogzilla_tiler::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::super::Resp, TilerError> {
    require_pmtiles_tms(tms_id)?;
    let (archive, meta) = open_archive_and_metadata(io, pmtiles, url).await?;
    let mut tj = crate::api::ogc_docs::build_tilejson_3(crate::api::ogc_docs::TileJsonSpec {
        name: Some(meta.name.as_deref().unwrap_or(url)),
        version: "1.0.0",
        tiles: Vec::new(),
        minzoom: i64::from(archive.header.min_zoom),
        maxzoom: i64::from(archive.header.max_zoom),
        bounds: meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds()),
        center: Some(meta.center.unwrap_or_else(|| archive.header.center())),
        extras: optional_meta(&meta, false),
    });
    let mut pq_tj = pq.clone();
    pq_tj.tile_format = Some(metadata_format(archive.header.tile_type, pq)?.to_owned());
    apply_tilejson_overrides(&mut tj, &pq_tj, host, "pmtiles", tms_id, raw_query);
    Ok(json_ok(&tj, "application/json"))
}

async fn handle_map_html(
    io: &cogzilla_tiler::CogStore,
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
    let qs = crate::api::representation::query_suffix(raw_query);
    let html = build_map_html(&format!("{origin}/pmtiles/{tms_id}/tilejson.json{qs}"));
    Ok(plain_resp(
        StatusCode::OK,
        Bytes::from(html),
        "text/html; charset=utf-8",
    ))
}

async fn handle_wmts(
    io: &cogzilla_tiler::CogStore,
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
    let (minzoom, maxzoom) = resolve_zoom_range(
        archive.header.min_zoom,
        archive.header.max_zoom,
        pq.minzoom,
        pq.maxzoom,
    );
    let tile_format = metadata_format(archive.header.tile_type, pq)?;
    let xml = build_wmts_capabilities(
        tms_id,
        minzoom,
        maxzoom,
        &crate::http::ogc::build_wmts_params(
            host,
            "pmtiles",
            meta.name.as_deref().unwrap_or(url),
            bounds,
            pq,
            tile_format,
            raw_query,
        ),
    );
    Ok(plain_resp(
        StatusCode::OK,
        Bytes::from(xml),
        "application/xml",
    ))
}

async fn handle_point(
    io: &cogzilla_tiler::CogStore,
    pmtiles: &PmTilesState,
    url: &str,
    coords: &str,
    pq: &ParsedQuery,
    terrain_encoding: Option<TerrainEncoding>,
    z: Option<u8>,
) -> Result<super::super::Resp, TilerError> {
    let Some((px, py)) = parse_point_coord(coords) else {
        return Err(TilerError::BadRequest(format!(
            "invalid point coordinate '{coords}', expected {{lon}},{{lat}}"
        )));
    };
    let (lon, lat) = pq
        .coord_crs
        .as_ref()
        .map_or((px, py), |c| c.to_lonlat_deg(px, py));
    let Some(norm_lon) = cogzilla_tiler::normalize_geographic_lon(lon)
        .filter(|_| lat.is_finite() && lat.abs() <= cogzilla_tiler::WEB_MERCATOR_MAX_LAT)
    else {
        return Err(TilerError::OutOfBounds(format!(
            "point ({px}, {py}) is outside WebMercator bounds"
        )));
    };
    let sample = sample_pmtiles_point(
        io,
        pmtiles,
        url,
        px,
        py,
        norm_lon,
        lat,
        z,
        terrain_encoding,
        pq.nodata,
    )
    .await?;
    let (values_json, band_names, band_descriptions): (Vec<Value>, Vec<String>, Vec<String>) =
        match sample.values {
            PmTilesPointValues::Elevation(elev) => (
                vec![if elev.is_finite() {
                    json!(elev)
                } else {
                    Value::Null
                }],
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
    let mut pt = crate::http::request_helpers::point_result_json(
        [px, py],
        values_json,
        band_names,
        band_descriptions,
    );
    pt["zoom"] = json!(sample.zoom);
    apply_point_filters(&mut pt, pq.expr_raw.as_deref(), &pq.bidx)?;
    Ok(json_ok(&pt, "application/json"))
}

fn passthrough_content_type(
    native: TileType,
    scale_opt: Option<u32>,
    output_ext: Option<&str>,
    pq: &ParsedQuery,
    terrain_encoding: Option<TerrainEncoding>,
) -> Option<&'static str> {
    if scale_opt.is_some_and(|s| s != 1)
        || pq.has_explicit_tile_size()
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
        || terrain_encoding.is_some()
        || pq.resample != ResampleMode::Nearest
        || pq.reproject != ResampleMode::Nearest
    {
        return None;
    }
    if output_ext.is_some_and(|ext| !ext_matches_tile_type(&ext.to_ascii_lowercase(), native)) {
        return None;
    }
    native.content_type()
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
    rendered: Result<crate::tile_cache::CachedTile, TilerError>,
    meta: &PmTileCacheMeta<'_>,
    pq: &ParsedQuery,
) -> Result<super::super::Resp, TilerError> {
    match rendered {
        Ok(cached) => {
            engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
            let mut resp = cached_binary_response(
                cached.bytes,
                cached.content_type,
                None,
                Some(meta.validator),
                cache_control_header().clone(),
                meta.if_none_match,
            )
            .map(super::super::RespBody::Full);
            attach_tile_geo_headers(
                &mut resp,
                meta.tms_id,
                meta.z,
                meta.x,
                meta.y,
                meta.scale_opt,
                pq,
            );
            Ok(resp)
        }
        Err(e) => Err(e),
    }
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
    terrain_encoding: Option<TerrainEncoding>,
) -> Result<super::super::Resp, TilerError> {
    let PmTileRoute {
        url,
        path,
        tms_id,
        zs,
        xs,
        ys,
        raw_query,
        if_none_match,
    } = *route;
    require_pmtiles_tms(tms_id)?;
    let Some((z, x, y, scale_opt, ext_opt)) = parse_tile_path(zs, xs, ys) else {
        return Err(TilerError::BadRequest(format!(
            "invalid tile coordinate z={zs} x={xs} y={ys}"
        )));
    };
    if let Some(sc) = scale_opt
        && !(1..=4).contains(&sc)
    {
        return Err(TilerError::BadRequest(format!(
            "invalid tile scale @{sc}x (expected 1..=4)"
        )));
    }
    // Omission and algorithm cropping can yield an effective buffer of zero.
    cogzilla_tiler::HalfPixels::from_f64(pq.buffer.into()).map_err(|msg| {
        TilerError::BadRequest(format!(
            "effective buffer {} out of range: {msg}",
            pq.buffer
        ))
    })?;

    let pmtiles = &engine.tiler.pmtiles;
    let color_formula = pq.parse_color_formula()?;
    let custom_cmap = pq
        .custom_colormap_json
        .as_deref()
        .map(|j| {
            cogzilla_tiler::plan::dims::parse_custom_colormap(
                j,
                !pq.rescale.is_empty(),
                cogzilla_tiler::plan::dims::colormap_json_kind(
                    pq.colormap_type_linear,
                    pq.colormap_space,
                ),
            )
        })
        .transpose()
        .map_err(|e| TilerError::BadRequest(e.to_string()))?
        .flatten();

    for attempt in 0..2 {
        let archive = match open_pmtiles(&engine.store, pmtiles, url).await {
            Ok(a) => a,
            Err(e) if attempt == 0 && is_source_changed(&e) => continue,
            Err(e) => return Err(e),
        };
        if !archive.header.tile_within_bounds(z, x, y) {
            return Err(TilerError::OutOfBounds(format!(
                "tile {z}/{x}/{y} is outside PMTiles archive zoom range ({}..={}) or bounds",
                archive.header.min_zoom, archive.header.max_zoom
            )));
        }

        let cache_key = format!("{path}?{raw_query}#{}", archive.validator);

        // 1. Zero-decode pass-through fast path (re-evaluated per archive on retry so format
        //    changes such as PNG -> JPEG on a .png request fall back to decoded re-encoding).
        let native = archive.header.tile_type;
        let native_quality = match native {
            TileType::Webp => pq.keys.iter().any(|k| k == "quality"),
            TileType::Jpeg => pq.webp_quality.is_some(),
            _ => false,
        };
        let requested_ext = ext_opt.or(pq.format_param.as_deref());
        let passthrough_ct =
            passthrough_content_type(native, scale_opt, requested_ext, pq, terrain_encoding);
        let output_ext = requested_ext.or_else(|| {
            native
                .default_ext()
                .filter(|_| passthrough_ct.is_some() && native_quality)
        });
        let rendered = if let Some(ct) = passthrough_ct.filter(|_| !native_quality) {
            engine
                .tile_cache
                .get_or_render(cache_key, || {
                    let arch = Arc::clone(&archive);
                    async move {
                        let bytes = fetch_passthrough_tile(pmtiles, &arch, z, x, y).await?;
                        engine
                            .stats
                            .passthrough_hits
                            .fetch_add(1, Ordering::Relaxed);
                        Ok((bytes, ct))
                    }
                })
                .await
        } else {
            // 2. Decode -> BandSource -> cogzilla-kernel / cogzilla-gpu rendering path
            let _ = tile_type_image_hint(archive.header.tile_type)?;
            let terrain_encoding = match terrain_encoding {
                Some(enc) => Some(enc),
                None => match archive.metadata(pmtiles).await {
                    Ok(m) => m.terrain_encoding,
                    Err(ref e) if attempt == 0 && is_source_changed(e) => {
                        pmtiles.archive_cache.remove_if_same(
                            engine.store.store_id(),
                            url.trim(),
                            &archive,
                        );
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

            let req_ext = output_ext.unwrap_or("png").to_ascii_lowercase();
            let (base_fmt, content_type) = parse_pq_ext_format(&req_ext, pq)?;
            let use_terrain_decode = terrain_encoding.is_some()
                && (pq.algorithm.is_some()
                    || !pq.rescale.is_empty()
                    || pq.colormap_explicit
                    || pq.custom_colormap_json.is_some()
                    || pq.expr_raw.is_some()
                    || matches!(base_fmt, OutputFormat::RawF32 | OutputFormat::Npy)
                    || content_type == GEOTIFF_CONTENT_TYPE);

            let render_params = PmTilesRenderParams {
                z,
                x,
                y,
                scale_opt,
                has_explicit_ts: pq.has_explicit_tile_size(),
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

            engine
                .tile_cache
                .get_or_render(cache_key, || {
                    let arch = Arc::clone(&archive);
                    let params = &render_params;
                    async move {
                        let resolved_jxl_kind: std::sync::OnceLock<Option<ScientificJxlKind>> =
                            std::sync::OnceLock::new();
                        let out = render_pmtiles_decoded(
                            pmtiles,
                            engine.gpu.as_deref(),
                            &engine.stats,
                            engine.tiler.cpu_render_semaphore(),
                            &arch,
                            params,
                            |data_bands, sample_type| {
                                let style = crate::http::band_request::build_render_style(pq, data_bands, sample_type)?;
                                let _ = resolved_jxl_kind.set(wants_scientific_jxl(
                                    base_fmt,
                                    content_type,
                                    pq,
                                    None,
                                    &style,
                                    sample_type,
                                )?);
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
                                                "multi-band bidx (2 or 4+ bands) is only supported for numeric .tif, .npy, or .f32 output"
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
                                style.ensure_raster()?;
                                Ok((style, eff_fmt))
                            },
                        )
                        .await?;
                        let final_bytes = finalize_pmtiles_output(
                            out.raw_bytes,
                            content_type,
                            out.eff_fmt,
                            resolved_jxl_kind.get().copied().flatten(),
                            out.out_dim,
                            out.bbox_3857,
                            pq,
                        )?;
                        Ok((final_bytes, content_type))
                    }
                })
                .await
        };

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
mod tests;
