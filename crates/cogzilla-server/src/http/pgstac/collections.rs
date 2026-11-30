use super::*;

/// parameters in the query string, exactly as titiler-pgstac builds it.
pub(super) fn collection_search(
    id: &str,
    collection: &Value,
    pairs: &[(String, String)],
) -> Result<(Value, Value), Resp> {
    build_collection_search(
        id,
        collection,
        pairs,
        looks_like_datetime,
        |s| cogzilla_catalog::cql2::text::to_json(s).map_err(|e| e.to_string()),
        |v| cogzilla_catalog::cql2::text::json_to_json(v).map_err(|e| e.to_string()),
    )
    .map_err(param_error)
}

pub(super) async fn collection_mosaic(
    pg: &PgStac,
    id: &str,
    pairs: &[(String, String)],
) -> Result<Arc<SearchRecord>, Resp> {
    // One request always derives the same search, so its registration is remembered under
    // the parameters that shape it.
    let narrowing: Vec<String> = ["ids", "bbox", "datetime", "sortby", "query", "filter", "filter-lang"]
        .iter()
        .filter_map(|k| query_value(pairs, k).map(|v| format!("{k}={v}")))
        .collect();
    let key = format!("collection|{id}|{}", narrowing.join("&"));
    let collection = match pg.get_collection_cached(id).await {
        Ok(Some(c)) => c,
        Ok(None) => {
            return Err(detail(StatusCode::NOT_FOUND, format!("CollectionId `{id}` not found")));
        }
        Err(e) => return Err(db_error(&e)),
    };
    let (search, metadata) = collection_search(id, &collection, pairs)?;
    pg.register_search_cached(&key, &search, &metadata)
        .await
        .map_err(|e| db_error(&e))
}

/// Zoom range and bounds of a mosaic: the query string, then the search metadata, then
/// the whole tile matrix set.
pub(super) fn mosaic_extent(
    metadata: &Value,
    pairs: &[(String, String)],
) -> Result<(i64, i64, [f64; 4]), Resp> {
    cogzilla_pgstac::search_meta::mosaic_extent(metadata, pairs).map_err(param_error)
}

/// `GET {base}/tiles/{tms}`: the OGC tileset description for one tile matrix set.
pub(super) fn tileset(
    ctx: &Ctx<'_>,
    base: &str,
    metadata: &Value,
    tms: &str,
    pairs: &[(String, String)],
) -> Resp {
    let Some(tms_def) = cogzilla_tms::lookup_tms(tms) else {
        return invalid_param("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet");
    };
    let (minzoom, maxzoom, bounds) = match mosaic_extent(metadata, pairs) {
        Ok(e) => e,
        Err(r) => return r,
    };
    let host = ctx.host;
    let qs = encoded_query(pairs);
    let with_qs = |url: String| if qs.is_empty() { url } else { format!("{url}?{qs}") };
    let limits: Vec<Value> = if tms == "WebMercatorQuad" {
        (minzoom.clamp(0, 30)..=maxzoom.clamp(0, 30))
            .map(|z| tile_limits(z, bounds))
            .collect()
    } else {
        let lo = minzoom.clamp(0, 30);
        let hi = maxzoom.clamp(0, 30);
        tms_def
            .matrices
            .iter()
            .filter_map(|m| {
                let z = m.id.parse::<i64>().ok()?;
                if !(lo..=hi).contains(&z) {
                    return None;
                }
                let (c0, c1, r0, r1) = tms_def.tile_limits_for_wgs84_bounds(m, bounds);
                Some(json!({
                    "tileMatrix": m.id,
                    "minTileRow": r0,
                    "maxTileRow": r1,
                    "minTileCol": c0,
                    "maxTileCol": c1,
                }))
            })
            .collect()
    };
    json_resp(
        StatusCode::OK,
        &json!({
            "title": format!("tileset tiled using {tms} TileMatrixSet"),
            "dataType": "map",
            "crs": tms_def.crs_uri,
            "links": [
                { "href": format!("{host}{base}/tiles/{tms}"), "rel": "self", "type": "application/json", "title": format!("Tileset tiled using {tms} TileMatrixSet") },
                { "href": with_qs(format!("{host}{base}/tiles/{tms}/%7Bz%7D/%7Bx%7D/%7By%7D")), "rel": "tile", "templated": true, "title": "Templated link for retrieving Raster tiles" },
                { "href": format!("{host}/tileMatrixSets/{tms}"), "rel": "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme", "type": "application/json", "title": format!("Definition of '{tms}' tileMatrixSet") },
                { "href": with_qs(format!("{host}{base}/{tms}/map.html")), "rel": "data", "type": "text/html", "title": format!("Map viewer for '{tms}' tileMatrixSet") }
            ],
            "tileMatrixSetLimits": limits,
            "boundingBox": bounding_box(bounds),
            "accessConstraints": "unclassified"
        }),
    )
}

/// `GET {base}/tiles`: all thirteen OGC tile matrix sets on offer (WebMercatorQuad first).
pub(super) fn tilesets(ctx: &Ctx<'_>, base: &str, metadata: &Value, pairs: &[(String, String)]) -> Resp {
    // The list has no zooms in it, and titiler-pgstac does not read the request's.
    let (_, _, bounds) = match mosaic_extent(metadata, &[]) {
        Ok(e) => e,
        Err(r) => return r,
    };
    let host = ctx.host;
    let qs = encoded_query(pairs);
    let with_qs = |url: String| if qs.is_empty() { url } else { format!("{url}?{qs}") };
    let ordered = cogzilla_tms::lookup_tms("WebMercatorQuad")
        .into_iter()
        .chain(cogzilla_tms::ALL_TMS.iter().filter(|t| t.id != "WebMercatorQuad"));
    let list: Vec<Value> = ordered
        .map(|t| {
            let tms = t.id;
            json!({
                "title": format!("tileset tiled using {tms} TileMatrixSet"),
                "dataType": "map",
                "crs": t.crs_uri,
                "links": [
                    { "href": with_qs(format!("{host}{base}/tiles/{tms}")), "rel": "self", "type": "application/json", "title": format!("Tileset tiled using {tms} TileMatrixSet") },
                    { "href": with_qs(format!("{host}{base}/tiles/{tms}/%7Bz%7D/%7Bx%7D/%7By%7D")), "rel": "tile", "title": "Templated link for retrieving Raster tiles" },
                    { "href": format!("{host}/tileMatrixSets/{tms}"), "rel": "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme", "type": "application/json", "title": format!("Definition of '{tms}' tileMatrixSet") }
                ],
                "boundingBox": bounding_box(bounds),
                "accessConstraints": "unclassified"
            })
        })
        .collect();
    json_resp(StatusCode::OK, &json!({ "tilesets": list }))
}

/// What the WMTS document needs to know about the thing being tiled.
pub(super) struct WmtsSource<'a> {
    /// Prefix of every layer name: the search hash, or `TiTiler` for an item.
    pub(super) title: &'a str,
    pub(super) bounds: [f64; 4],
    pub(super) minzoom: i64,
    pub(super) maxzoom: i64,
    /// Layers from `defaults`, as name and tile query string.
    pub(super) default_layers: Vec<(String, String)>,
}

/// `GET {base}/WMTSCapabilities.xml`: the RESTful WMTS description TiTiler writes, for the
/// one tile matrix set these routes serve. Each layer in `defaults` is a WMTS layer, and so
/// is the request's own query string when it can make a tile.
pub(super) fn wmts(ctx: &Ctx<'_>, base: &str, source: WmtsSource<'_>, pairs: &[(String, String)]) -> Resp {
    const TMS: &str = "WebMercatorQuad";
    // The tiles' padding and buffer are checked here; their size is the document's own.
    let of_tiles: Vec<(String, String)> = pairs.iter().filter(|(k, _)| k != "tilesize").cloned().collect();
    if tile_bounds_error(&of_tiles).is_some() {
        return detail(StatusCode::BAD_REQUEST, "a parameter of the tiles this document describes is not valid");
    }
    let tile_format = query_value(pairs, "tile_format").unwrap_or("png");
    let media_type = match tile_format {
        "png" => "image/png",
        "jpeg" => "image/jpeg",
        "jpg" => "image/jpg",
        "webp" => "image/webp",
        "npy" => "application/x-binary",
        // The tiles are served in these too.
        "tif" | "tiff" => "image/tiff; application=geotiff",
        "pngraw" => "image/png",
        "jp2" => {
            return detail(
                StatusCode::BAD_REQUEST,
                format!("tile_format={tile_format} is not supported on pgSTAC routes (use png, pngraw, jpg, jpeg, webp, tif, tiff or npy)"),
            );
        }
        _ => {
            return invalid_param(
                "query",
                "tile_format",
                "Input should be 'png', 'npy', 'tif', 'tiff', 'jpeg', 'jpg', 'jp2', 'webp' or 'pngraw'",
            );
        }
    };
    let use_epsg = match query_value(pairs, "use_epsg").map(parse_bool) {
        None => false,
        Some(Some(b)) => b,
        Some(None) => {
            return invalid_param("query", "use_epsg", "Input should be a valid boolean");
        }
    };
    // `zooms=WebMercatorQuad::min,max` overrides the zoom range of the query-string layer.
    let mut zoom_override = None;
    for (_, v) in pairs.iter().filter(|(k, _)| k == "zooms") {
        let parsed = v.split_once("::").and_then(|(tms, range)| {
            let (lo, hi) = range.split_once(',')?;
            Some((tms, lo.trim().parse::<i64>().ok()?, hi.trim().parse::<i64>().ok()?))
        });
        match parsed {
            Some((TMS, lo, hi)) => zoom_override = Some((lo, hi)),
            Some(_) => {}
            None => {
                return invalid_param(
                    "query",
                    "zooms",
                    "Value error, invalid zooms: expected tileMatrixSetId::minzoom,maxzoom",
                );
            }
        }
    }

    // Layers: (name, tile query string, zoom range).
    let mut layers: Vec<(String, String, (i64, i64))> = source
        .default_layers
        .into_iter()
        .map(|(name, qs)| {
            // The tile size is the service's to choose, not the layer's.
            let qs: Vec<&str> = qs.split('&').filter(|kv| kv.split_once('=').is_none_or(|(k, _)| crate::http::query_key(k) != "tilesize")).collect();
            (name, qs.join("&"), (source.minzoom, source.maxzoom))
        })
        .collect();
    const NOT_TILE_PARAMS: [&str; 10] = [
        "tile_format", "use_epsg", "tilesize", "zooms", "service", "request", "acceptversions",
        "sections", "updatesequence", "acceptformats",
    ];
    // `assets=` with nothing after it is a layer all the same, as in titiler-pgstac.
    if query_value(pairs, "assets").is_some() {
        let qs: Vec<String> = pairs
            .iter()
            .filter(|(k, _)| !NOT_TILE_PARAMS.contains(&k.to_ascii_lowercase().as_str()))
            .map(|(k, v)| format!("{}={}", quote_plus(k), quote_plus(v)))
            .collect();
        layers.push((
            "default".into(),
            qs.join("&"),
            zoom_override.unwrap_or((source.minzoom, source.maxzoom)),
        ));
    }
    if layers.is_empty() {
        return detail(
            StatusCode::BAD_REQUEST,
            "Could not find any valid layers in metadata or construct one from Query Parameters.",
        );
    }

    let xml = render_wmts_xml(
        ctx.host,
        base,
        ctx.raw_query,
        source.title,
        source.bounds,
        tile_format,
        media_type,
        use_epsg,
        &layers,
    );
    let mut resp = Response::new(crate::http::RespBody::Full(Full::new(Bytes::from(xml))));
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("application/xml"));
    resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}


pub(super) fn tilejson(
    ctx: &Ctx<'_>,
    base: &str,
    rec: &SearchRecord,
    tms: &str,
    pairs: &[(String, String)],
) -> Resp {
    if !pairs.iter().any(|(k, _)| k == "assets") {
        return missing_query_param("assets");
    }
    let (mut minzoom, mut maxzoom, mut bounds) = match mosaic_extent(&rec.metadata, pairs) {
        Ok(e) => e,
        Err(r) => return r,
    };
    if tms != "WebMercatorQuad"
        && let Some(tms_def) = cogzilla_tms::lookup_tms(tms)
    {
        let tms_min = tms_def.matrices.iter().filter_map(|m| m.id.parse::<i64>().ok()).min().unwrap_or(0);
        let tms_max = tms_def.matrices.iter().filter_map(|m| m.id.parse::<i64>().ok()).max().unwrap_or(24);
        minzoom = minzoom.clamp(tms_min, tms_max);
        maxzoom = maxzoom.clamp(minzoom, tms_max);
        let has_meta_bounds = rec
            .metadata
            .get("bounds")
            .and_then(Value::as_array)
            .is_some_and(|a| a.len() == 4 && a.iter().all(|v| v.as_f64().is_some()));
        if !has_meta_bounds {
            if tms_def.epsg == 4326 {
                bounds = [-180.0, -90.0, 180.0, 90.0];
            } else if let Some(m0) = tms_def.matrices.first()
                && let Ok(crs) = tms_def.crs_model()
            {
                let x0 = m0.origin_x;
                let y1 = m0.origin_y;
                let x1 = x0 + m0.cell_size * (m0.tile_width as f64) * (m0.matrix_width as f64);
                let y0 = y1 - m0.cell_size * (m0.tile_height as f64) * (m0.matrix_height as f64);
                if let Ok(wgs) = crate::http::geo::bbox_to_wgs84([x0, y0, x1, y1], Some(&crs)) {
                    bounds = [
                        wgs[0].clamp(-180.0, 180.0),
                        wgs[1].clamp(-90.0, 90.0),
                        wgs[2].clamp(-180.0, 180.0),
                        wgs[3].clamp(-90.0, 90.0),
                    ];
                }
            }
        }
    }

    // TiTiler drops the parameters that shape the TileJSON itself and pins the tile size.
    let dropped = ["tilematrixsetid", "tile_format", "tile_scale", "minzoom", "maxzoom"];
    let mut qs: Vec<String> = pairs
        .iter()
        .filter(|(k, v)| {
            !dropped.contains(&k.to_ascii_lowercase().as_str())
                && !is_doc_negotiation_param(k, v)
        })
        .map(|(k, v)| format!("{}={}", quote_plus(k), quote_plus(v)))
        .collect();
    if query_value(pairs, "tilesize").is_none() {
        qs.push("tilesize=512".to_string());
    }
    let ext = match query_value(pairs, "tile_format") {
        Some(f) if !f.is_empty() => format!(".{f}"),
        _ => String::new(),
    };
    let tiles = format!(
        "{}{base}/tiles/{tms}/{{z}}/{{x}}/{{y}}{ext}?{}",
        ctx.host,
        qs.join("&")
    );
    let mut out = serde_json::Map::new();
    out.insert("tilejson".into(), json!("3.0.0"));
    out.insert("version".into(), json!("1.0.0"));
    out.insert("scheme".into(), json!("xyz"));
    out.insert("tiles".into(), json!([tiles]));
    out.insert("minzoom".into(), json!(minzoom));
    out.insert("maxzoom".into(), json!(maxzoom));
    out.insert("bounds".into(), json!(bounds));
    out.insert(
        "center".into(),
        json!([(bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0, minzoom]),
    );
    out.insert("raster_layers".into(), json!({}));
    json_resp(StatusCode::OK, &Value::Object(out))
}

