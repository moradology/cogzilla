use super::*;

/// parameters in the query string, exactly as titiler-pgstac builds it.
pub(super) fn collection_search(
    id: &str,
    collection: &Value,
    pairs: &[(String, String)],
) -> Result<(Value, Value), Resp> {
    let mut search = serde_json::Map::new();
    search.insert("collections".into(), json!([id]));
    search.insert("filter-lang".into(), json!("cql2-json"));
    let mut bbox: Option<Vec<f64>> = None;
    if let Some(v) = query_value(pairs, "ids") {
        search.insert("ids".into(), json!(v.split(',').collect::<Vec<_>>()));
    }
    if let Some(v) = query_value(pairs, "bbox") {
        let nums: Option<Vec<f64>> = v.split(',').map(|n| n.trim().parse::<f64>().ok()).collect();
        match nums {
            Some(n) if n.len() == 4 || n.len() == 6 => {
                search.insert("bbox".into(), json!(n));
                bbox = Some(n);
            }
            _ => {
                return Err(invalid_param(
                    "query",
                    "bbox",
                    "Value error, Bounding box must have 4 or 6 numbers",
                ));
            }
        }
    }
    if let Some(v) = query_value(pairs, "datetime") {
        // A date pgSTAC cannot read is the request's fault, and is said so before it is asked.
        // (Digits alone are a timestamp to the reference; pgSTAC is left to read those.)
        let open = |part: &str| matches!(part, "" | "..");
        let dated = |part: &str| looks_like_datetime(part) || (!part.is_empty() && part.bytes().all(|c| c.is_ascii_digit()));
        if !v.split('/').all(|part| open(part) || dated(part)) || v.split('/').all(open) || v.split('/').count() > 2 {
            return Err(invalid_param("query", "datetime", "Input should be a valid datetime"));
        }
        search.insert("datetime".into(), json!(v));
    }
    if let Some(v) = query_value(pairs, "sortby") {
        let fields: Vec<Value> = v
            .split(',')
            .filter(|f| !f.is_empty())
            .map(|f| match f.as_bytes()[0] {
                b'-' => json!({ "field": &f[1..], "direction": "desc" }),
                b'+' => json!({ "field": &f[1..], "direction": "asc" }),
                _ => json!({ "field": f, "direction": "asc" }),
            })
            .collect();
        search.insert("sortby".into(), json!(fields));
    }
    if let Some(v) = query_value(pairs, "query") {
        let parsed: Value = serde_json::from_str(v)
            .map_err(|_| invalid_param("query", "query", "Input should be valid JSON"))?;
        search.insert("query".into(), parsed);
    }
    // As in titiler-pgstac a filter is CQL2 text unless `filter-lang` says JSON, and text
    // is turned into the JSON its converter gives, so the search has the same hash.
    let filter_lang = query_value(pairs, "filter-lang").unwrap_or("cql2-text");
    if !matches!(filter_lang, "cql2-text" | "cql2-json") {
        return Err(invalid_param("query", "filter-lang", "Input should be 'cql2-text' or 'cql2-json'"));
    }
    if let Some(v) = query_value(pairs, "filter") {
        let parsed: Value = if filter_lang == "cql2-json" {
            serde_json::from_str(v)
                .map_err(|_| invalid_param("query", "filter", "Input should be valid JSON"))?
        } else if v.starts_with('{') {
            // titiler-pgstac's converter reads CQL2 JSON too where it expects text, and
            // writes it back as it writes text.
            let given: Value = serde_json::from_str(v).map_err(|e| {
                invalid_param("query", "filter", format!("invalid CQL2 JSON filter: {e}"))
            })?;
            cogzilla_catalog::cql2::text::json_to_json(&given).map_err(|e| {
                invalid_param("query", "filter", format!("invalid CQL2 JSON filter: {e}"))
            })?
        } else {
            cogzilla_catalog::cql2::text::to_json(v).map_err(|e| {
                invalid_param("query", "filter", format!("invalid CQL2 text filter: {e}"))
            })?
        };
        search.insert("filter".into(), parsed);
    }

    let mut metadata = serde_json::Map::new();
    metadata.insert("type".into(), json!("mosaic"));
    metadata.insert("name".into(), json!(format!("Mosaic for '{id}' Collection")));
    let extent = collection
        .pointer("/extent/spatial/bbox/0")
        .and_then(Value::as_array)
        .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>());
    if let Some(bounds) = bbox.or(extent) {
        metadata.insert("bounds".into(), json!(bounds));
    }
    if let Some(item_assets) = collection.get("item_assets").and_then(Value::as_object) {
        // The list is hashed with the search, so it has to come out in Postgres' key order.
        let mut keys: Vec<String> = item_assets.keys().cloned().collect();
        jsonb_key_order(&mut keys);
        metadata.insert("assets".into(), json!(keys));
    }
    // The STAC render extension: each render becomes a set of default tile parameters,
    // minus the keys titiler-pgstac does not take.
    if let Some(renders) = collection.get("renders").and_then(Value::as_object) {
        let mut defaults = serde_json::Map::new();
        for (name, render) in renders {
            let Some(render) = render.as_object() else {
                continue;
            };
            let mut render = render.clone();
            render.remove("title");
            render.remove("tilematrixsets");
            if let Some(zooms) = render.remove("minmax_zoom")
                && let Some([min, max]) = zooms.as_array().map(Vec::as_slice)
            {
                render.insert("minzoom".into(), min.clone());
                render.insert("maxzoom".into(), max.clone());
            }
            defaults.insert(name.clone(), Value::Object(render));
        }
        metadata.insert("defaults".into(), Value::Object(defaults));
    }
    Ok((Value::Object(search), Value::Object(metadata)))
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
    let zoom = |name: &str| -> Result<Option<i64>, Resp> {
        match query_value(pairs, name) {
            None => Ok(None),
            Some(v) => py_number(v)
                .filter(|_| py_whole(v))
                .map(|n| Some(n as i64))
                .ok_or_else(|| invalid_param("query", name, "Input should be a valid integer")),
        }
    };
    let meta_i64 = |k: &str| metadata.get(k).and_then(Value::as_i64);
    let minzoom = zoom("minzoom")?.or_else(|| meta_i64("minzoom")).unwrap_or(0);
    let maxzoom = zoom("maxzoom")?.or_else(|| meta_i64("maxzoom")).unwrap_or(24);
    let bounds: [f64; 4] = metadata
        .get("bounds")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 4)
        .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?, a[3].as_f64()?]))
        .unwrap_or([-180.0, -85.0511287798066, 180.0, 85.0511287798066]);
    Ok((minzoom, maxzoom, bounds))
}

/// Rows and columns of Web Mercator tiles that touch `bounds` at zoom `z`.
pub(super) fn tile_limits(z: i64, bounds: [f64; 4]) -> Value {
    const EPS: f64 = 1e-11;
    const MAX_LAT: f64 = 85.0511287798066;
    let n = (1u64 << z) as f64;
    let last = (1u64 << z) - 1;
    let col = |lon: f64| (((lon + 180.0) / 360.0 * n).floor().max(0.0) as u64).min(last);
    let row = |lat: f64| {
        let lat = lat.clamp(-MAX_LAT, MAX_LAT).to_radians();
        let y = (1.0 - lat.tan().asinh() / std::f64::consts::PI) / 2.0 * n;
        (y.floor().max(0.0) as u64).min(last)
    };
    json!({
        "tileMatrix": z.to_string(),
        "minTileRow": row(bounds[3]),
        "maxTileRow": row(bounds[1] + EPS),
        "minTileCol": col(bounds[0]),
        "maxTileCol": col(bounds[2] - EPS),
    })
}

pub(super) fn bounding_box(bounds: [f64; 4]) -> Value {
    json!({
        "lowerLeft": [bounds[0], bounds[1]],
        "upperRight": [bounds[2], bounds[3]],
        "crs": "http://www.opengis.net/def/crs/EPSG/0/4326"
    })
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

    let host = ctx.host;
    let this_url = crate::stats::xml_escape(&if ctx.raw_query.is_empty() {
        format!("{host}{base}/WMTSCapabilities.xml")
    } else {
        format!("{host}{base}/WMTSCapabilities.xml?{}", ctx.raw_query)
    });
    let operation = |name: &str| {
        format!(
            r#"        <ows:Operation name="{name}">
            <ows:DCP>
                <ows:HTTP>
                    <ows:Get xlink:href="{this_url}">
                        <ows:Constraint name="GetEncoding">
                            <ows:AllowedValues>
                                <ows:Value>RESTful</ows:Value>
                            </ows:AllowedValues>
                        </ows:Constraint>
                    </ows:Get>
                </ows:HTTP>
            </ows:DCP>
        </ows:Operation>
"#
        )
    };
    let mut xml = String::with_capacity(16 * 1024);
    xml.push_str(r#"<Capabilities xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:gml="http://www.opengis.net/gml" xsi:schemaLocation="http://www.opengis.net/wmts/1.0 http://schemas.opengis.net/wmts/1.0/wmtsGetCapabilities_response.xsd" version="1.0.0">
    <ows:ServiceIdentification>
        <ows:Title>Web Map Tile Service by TiTiler</ows:Title>
        <ows:ServiceType>OGC WMTS</ows:ServiceType>
        <ows:ServiceTypeVersion>1.0.0</ows:ServiceTypeVersion>
    </ows:ServiceIdentification>
    <ows:ServiceProvider>
        <ows:ProviderName>TiTiler</ows:ProviderName>
        <ows:ProviderSite xlink:href="https://developmentseed.org/titiler/"/>
        <ows:ServiceContact/>
    </ows:ServiceProvider>
    <ows:OperationsMetadata>
"#);
    xml.push_str(&operation("GetCapabilities"));
    xml.push_str(&operation("GetTile"));
    xml.push_str("    </ows:OperationsMetadata>\n    <Contents>\n");
    let [w, s, e, n] = source.bounds;
    for (name, qs, (minzoom, maxzoom)) in &layers {
        let id = crate::stats::xml_escape(&format!("{}_{TMS}_{name}", source.title));
        let template = crate::stats::xml_escape(&if qs.is_empty() {
            format!("{host}{base}/tiles/{TMS}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}.{tile_format}")
        } else {
            format!("{host}{base}/tiles/{TMS}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}.{tile_format}?{qs}")
        });
        xml.push_str(&format!(
            r#"        <Layer>
            <ows:Title>{id}</ows:Title>
            <ows:Identifier>{id}</ows:Identifier>
            <ows:WGS84BoundingBox crs="urn:ogc:def:crs:OGC:2:84">
                <ows:LowerCorner>{} {}</ows:LowerCorner>
                <ows:UpperCorner>{} {}</ows:UpperCorner>
            </ows:WGS84BoundingBox>
            <Style isDefault="true">
                <ows:Title>{id}</ows:Title>
                <ows:Identifier>{id}</ows:Identifier>
            </Style>
            <Format>{media_type}</Format>
            <TileMatrixSetLink>
                <TileMatrixSet>{TMS}</TileMatrixSet>
                <TileMatrixSetLimits>
"#,
            python_float(w),
            python_float(s),
            python_float(e),
            python_float(n)
        ));
        for z in (*minzoom).clamp(0, 30)..=(*maxzoom).clamp(0, 30) {
            let l = tile_limits(z, source.bounds);
            xml.push_str(&format!(
                "                    <TileMatrixLimits>\n                        <TileMatrix>{z}</TileMatrix>\n                        <MinTileRow>{}</MinTileRow>\n                        <MaxTileRow>{}</MaxTileRow>\n                        <MinTileCol>{}</MinTileCol>\n                        <MaxTileCol>{}</MaxTileCol>\n                    </TileMatrixLimits>\n",
                l["minTileRow"], l["maxTileRow"], l["minTileCol"], l["maxTileCol"]
            ));
        }
        xml.push_str(&format!(
            "                </TileMatrixSetLimits>\n            </TileMatrixSetLink>\n            <ResourceURL format=\"{media_type}\" resourceType=\"tile\" template=\"{template}\" />\n        </Layer>\n"
        ));
    }
    let crs = if use_epsg { "EPSG:3857" } else { "http://www.opengis.net/def/crs/EPSG/0/3857" };
    xml.push_str(&format!(
        "        <TileMatrixSet>\n            <ows:Identifier>{TMS}</ows:Identifier>\n            <ows:SupportedCRS>{crs}</ows:SupportedCRS>\n"
    ));
    for z in 0..=24u32 {
        let side = 1u64 << z;
        xml.push_str(&format!(
            "            <TileMatrix>\n                <ows:Identifier>{z}</ows:Identifier>\n                <ScaleDenominator>{}</ScaleDenominator>\n                <TopLeftCorner>-20037508.342789244 20037508.342789244</TopLeftCorner>\n                <TileWidth>256</TileWidth>\n                <TileHeight>256</TileHeight>\n                <MatrixWidth>{side}</MatrixWidth>\n                <MatrixHeight>{side}</MatrixHeight>\n            </TileMatrix>\n",
            python_float(559_082_264.028_717_8 / side as f64)
        ));
    }
    xml.push_str(&format!(
        "        </TileMatrixSet>\n    </Contents>\n    <ServiceMetadataURL xlink:href=\"{this_url}\" />\n</Capabilities>"
    ));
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

