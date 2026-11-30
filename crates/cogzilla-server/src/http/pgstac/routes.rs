use super::*;


/// The pgSTAC routes: path, method and summary.
pub(super) const OPENAPI_ROUTES: [(&str, &str, &str); 63] = [
    ("/searches/list", "get", "List registered pgSTAC searches"),
    ("/searches/{search_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}", "get", "Render pgSTAC search mosaic tile, format from the pixels"),
    ("/searches/{search_id}/bbox/{minx},{miny},{maxx},{maxy}/{width}x{height}.{format}", "get", "Image of a pgSTAC search mosaic over a bounding box, at a size"),
    ("/searches/{search_id}/feature", "post", "Image of a pgSTAC search mosaic clipped to a GeoJSON feature, format from the pixels"),
    ("/searches/{search_id}/feature/{width}x{height}.{format}", "post", "Image of a pgSTAC search mosaic clipped to a GeoJSON feature, at a size"),
    ("/collections/{collection_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}", "get", "Render pgSTAC collection mosaic tile, format from the pixels"),
    ("/collections/{collection_id}/bbox/{minx},{miny},{maxx},{maxy}/{width}x{height}.{format}", "get", "Image of a pgSTAC collection mosaic over a bounding box, at a size"),
    ("/collections/{collection_id}/feature", "post", "Image of a pgSTAC collection mosaic clipped to a GeoJSON feature, format from the pixels"),
    ("/collections/{collection_id}/feature/{width}x{height}.{format}", "post", "Image of a pgSTAC collection mosaic clipped to a GeoJSON feature, at a size"),
    ("/collections/{collection_id}/items/{item_id}/statistics", "post", "pgSTAC item statistics under GeoJSON features"),
    ("/collections/{collection_id}/items/{item_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}", "get", "Render pgSTAC item tile, format from the pixels"),
    ("/collections/{collection_id}/items/{item_id}/preview", "get", "pgSTAC item preview, format from the pixels"),
    ("/collections/{collection_id}/items/{item_id}/preview/{width}x{height}.{format}", "get", "pgSTAC item preview, at a size"),
    ("/collections/{collection_id}/items/{item_id}/bbox/{minx},{miny},{maxx},{maxy}/{width}x{height}.{format}", "get", "pgSTAC item image for a bounding box, at a size"),
    ("/collections/{collection_id}/items/{item_id}/feature", "post", "pgSTAC item image for a GeoJSON feature, format from the pixels"),
    ("/collections/{collection_id}/items/{item_id}/feature/{width}x{height}.{format}", "post", "pgSTAC item image for a GeoJSON feature, at a size"),
    ("/searches/{search_id}/statistics", "post", "Statistics of a pgSTAC search mosaic under GeoJSON features"),
    ("/collections/{collection_id}/statistics", "post", "Statistics of a pgSTAC collection mosaic under GeoJSON features"),
    ("/collections/{collection_id}/items/{item_id}/renders/{render_id}", "get", "One of a pgSTAC item's renders"),
    ("/searches/{search_id}/bbox/{minx},{miny},{maxx},{maxy}.{format}", "get", "Image of a pgSTAC search mosaic over a bounding box"),
    ("/searches/{search_id}/feature.{format}", "post", "Image of a pgSTAC search mosaic clipped to a GeoJSON feature"),
    ("/collections/{collection_id}/bbox/{minx},{miny},{maxx},{maxy}.{format}", "get", "Image of a pgSTAC collection mosaic over a bounding box"),
    ("/collections/{collection_id}/feature.{format}", "post", "Image of a pgSTAC collection mosaic clipped to a GeoJSON feature"),
    ("/searches/{search_id}/point/{lon},{lat}", "get", "Values of the items under a point"),
    ("/collections/{collection_id}/point/{lon},{lat}", "get", "Values of the items under a point"),
    ("/searches/{search_id}/WMTSCapabilities.xml", "get", "pgSTAC search WMTS capabilities"),
    ("/collections/{collection_id}/WMTSCapabilities.xml", "get", "pgSTAC collection WMTS capabilities"),
    ("/collections/{collection_id}/items/{item_id}/WMTSCapabilities.xml", "get", "pgSTAC item WMTS capabilities"),
    ("/collections/{collection_id}/items/{item_id}/assets", "get", "Assets of a pgSTAC item"),
    ("/collections/{collection_id}/items/{item_id}/info", "get", "pgSTAC item asset metadata"),
    ("/collections/{collection_id}/items/{item_id}/info.geojson", "get", "pgSTAC item asset metadata as GeoJSON"),
    ("/collections/{collection_id}/items/{item_id}/statistics", "get", "pgSTAC item statistics"),
    ("/collections/{collection_id}/items/{item_id}/asset_statistics", "get", "pgSTAC item per-asset statistics"),
    ("/collections/{collection_id}/items/{item_id}/tiles", "get", "pgSTAC item tilesets"),
    ("/collections/{collection_id}/items/{item_id}/tiles/{tileMatrixSetId}", "get", "pgSTAC item tileset description"),
    ("/collections/{collection_id}/items/{item_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}", "get", "Render pgSTAC item tile"),
    ("/collections/{collection_id}/items/{item_id}/{tileMatrixSetId}/tilejson.json", "get", "pgSTAC item TileJSON 3.0"),
    ("/collections/{collection_id}/items/{item_id}/{tileMatrixSetId}/map.html", "get", "pgSTAC item map viewer"),
    ("/collections/{collection_id}/items/{item_id}/point/{lon},{lat}", "get", "pgSTAC item values at a point"),
    ("/collections/{collection_id}/items/{item_id}/preview.{format}", "get", "pgSTAC item preview"),
    ("/collections/{collection_id}/items/{item_id}/bbox/{minx},{miny},{maxx},{maxy}.{format}", "get", "pgSTAC item image for a bounding box"),
    ("/collections/{collection_id}/items/{item_id}/feature.{format}", "post", "pgSTAC item image for a GeoJSON feature"),
    ("/collections/{collection_id}/items/{item_id}/renders", "get", "pgSTAC item renders"),
    ("/searches/register", "post", "Register a pgSTAC search"),
    ("/searches/", "get", "List registered pgSTAC searches"),
    ("/searches/{search_id}/info", "get", "pgSTAC search metadata"),
    ("/searches/{search_id}/{tileMatrixSetId}/tilejson.json", "get", "pgSTAC search TileJSON 3.0"),
    ("/searches/{search_id}/{tileMatrixSetId}/map.html", "get", "pgSTAC search map viewer"),
    ("/searches/{search_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}", "get", "Render pgSTAC search mosaic tile"),
    ("/searches/{search_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}/assets", "get", "Items covering a tile"),
    ("/searches/{search_id}/tiles", "get", "pgSTAC search tilesets"),
    ("/searches/{search_id}/tiles/{tileMatrixSetId}", "get", "pgSTAC search tileset description"),
    ("/searches/{search_id}/bbox/{minx},{miny},{maxx},{maxy}/assets", "get", "Items intersecting a bounding box"),
    ("/searches/{search_id}/point/{lon},{lat}/assets", "get", "Items covering a point"),
    ("/collections/{collection_id}/info", "get", "pgSTAC collection mosaic metadata"),
    ("/collections/{collection_id}/{tileMatrixSetId}/tilejson.json", "get", "pgSTAC collection TileJSON 3.0"),
    ("/collections/{collection_id}/{tileMatrixSetId}/map.html", "get", "pgSTAC collection map viewer"),
    ("/collections/{collection_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}", "get", "Render pgSTAC collection mosaic tile"),
    ("/collections/{collection_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}/assets", "get", "Items covering a tile"),
    ("/collections/{collection_id}/tiles", "get", "pgSTAC collection tilesets"),
    ("/collections/{collection_id}/tiles/{tileMatrixSetId}", "get", "pgSTAC collection tileset description"),
    ("/collections/{collection_id}/bbox/{minx},{miny},{maxx},{maxy}/assets", "get", "Items intersecting a bounding box"),
    ("/collections/{collection_id}/point/{lon},{lat}/assets", "get", "Items covering a point"),
];

/// The pgSTAC routes, as entries for the OpenAPI document's `paths`.
pub(in crate::http) fn openapi_paths() -> Value {
    let mut paths = serde_json::Map::new();
    for (path, method, summary) in OPENAPI_ROUTES {
        // A path may take more than one method.
        let entry = paths.entry(path.to_string()).or_insert_with(|| json!({}));
        entry[method] = json!({ "summary": summary });
    }
    Value::Object(paths)
}

/// Serve a request whose path starts with `/searches` or `/collections`.
pub(in crate::http) async fn handle<B>(
    ctx: crate::http::RequestCtx<'_>,
    method: Method,
    segs: &[&str],
    pq: ParsedQuery,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let ctx = Ctx::from_request(ctx);
    let Some(pg) = ctx.engine.pgstac() else {
        return detail(
            StatusCode::SERVICE_UNAVAILABLE,
            "pgSTAC is not configured: set DATABASE_URL, or PGHOST and the other PG* variables",
        );
    };
    let pg: &PgStac = pg;
    let pairs = query_pairs(ctx.raw_query);
    let get = method == Method::GET;
    let not_found = || detail(StatusCode::NOT_FOUND, "Not Found");

    match segs {
        ["searches", "register"] if method == Method::POST => register(&ctx, pg, req).await,
        ["searches"] | ["searches", ""] | ["searches", "list"] if get => list(&ctx, pg, &pairs).await,
        // Item routes with a path are answered before this is reached.
        ["collections", _, "items", ..] => not_found(),
        // A route asked with a method it does not take is a 405 before anything is looked up.
        ["searches" | "collections", _, rest @ ..] if route_method(rest).is_some_and(|takes| takes != method) => {
            method_not_allowed(route_method(rest))
        }
        [family @ ("searches" | "collections"), id, rest @ ..]
            if (get || method == Method::POST) && !rest.is_empty() =>
        {
            // A tile matrix set in the path is validated before anything is looked up.
            let tms = match rest {
                [tms, "tilejson.json" | "map.html"] => Some(*tms),
                ["tiles", tms, ..] => Some(*tms),
                _ => None,
            };
            if let Some(Err(r)) = tms.map(check_tms) {
                return r;
            }
            let found = if *family == "searches" {
                find_search(pg, id).await
            } else {
                collection_mosaic(pg, id, &pairs).await
            };
            let rec = match found {
                Ok(rec) => rec,
                Err(r) => return r,
            };
            let base = format!("/{family}/{id}");
            let body = if get {
                None
            } else {
                match read_limited_body(req.into_body()).await {
                    Ok(bytes) => Some(bytes),
                    Err(e) => return engine_error(&e),
                }
            };
            Box::pin(mosaic_route(&ctx, pg, &base, &rec, rest, body.as_ref(), pq, &pairs)).await
        }
        _ => not_found(),
    }
}

/// The methods an item's routes take, by the shape of the path: `(get, post)`; `None` for
/// a path that is no route of an item.
pub(super) fn item_route_methods(rest: &[&str]) -> Option<(bool, bool)> {
    match rest {
        ["statistics"] => Some((true, true)),
        [first, ..] if *first == "feature" || first.starts_with("feature.") => Some((false, true)),
        ["info" | "info.geojson" | "assets" | "asset_statistics" | "renders" | "WMTSCapabilities.xml" | "preview" | "tiles"] => Some((true, false)),
        [one] if one.starts_with("preview.") => Some((true, false)),
        [_, "tilejson.json" | "map.html"] | ["preview" | "renders" | "tiles" | "point" | "bbox", _] => Some((true, false)),
        ["tiles", _, _, _, _] | ["bbox", _, _] => Some((true, false)),
        _ => None,
    }
}

/// What is wrong with an item's request that FastAPI says before anything is read: a
/// method the route does not take (405), then a piece of the path, or a size, that
/// cannot be read (422). The parsers are the ones a search's routes read their paths with.
pub(super) fn item_path_error(method: &Method, rest: &[&str], pq: &ParsedQuery, pairs: &[(String, String)]) -> Option<Resp> {
    let (get, post) = item_route_methods(rest)?;
    if !(*method == Method::GET && get || *method == Method::POST && post) {
        return Some(method_not_allowed(Some(if get { Method::GET } else { Method::POST })));
    }
    let unknown_tms = |tms: &str| {
        cogzilla_tms::lookup_tms(tms).is_none()
            .then(|| invalid_param("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet"))
    };
    let of_path = match rest {
        ["tiles", tms, zs, xs, ys] => unknown_tms(tms).or_else(|| match parse_y_scale_ext(ys) {
            None => Some(invalid_param("path", "y", "Input should be a valid integer")),
            Some((y, _, ext)) => parse_zxy(zs, xs, y).err().or_else(|| format_error(ext.filter(|_| ys.contains('.')))),
        }),
        ["tiles", tms] | [tms, "tilejson.json" | "map.html"] => unknown_tms(tms),
        ["point", at] => point_coords(at).err(),
        ["bbox", _, dims] => match path_size(dims, pairs) {
            Err(resp) if resp.status() == StatusCode::UNPROCESSABLE_ENTITY => Some(resp),
            _ => format_error(dims.split_once('.').map(|(_, ext)| ext)),
        },
        ["preview", dims] => format_error(dims.split_once('.').map(|(_, ext)| ext)),
        [one] if one.starts_with("preview.") => format_error(one.strip_prefix("preview.")),
        _ => None,
    };
    // An algorithm's parameters, before the item is looked for, where the route applies one.
    let of_path = of_path.or_else(|| {
        if !item_applies_algorithm(rest) {
            return None;
        }
        if let Some(input) = &pq.algorithm_params_unread {
            if rest == ["WMTSCapabilities.xml"] {
                return Some(detail(StatusCode::BAD_REQUEST, "invalid JSON content in algorithm_params"));
            }
            return Some(json_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                &json!({ "detail": [{ "type": "value_error", "loc": ["query", "algorithm_params"], "msg": "Value error, invalid JSON content", "input": input }] }),
            ));
        }
        pq.algorithm_error.as_ref().map(|msg| detail(StatusCode::BAD_REQUEST, msg.clone()))
    });
    // A size that is not a number. One that is, and is out of the range drawn here, stays
    // the 400 of a limit; `padding` and `buffer` are answered for where tiles are checked.
    of_path.or_else(|| {
        pq.errors.iter().find_map(|e| {
            let name = error_parameter(e).filter(|name| item_route_reads(method, rest, name))?;
            if matches!(name, "max_size" | "width" | "height") {
                let unread = pairs.iter().rev().find(|(k, _)| k == name).is_some_and(|(_, v)| !py_whole(v));
                return unread.then(|| invalid_param("query", name, "Input should be a valid value"));
            }
            e.starts_with("invalid ").then(|| parse_error(e))
        })
    })
}

/// Whether a route of a mosaic applies `algorithm`: its tiles and what points at them, its
/// pictures of a box or a feature, and its statistics; not the items under a tile, a box or
/// a point, nor `info`.
pub(super) fn applies_algorithm(rest: &[&str]) -> bool {
    match rest {
        [.., "assets"] => false,
        ["tiles", ..] | [_, "tilejson.json" | "map.html"] | ["WMTSCapabilities.xml"] | ["bbox", ..] | ["statistics"] => true,
        [one, ..] => *one == "feature" || one.starts_with("feature."),
        _ => false,
    }
}

/// The method each route of a mosaic takes, by the shape of its path; `None` for a path
/// that is no route. The one table the dispatcher and its 405s read.
pub(super) fn route_method(rest: &[&str]) -> Option<Method> {
    match rest {
        ["statistics"] => Some(Method::POST),
        [first, ..] if *first == "feature" || first.starts_with("feature.") => Some(Method::POST),
        ["info"] | ["WMTSCapabilities.xml"] | [_, "tilejson.json" | "map.html"] => Some(Method::GET),
        ["tiles"] | ["tiles", _] | ["tiles", _, _, _, _] | ["tiles", _, _, _, _, "assets"] => Some(Method::GET),
        ["point", _] | ["point", _, "assets"] | ["bbox", _] | ["bbox", _, _] => Some(Method::GET),
        _ => None,
    }
}

/// A posted Feature or FeatureCollection whose coordinates are Web Mercator metres, with
/// them in degrees. `None` when the body is not JSON, which its route then says.
pub(super) fn posted_in_degrees(body: &Bytes) -> Option<Bytes> {
    fn turn(coordinates: &mut Value) {
        let Some(list) = coordinates.as_array_mut() else { return };
        match (list.first().and_then(Value::as_f64), list.get(1).and_then(Value::as_f64)) {
            (Some(x), Some(y)) => {
                let (lon, lat) = mercator_to_lonlat_deg(x, y);
                (list[0], list[1]) = (json!(lon), json!(lat));
            }
            _ => list.iter_mut().for_each(turn),
        }
    }
    fn geometry(of: &mut Value) {
        if let Some(members) = of.get_mut("geometries").and_then(Value::as_array_mut) {
            members.iter_mut().for_each(geometry);
        }
        if let Some(coordinates) = of.get_mut("coordinates") {
            turn(coordinates);
        }
    }
    let mut doc = serde_json::from_slice::<Value>(body).ok()?;
    match doc.get_mut("features").and_then(Value::as_array_mut) {
        Some(features) => features.iter_mut().filter_map(|f| f.get_mut("geometry")).for_each(geometry),
        None => {
            if let Some(g) = doc.get_mut("geometry") {
                geometry(g);
            }
        }
    }
    serde_json::to_vec(&doc).ok().map(Bytes::from)
}

/// The routes shared by a registered search and a collection's mosaic.
#[allow(clippy::too_many_arguments)]
pub(super) async fn mosaic_route(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    base: &str,
    rec: &SearchRecord,
    rest: &[&str],
    body: Option<&Bytes>,
    pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    let not_found = || detail(StatusCode::NOT_FOUND, "Not Found");
    // A body where a route takes none, or none where it takes one. (The dispatcher has
    // answered these for a search and a collection; an item's routes come straight here.)
    let takes_body = route_method(rest) == Some(Method::POST);
    if body.is_some() != takes_body {
        return if body.is_some() && route_method(rest).is_none() { not_found() } else { method_not_allowed(route_method(rest)) };
    }
    // An algorithm's parameters, checked as TiTiler's models check them, where it is applied:
    // not JSON is FastAPI's 422 (WMTS answers 400), what the model refuses a 400.
    if applies_algorithm(rest) {
        if let Some(input) = &pq.algorithm_params_unread {
            if rest == ["WMTSCapabilities.xml"] {
                return detail(StatusCode::BAD_REQUEST, "invalid JSON content in algorithm_params");
            }
            return json_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                &json!({ "detail": [{ "type": "value_error", "loc": ["query", "algorithm_params"], "msg": "Value error, invalid JSON content", "input": input }] }),
            );
        }
        if let Some(msg) = &pq.algorithm_error {
            return detail(StatusCode::BAD_REQUEST, msg.clone());
        }
    }
    // What is posted in Web Mercator metres is read in degrees from here on, the one place
    // a posted geometry changes system. As in TiTiler, a picture of it is then drawn in
    // the system it came in unless `dst_crs` says another.
    let mut pq = pq;
    let in_metres = pq.coord_crs_3857.then(|| body.and_then(posted_in_degrees)).flatten();
    let own_pairs: Vec<(String, String)>;
    // What was posted, when it was turned: statistics hand each feature back as it came.
    let as_posted = body.filter(|_| in_metres.is_some());
    let (body, pairs) = match &in_metres {
        Some(turned) => {
            (pq.coord_crs_3857, pq.coord_crs, pq.coord_crs_epsg) = (false, None, None);
            let mut kept: Vec<(String, String)> = pairs.iter().filter(|(k, _)| k != "coord_crs").cloned().collect();
            if query_value(pairs, "dst_crs").is_none() {
                kept.push(("dst_crs".into(), "epsg:3857".into()));
            }
            own_pairs = kept;
            (Some(turned), own_pairs.as_slice())
        }
        None => (body, pairs),
    };
    if pq.has_temporal_windows()
        && ctx.only.is_none()
        && matches!(
            rest,
            ["tiles", _, _, _, _]
                | ["bbox", _]
                | ["bbox", _, _]
                | ["point", _]
                | ["statistics"]
        )
        || (pq.has_temporal_windows()
            && ctx.only.is_none()
            && rest.first().is_some_and(|f| *f == "feature" || f.starts_with("feature.")))
    {
        return Box::pin(bitemporal::handle_pgstac_temporal_mosaic(
            ctx, pg, base, rec, rest, body, as_posted, pq, pairs,
        ))
        .await;
    }
    match rest {
        ["info"] => {
            let mut search = search_json(rec);
            // titiler-pgstac leaves the compiled SQL out of a collection's description.
            if let (true, Some(obj)) = (base.starts_with("/collections/"), search.as_object_mut()) {
                obj.remove("_where");
                obj.remove("orderby");
            }
            json_resp(
                StatusCode::OK,
                &json!({ "search": search, "links": info_links(ctx.host, base, rec) }),
            )
        }
        [_, "tilejson.json" | "map.html"] if render_query_error(pairs).is_some() => {
            render_query_error(pairs).unwrap_or_else(not_found)
        }
        [_, "tilejson.json" | "map.html"]
            if query_value(pairs, "tile_format")
                .is_some_and(|f| !matches!(f, "png" | "npy" | "tif" | "tiff" | "jpeg" | "jpg" | "jp2" | "webp" | "pngraw")) =>
        {
            invalid_param("query", "tile_format", "Input should be an image format")
        }
        // A map with nothing to show is refused as its tiles would be.
        [_, "map.html"] if query_value(pairs, "assets").is_none() => missing_query_param("assets"),
        [_, "map.html"] if ["tilesize", "minzoom", "maxzoom"].iter().any(|k| query_value(pairs, k).is_some_and(|v| !py_whole(v))) => {
            invalid_param("query", "tilesize", "Input should be a valid integer")
        }
        // The WMTS document says the same with a 400.
        ["WMTSCapabilities.xml"]
            if render_query_error(&pairs.iter().filter(|(k, _)| k != "tilesize").cloned().collect::<Vec<_>>()).is_some() =>
        {
            detail(StatusCode::BAD_REQUEST, "a parameter of the tiles this document describes is not valid")
        }
        [tms, "tilejson.json"] => tilejson(ctx, base, rec, tms, pairs),
        [tms, "map.html"] => {
            let tilejson_url = format!(
                "{}{base}/{tms}/tilejson.json?{}",
                ctx.forwarded_prefix, ctx.raw_query
            );
            let mut resp = Response::new(crate::http::RespBody::Full(Full::new(Bytes::from(build_map_html(&tilejson_url)))));
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
            resp.headers_mut()
                .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            resp
        }
        ["WMTSCapabilities.xml"] => {
            let (minzoom, maxzoom, bounds) = match mosaic_extent(&rec.metadata, &[]) {
                Ok(e) => e,
                Err(r) => return r,
            };
            let source = WmtsSource {
                title: &rec.hash,
                bounds,
                minzoom,
                maxzoom,
                default_layers: layer_queries(&rec.metadata, true),
            };
            wmts(ctx, base, source, pairs)
        }
        ["tiles"] | ["tiles", _] if tileset_format_error(pairs).is_some() => tileset_format_error(pairs).unwrap_or_else(not_found),
        ["tiles"] => tilesets(ctx, base, &rec.metadata, pairs),
        ["tiles", tms] => tileset(ctx, base, &rec.metadata, tms, pairs),
        ["tiles", tms, zs, xs, ys, "assets"] => {
            let Some(tms_def) = cogzilla_tms::lookup_tms(tms) else {
                return invalid_param("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet");
            };
            let Ok(y) = ys.parse::<u32>() else {
                return detail(StatusCode::BAD_REQUEST, "invalid z/x/y tile coordinate");
            };
            if tms_def.id == "WebMercatorQuad" {
                match parse_zxy(zs, xs, y) {
                    Err(r) => r,
                    Ok(None) => json_resp(StatusCode::OK, &json!([])),
                    Ok(Some(t)) => tile_assets_geom(pg, &rec.hash, &tile_polygon(t), true, pairs).await,
                }
            } else {
                match parse_tms_addr(tms_def, zs, xs, y) {
                    Err(r) => r,
                    Ok(None) => json_resp(StatusCode::OK, &json!([])),
                    Ok(Some(addr)) => match tms_tile_polygon(tms_def, addr) {
                        Some(geom) => tile_assets_geom(pg, &rec.hash, &geom, false, pairs).await,
                        None => json_resp(StatusCode::OK, &json!([])),
                    },
                }
            }
        }
        ["tiles", _, _, _, _] if tile_bounds_error(pairs).is_some() => tile_bounds_error(pairs).unwrap_or_else(not_found),
        ["tiles", tms, zs, xs, ys] => {
            let Some(tms_def) = cogzilla_tms::lookup_tms(tms) else {
                return invalid_param("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet");
            };
            let Some((y, scale, ext)) = parse_y_scale_ext(ys) else {
                return invalid_param("path", "y", "Input should be a valid integer");
            };
            // Without an extension the format is chosen from the rendered pixels.
            let ext = if ys.contains('.') { ext.unwrap_or("") } else { "" };
            if tms_def.id == "WebMercatorQuad" {
                match parse_zxy(zs, xs, y) {
                    Err(r) => r,
                    Ok(_) if format_error(Some(ext)).is_some() => format_error(Some(ext)).unwrap_or_else(not_found),
                    Ok(None) if pq.assets.is_empty() => missing_query_param("assets"),
                    Ok(None) => no_content(),
                    Ok(Some(coord)) => tile(ctx, pg, &rec.hash, coord, scale, ext, pq, pairs).await,
                }
            } else {
                match parse_tms_addr(tms_def, zs, xs, y) {
                    Err(r) => r,
                    Ok(_) if format_error(Some(ext)).is_some() => format_error(Some(ext)).unwrap_or_else(not_found),
                    Ok(None) if pq.assets.is_empty() => missing_query_param("assets"),
                    Ok(None) => no_content(),
                    Ok(Some(addr)) => {
                        render_non_mercator_tms_tile(ctx, pg, &rec.hash, tms_def, addr, scale, ext, pq, pairs).await
                    }
                }
            }
        }
        [first, ..] if *first == "feature" || first.starts_with("feature.") => {
            feature_image(ctx, pg, &rec.hash, rest, body, pq, pairs).await
        }
        ["bbox", seg] => {
            // The format is part of the path here: `{minx},{miny},{maxx},{maxy}.{format}`.
            let Some((bbox, ext)) = parse_bbox4(seg) else {
                // Four numbers and a format nobody has is the format's fault.
                return match seg.rsplit_once('.') {
                    Some((numbers, ext)) if parse_bbox4(numbers).is_some() => format_error(Some(ext)).unwrap_or_else(not_found),
                    _ => not_found(),
                };
            };
            let Some(ext) = ext else {
                return invalid_param(
                    "path",
                    "format",
                    "Input should be 'png', 'npy', 'tif', 'tiff', 'jpeg', 'jpg', 'jp2', 'webp' or 'pngraw'",
                );
            };
            let size = match part_size_from_query(pairs) {
                Ok(s) => s,
                Err(r) => return r,
            };
            let polygon = bbox_polygon(bbox);
            part_image(ctx, pg, &rec.hash, &polygon, bbox, None, size, Some(ext), pq, pairs).await
        }
        ["bbox", bbox, "assets"] => {
            let Some(([w, s, e, n], None)) = parse_bbox4(bbox) else {
                return not_found();
            };
            let wgs84_box = if pq.coord_crs_3857 {
                let (w2, s2) = mercator_to_lonlat_deg(w, s);
                let (e2, n2) = mercator_to_lonlat_deg(e, n);
                Ok([w2, s2, e2, n2])
            } else if let Some(ref crs) = pq.coord_crs {
                crate::http::geo::bbox_to_wgs84([w, s, e, n], Some(crs)).map_err(|err| engine_error(&err))
            } else if let Some(raw) = query_value(pairs, "coord_crs") {
                match crate::http::parse_coord_crs_with_epsg(raw) {
                    Ok((_, 4326)) => Ok([w, s, e, n]),
                    Ok((crs, _)) => crate::http::geo::bbox_to_wgs84([w, s, e, n], Some(&crs)).map_err(|err| engine_error(&err)),
                    Err(_) => Err(invalid_param(
                        "query",
                        "coord_crs",
                        format!("Invalid CRS: '{raw}'"),
                    )),
                }
            } else {
                Ok([w, s, e, n])
            };
            let (box4, limits) = match (wgs84_box, parse_limits(pairs)) {
                (Err(r), _) | (_, Err(r)) => return r,
                (Ok(b), Ok(l)) => (b, l),
            };
            let polygon = bbox_polygon(box4);
            // A size matters only to the lean lookup, and this route has no size of its own:
            // without a usable one the box is sampled as a 1024-pixel picture would be.
            let size = match part_size_from_query(pairs) {
                Ok(PartSize::Query { max_size: None, width: None, height: None }) | Err(_) => {
                    PartSize::Query { max_size: Some(1024), width: None, height: None }
                }
                Ok(size) => size,
            };
            geometry_assets(pg, &rec.hash, polygon, limits, pairs, part_grid(size, box4)).await
        }
        ["bbox", seg, dims] => {
            let Some((bbox, None)) = parse_bbox4(seg) else {
                return not_found();
            };
            let (size, ext) = match path_size(dims, pairs) {
                Ok(parsed) => parsed,
                Err(resp) => return resp,
            };
            let polygon = bbox_polygon(bbox);
            part_image(ctx, pg, &rec.hash, &polygon, bbox, None, size, ext, pq, pairs)
                .await
        }
        ["statistics"] => mosaic_statistics(ctx, pg, &rec.hash, body, as_posted, pq, pairs).await,
        ["point", lonlat] => point_values(ctx, pg, &rec.hash, lonlat, &pq, pairs).await,
        ["point", lonlat, "assets"] => {
            let (lon, lat) = match point_coords(lonlat) {
                Ok(at) => at,
                Err(resp) => return resp,
            };
            let ((lon, lat), mut limits) = match (in_degrees(&pq, pairs, lon, lat), parse_limits(pairs)) {
                (Err(r), _) | (_, Err(r)) => return r,
                (Ok(at), Ok(l)) => (at, l),
            };
            // A point is never "covered", so every item under it is wanted.
            limits.exitwhenfull = false;
            limits.skipcovered = false;
            let point = json!({ "type": "Point", "coordinates": [lon, lat] });
            geometry_assets(pg, &rec.hash, point, limits, pairs, None).await
        }
        _ => not_found(),
    }
}

