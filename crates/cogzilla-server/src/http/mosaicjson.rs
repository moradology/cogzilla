//! `/mosaicjson/*` and `/mosaic/*` route family handlers (extracted from `http.rs` for #419).

use super::*;

pub(super) async fn handle<B>(
    ctx: RequestCtx<'_>,
    method: Method,
    segs: &[&str],
    pq: ParsedQuery,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix,
        if_none_match,
        accept,
    } = ctx;
    let engine = Arc::clone(engine);
    if pq.has_percentile_rescale() {
        return error_to_http_response(&EngineError::BadRequest(
            "rescale=auto / percentile rescale is not supported on multi-scene /mosaicjson or /mosaic routes; supply numeric min,max"
                .into(),
        ));
    }
// ------------------------------------------------------------------------
// Dynamic registration of spatial catalogs (MosaicJSON, STAC FeatureCollection,
// JSON array, or live STAC-API POST /search):
//   POST /mosaic/register
// ------------------------------------------------------------------------
if method == Method::POST && path == "/mosaic/register" {
    let res: Result<(Bytes, &'static str), EngineError> = async {
        let body_bytes = read_limited_body(req.into_body()).await?;
        let spec: serde_json::Value = serde_json::from_slice(&body_bytes)
            .map_err(|e| EngineError::BadRequest(format!("invalid JSON body: {e}")))?;
        let name = spec
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| {
                !s.is_empty()
                    && *s != "tiles"
                    && *s != "register"
                    && !s.contains('/')
                    && !s.contains('?')
                    && !s.contains('#')
                    && !s.chars().any(|c| c.is_whitespace())
            })
            .ok_or_else(|| {
                EngineError::BadRequest("missing valid 'name' for mosaic catalog".into())
            })?
            .to_string();

        let catalog: Arc<dyn SceneCatalog> = if let Some(cat_val) = spec.get("catalog") {
            load_catalog_json_str(&cat_val.to_string()).map_err(EngineError::BadRequest)?
        } else if let Some(search_url) = spec.get("stac_api_url").and_then(|v| v.as_str()) {
            cogzilla_io::check_uri_allowed(search_url)?;
            let mut search_body = serde_json::Map::new();
            for k in ["collections", "bbox", "datetime", "limit", "query", "filter"] {
                if let Some(v) = spec.get(k) {
                    search_body.insert(k.to_string(), v.clone());
                }
            }
            let resp = engine
                .store
                .client
                .post(search_url)
                .header("content-type", "application/json")
                .body(serde_json::Value::Object(search_body).to_string())
                .send()
                .await
                .map_err(|e| match cogzilla_io::io_error_from_reqwest(e) {
                    io_err if io_err.is_fatal() => EngineError::Io(io_err),
                    other => EngineError::BadRequest(format!("STAC API search failed: {other}")),
                })?;
            if !resp.status().is_success() {
                return Err(EngineError::BadRequest(format!(
                    "STAC API search returned HTTP {}",
                    resp.status()
                )));
            }
            let body_bytes = cogzilla_io::read_response_capped(resp, MAX_POST_BODY_BYTES)
                .await
                .map_err(|e| {
                    EngineError::BadRequest(format!("STAC API response read failed: {e}"))
                })?;
            let text = String::from_utf8_lossy(&body_bytes);
            load_catalog_json_str(&text).map_err(EngineError::BadRequest)?
        } else if let Some(gp_url) = spec
            .get("geoparquet_url")
            .and_then(|v| v.as_str())
            .or_else(|| {
                spec.get("url")
                    .and_then(|v| v.as_str())
                    .filter(|u| crate::geoparquet_catalog::is_geoparquet_path(u))
            })
        {
            let opts = geoparquet_opts_from_json(&spec);
            crate::geoparquet_catalog::GeoparquetCatalog::open(
                Arc::clone(&engine.store),
                gp_url,
                opts,
            )
            .await?
        } else {
            return Err(EngineError::BadRequest(
                "expected 'catalog', 'stac_api_url', or 'geoparquet_url' in /mosaic/register body"
                    .into(),
            ));
        };

        let count = catalog.len();
        let bounds = catalog.bounds_wgs84();
        if engine.catalog_count() >= 256 && engine.get_catalog(&name).is_none() {
            return Err(EngineError::BadRequest(
                "maximum registered mosaic catalogs (256) reached".into(),
            ));
        }
        engine.register_catalog(name.clone(), catalog);
        engine.tile_cache.clear();
        let mut resp_json = serde_json::json!({
            "name": name,
            "scenes": count,
            "tiles_url": format!("{forwarded_prefix}/mosaic/{name}/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}.png"),
        });
        if let Some(b) = bounds
            && let Some(obj) = resp_json.as_object_mut()
        {
            obj.insert("bounds".into(), serde_json::json!(b));
        }
        let body = resp_json.to_string();
        Ok((Bytes::from(body), "application/json"))
    }
    .await;
    return to_http_response(&engine, res, if_none_match);
}

// ------------------------------------------------------------------------
// TiTiler MosaicJSON Router:
//   GET  /mosaicjson/info?url=...
//   GET  /mosaicjson/bounds?url=...
//   GET  /mosaicjson/tiles?url=...
//   GET  /mosaicjson/tiles/{tms}?url=...
//   GET  /mosaicjson/point/{lon},{lat}?url=...
//   GET  /mosaicjson/{tms}/tilejson.json?url=...
//   GET  /mosaicjson/{tms}/WMTSCapabilities.xml?url=...
//   GET  /mosaicjson/{tms}/map.html?url=...
//   GET  /mosaicjson/tiles/{tms}/{z}/{x}/{y}[@scale][.{ext}]?url=...
//   POST /mosaicjson/validate
// ------------------------------------------------------------------------
if matches!(segs, ["mosaicjson", "statistics"]) && matches!(method, Method::GET | Method::POST) {
    return match handle_mosaic_statistics(&engine, &method, pq, req).await {
        Ok(r) => r,
        Err(e) => error_to_http_response(&e),
    };
}
if method == Method::POST && segs.first() == Some(&"mosaicjson") {
    let mj_url = pq.urls.first().cloned();
    let mut geo_meta: Option<([f64; 4], Option<u16>, bool)> = None;
    let mut x_assets: Vec<String> = Vec::new();
    let res: Result<(Bytes, &'static str), EngineError> = match segs {
        ["mosaicjson", "validate"] => async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            let text = std::str::from_utf8(&body_bytes)
                .map_err(|e| EngineError::BadRequest(format!("invalid UTF-8 body: {e}")))?;
            let mj = MosaicJsonCatalog::from_json_str(text).map_err(EngineError::BadRequest)?;
            let clean = strip_null_object_fields(mj.raw_json.clone());
            Ok((Bytes::from(clean.to_string()), "application/json"))
        }
        .await,
        ["mosaicjson", "points"] => async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            analytics::handle_mosaic_points(&engine, &pq, &body_bytes).await
        }
        .await,
        ["mosaicjson", "profile"] => async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            analytics::handle_mosaic_profile(&engine, &pq, raw_query, &body_bytes).await
        }
        .await,
        ["mosaicjson", feat_ext]
            if *feat_ext == "feature" || feat_ext.starts_with("feature.") =>
        async {
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let body_bytes = read_limited_body(req.into_body()).await?;
            let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
                .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
            let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
            let urls = query_mosaicjson_wgs84_bbox(&mj, bbox);
            let ext = feat_ext
                .strip_prefix("feature.")
                .or(pq.format_param.as_deref())
                .unwrap_or("png");
            let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
            let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(&pq)
                .unwrap_or((cogzilla_proj::CrsModel::Geographic, 4326));
            let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
                mask.raw_bbox
            } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
                b
            } else {
                reproject_wgs84_bounds(bbox, &dst_crs)?
            };
            let (def_w, def_h) = aspect_preserving_dims(out_bbox, pq.max_size);
            let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq.width, pq.height);
            let mask_opt = pq.shape_mask.then_some(&mask);
            let (data, used) = render_mosaic_bbox_composite(
                &engine, &urls, out_bbox, &dst_crs, out_w, out_h, mask_opt, &pq, fmt, ct, dst_epsg,
            )
            .await?;
            let data = mosaic_array_in_its_type(
                &engine,
                array_asked(&pq, segs.last()),
                &used,
                pq.pixel_selection,
                data,
            )
            .await;
            x_assets = used;
            geo_meta = Some((out_bbox, Some(dst_epsg), false));
            Ok((data, ct))
        }
        .await,
        ["mosaicjson", "feature", dims_ext] => async {
            let (out_w, out_h, ext_opt) = parse_wxh_ext(dims_ext).map_err(EngineError::BadRequest)?;
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let body_bytes = read_limited_body(req.into_body()).await?;
            let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
                .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
            let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
            let urls = query_mosaicjson_wgs84_bbox(&mj, bbox);
            let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
            let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
            let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(&pq)
                .unwrap_or((cogzilla_proj::CrsModel::Geographic, 4326));
            let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
                mask.raw_bbox
            } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
                b
            } else {
                reproject_wgs84_bounds(bbox, &dst_crs)?
            };
            let mask_opt = pq.shape_mask.then_some(&mask);
            let (data, used) = render_mosaic_bbox_composite(
                &engine, &urls, out_bbox, &dst_crs, out_w, out_h, mask_opt, &pq, fmt, ct, dst_epsg,
            )
            .await?;
            let data = mosaic_array_in_its_type(
                &engine,
                array_asked(&pq, segs.last()),
                &used,
                pq.pixel_selection,
                data,
            )
            .await;
            x_assets = used;
            geo_meta = Some((out_bbox, Some(dst_epsg), false));
            Ok((data, ct))
        }
        .await,
        _ => Err(EngineError::NotFound(path.to_string())),
    };
    let mut resp = to_http_response(&engine, res, if_none_match);
    if let Some((bbox, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
    }
    attach_x_assets(&mut resp, &x_assets);
    return resp;
}

if method == Method::GET
    && segs.first() == Some(&"mosaicjson")
    && !matches!(
        segs,
        ["mosaicjson", "validate" | "statistics" | "feature" | "points" | "profile", ..]
    )
{
    let mj_url = pq.urls.first().cloned();
    let mut geo_meta: Option<([f64; 4], Option<u16>, bool)> = None;
    let mut x_assets: Vec<String> = Vec::new();
    let res: Result<(Bytes, &'static str), EngineError> = match segs {
        ["mosaicjson"] => async {
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let clean = strip_null_object_fields(mj.raw_json.clone());
            Ok((Bytes::from(clean.to_string()), "application/json"))
        }
        .await,
        ["mosaicjson", "viewer"] => {
            let tj_url = format!("{forwarded_prefix}/mosaicjson/WebMercatorQuad/tilejson.json?{raw_query}");
            Ok((Bytes::from(build_map_html(&tj_url)), "text/html; charset=utf-8"))
        }
        ["mosaicjson", "info"] => async {
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let mut info = mj.info_json();
            apply_info_bounds_crs(&mut info, mj.bounds, pq.bounds_crs.as_ref())?;
            Ok((Bytes::from(info.to_string()), "application/json"))
        }
        .await,
        ["mosaicjson", "info.geojson"] => async {
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let mut props = mj.info_json();
            apply_info_bounds_crs(&mut props, mj.bounds, pq.bounds_crs.as_ref())?;
            let [w, s, e, n] = mj.bounds;
            let feat = serde_json::json!({
                "type": "Feature",
                "bbox": mj.bounds,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
                },
                "properties": props
            });
            Ok((Bytes::from(feat.to_string()), "application/geo+json"))
        }
        .await,
        ["mosaicjson", "assets"] => async {
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let assets: Vec<String> = if let Some(b) = pq.bbox_param {
                let b = resolve_input_bbox(b, pq.coord_crs.as_ref())?;
                let wgs_bbox = bbox_to_wgs84(b, pq.coord_crs.as_ref())?;
                query_mosaicjson_wgs84_bbox(&mj, wgs_bbox)
            } else {
                let [mx0, my0, mx1, my1] = crate::catalog::wgs84_bbox_to_3857(mj.bounds);
                mj.query_bbox_3857(mx0, my0, mx1, my1)
            };
            Ok((Bytes::from(serde_json::json!(assets).to_string()), "application/json"))
        }
        .await,
        ["mosaicjson", "bounds"] => async {
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let bounds = if let Some((ref dst, _)) = pq.bounds_crs {
                reproject_wgs84_bounds(mj.bounds, dst)?
            } else {
                mj.bounds
            };
            let body = serde_json::json!({ "bounds": bounds }).to_string();
            Ok((Bytes::from(body), "application/json"))
        }
        .await,
        ["mosaicjson", "bbox", bbox_seg] => async {
            let Some((raw_bbox, ext_opt)) = parse_bbox4(bbox_seg) else {
                return Err(EngineError::BadRequest("invalid bbox".into()));
            };
            let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
            let urls = query_mosaicjson_wgs84_bbox(&mj, wgs_bbox);
            let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
            let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
            let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(&pq).unwrap_or({
                if pq.coord_crs_3857 {
                    (cogzilla_proj::CrsModel::Epsg3857, 3857)
                } else {
                    (cogzilla_proj::CrsModel::Geographic, 4326)
                }
            });
            let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
                bbox
            } else {
                reproject_wgs84_bounds(wgs_bbox, &dst_crs)?
            };
            let (def_w, def_h) = aspect_preserving_dims(out_bbox, pq.max_size);
            let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq.width, pq.height);
            let (data, used) = render_mosaic_bbox_composite(
                &engine, &urls, out_bbox, &dst_crs, out_w, out_h, None, &pq, fmt, ct, dst_epsg,
            )
            .await?;
            let data = mosaic_array_in_its_type(
                &engine,
                array_asked(&pq, segs.last()),
                &used,
                pq.pixel_selection,
                data,
            )
            .await;
            x_assets = used;
            geo_meta = Some((out_bbox, Some(dst_epsg), false));
            Ok((data, ct))
        }
        .await,
        ["mosaicjson", "bbox", bbox_seg, "assets"] => async {
            let Some((raw_bbox, _)) = parse_bbox4(bbox_seg) else {
                return Err(EngineError::BadRequest("invalid bbox".into()));
            };
            let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
            let urls = query_mosaicjson_wgs84_bbox(&mj, wgs_bbox);
            Ok((Bytes::from(serde_json::json!(urls).to_string()), "application/json"))
        }
        .await,
        ["mosaicjson", "bbox", bbox_seg, dims_ext] => async {
            let Some((raw_bbox, _)) = parse_bbox4(bbox_seg) else {
                return Err(EngineError::BadRequest("invalid bbox".into()));
            };
            let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
            let (out_w, out_h, ext_opt) = parse_wxh_ext(dims_ext).map_err(EngineError::BadRequest)?;
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
            let urls = query_mosaicjson_wgs84_bbox(&mj, wgs_bbox);
            let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
            let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
            let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(&pq).unwrap_or({
                if pq.coord_crs_3857 {
                    (cogzilla_proj::CrsModel::Epsg3857, 3857)
                } else {
                    (cogzilla_proj::CrsModel::Geographic, 4326)
                }
            });
            let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
                bbox
            } else {
                reproject_wgs84_bounds(wgs_bbox, &dst_crs)?
            };
            let (data, used) = render_mosaic_bbox_composite(
                &engine, &urls, out_bbox, &dst_crs, out_w, out_h, None, &pq, fmt, ct, dst_epsg,
            )
            .await?;
            let data = mosaic_array_in_its_type(
                &engine,
                array_asked(&pq, segs.last()),
                &used,
                pq.pixel_selection,
                data,
            )
            .await;
            x_assets = used;
            geo_meta = Some((out_bbox, Some(dst_epsg), false));
            Ok((data, ct))
        }
        .await,
        ["mosaicjson", "tiles"] => async {
            let bounds = if let Some(ref u) = mj_url {
                crate::engine::tolerate_asset_failure(load_mosaicjson(&engine, u).await)?
                    .map(|m| m.bounds)
            } else {
                None
            };
            let body = build_ogc_tilesets_list(
                host,
                forwarded_prefix,
                "mosaicjson",
                raw_query,
                bounds,
            )
            .to_string();
            Ok((Bytes::from(body), "application/json"))
        }
        .await,
        ["mosaicjson", "tiles", tms] => async {
            if let Some(tms_def) = crate::tms::lookup_tms(tms) {
                let (bounds, minz, maxz) = if let Some(ref u) = mj_url {
                    match crate::engine::tolerate_asset_failure(
                        load_mosaicjson(&engine, u).await,
                    )? {
                        Some(m) => (
                            Some(m.bounds),
                            pq.minzoom.or(Some(m.minzoom)),
                            pq.maxzoom.or(Some(m.maxzoom)),
                        ),
                        None => (None, pq.minzoom, pq.maxzoom),
                    }
                } else {
                    (None, pq.minzoom, pq.maxzoom)
                };
                let body = build_ogc_tileset_json(
                    host,
                    forwarded_prefix,
                    "mosaicjson",
                    tms_def,
                    raw_query,
                    bounds,
                    minz,
                    maxz,
                )
                .to_string();
                Ok((Bytes::from(body), "application/json"))
            } else {
                Err(EngineError::NotFound(format!(
                    "unknown TileMatrixSet '{tms}'"
                )))
            }
        }
        .await,
        ["mosaicjson", "point", coord] => async {
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let Some((x, y)) = parse_point_coord(coord) else {
                return Err(EngineError::BadRequest(
                    "expected /mosaicjson/point/{lon},{lat}".into(),
                ));
            };
            let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
            let (mx, my) = if pq.coord_crs_3857 {
                (x, y)
            } else {
                lonlat_deg_to_mercator(lon, lat)
            };
            let urls = mj.query_bbox_3857(mx, my, mx, my);
            let mut assets_out = Vec::new();
            let mut opened_any = false;
            let mut last_open_err: Option<EngineError> = None;
            for asset_url in urls.into_iter().take(16) {
                let cog = match engine.store.open_uri(&asset_url).await.map(|c| engine.store.with_nodata(&c, pq.nodata)) {
                    Ok(c) => {
                        opened_any = true;
                        c
                    }
                    Err(e) if e.is_fatal() => {
                        return Err(EngineError::Io(e));
                    }
                    Err(e) => {
                        last_open_err = Some(crate::engine::asset_fetch_error(&asset_url, e));
                        continue;
                    }
                };
                match query_point(&engine, &cog, lon, lat, pq.unscale, pq.nodata).await {
                    Ok(mut pt) => {
                        apply_point_filters(&mut pt, pq.expr_raw.as_deref(), &pq.bidx)?;
                        let vals = pt["values"].clone();
                        let names = pt["band_names"].clone();
                        let descs = pt
                            .get("band_descriptions")
                            .cloned()
                            .unwrap_or_else(|| names.clone());
                        assets_out.push(serde_json::json!({
                            "name": asset_url,
                            "values": vals,
                            "band_names": names,
                            "band_descriptions": descs,
                        }));
                    }
                    Err(EngineError::NotFound(_)) => continue,
                    Err(e) => return Err(e),
                }
            }
            if assets_out.is_empty() {
                if !opened_any
                    && let Some(err) = last_open_err
                {
                    return Err(err);
                }
                return Err(EngineError::NoContent);
            }
            let body = serde_json::json!({
                "coordinates": [x, y],
                "assets": assets_out,
            })
            .to_string();
            Ok((Bytes::from(body), "application/json"))
        }
        .await,
        ["mosaicjson", _, "WMTSCapabilities.xml"] | ["mosaicjson", "WMTSCapabilities.xml"] => {
            async {
                let explicit_tms = (segs.len() == 3).then_some(segs[1]);
                if let Some(tms) = explicit_tms
                    && crate::tms::lookup_tms(tms).is_none()
                {
                    return Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")));
                }
                let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
                let mj = load_mosaicjson(&engine, &u).await?;
                let (minz, maxz) =
                    resolve_zoom_range(mj.minzoom, mj.maxzoom, pq.minzoom, pq.maxzoom);
                let fmt = pq.tile_format.as_deref().unwrap_or("png");
                let scale = pq.tile_scale.unwrap_or(1);
                let tile_q = filter_tile_template_query(raw_query);
                let xml = if let Some(tms) = explicit_tms {
                    build_wmts_capabilities(
                        host,
                        "mosaicjson",
                        tms,
                        "MosaicJSON",
                        mj.bounds,
                        minz,
                        maxz,
                        fmt,
                        scale,
                        &tile_q,
                        raw_query,
                        pq.use_epsg,
                    )
                } else {
                    let entries: Vec<(&str, u8, u8)> = crate::tms::ALL_TMS
                        .iter()
                        .map(|t| (t.id, minz, maxz))
                        .collect();
                    build_wmts_capabilities_multi(
                        host,
                        "mosaicjson",
                        &entries,
                        None,
                        "MosaicJSON",
                        mj.bounds,
                        fmt,
                        scale,
                        &tile_q,
                        raw_query,
                        pq.use_epsg,
                    )
                };
                Ok((Bytes::from(xml), "application/xml"))
            }
            .await
        }
        ["mosaicjson", _, "tilejson.json"] | ["mosaicjson", "tilejson.json"] => async {
            let tms = if segs.len() == 3 { segs[1] } else { "WebMercatorQuad" };
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let center = serde_json::json!([
                0.5 * (mj.bounds[0] + mj.bounds[2]),
                0.5 * (mj.bounds[1] + mj.bounds[3]),
                mj.minzoom,
            ]);
            let mut tj = serde_json::json!({
                "tilejson": "3.0.0",
                "version": mj.doc_version,
                "scheme": "xyz",
                "tiles": [],
                "minzoom": mj.minzoom,
                "maxzoom": mj.maxzoom,
                "bounds": mj.bounds,
                "center": center,
                "raster_layers": {},
            });
            apply_tilejson_overrides(&mut tj, &pq, host, "mosaicjson", tms, raw_query);
            Ok((Bytes::from(tj.to_string()), "application/json"))
        }
        .await,
        ["mosaicjson", tms, "layer.json"] => {
            terrain::handle_mosaicjson_layer_json(
                &engine,
                &pq,
                host,
                mj_url.as_deref(),
                tms,
                raw_query,
            )
            .await
        }
        ["mosaicjson", "layer.json"] => {
            terrain::handle_mosaicjson_layer_json(
                &engine,
                &pq,
                host,
                mj_url.as_deref(),
                "WorldCRS84Quad",
                raw_query,
            )
            .await
        }
        ["mosaicjson", _, "map.html"] | ["mosaicjson", "map.html"] => {
            let tms = if segs.len() == 3 { segs[1] } else { "WebMercatorQuad" };
            let tj_url =
                format!("{forwarded_prefix}/mosaicjson/{tms}/tilejson.json?{raw_query}");
            Ok((Bytes::from(build_map_html(&tj_url)), "text/html; charset=utf-8"))
        }
        ["mosaicjson", "point", coord, "assets"] => async {
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let Some((x, y)) = parse_point_coord(coord) else {
                return Err(EngineError::BadRequest("expected /mosaicjson/point/{lon},{lat}/assets".into()));
            };
            let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
            let (mx, my) = lonlat_deg_to_mercator(lon, lat);
            let eps = 1e-6;
            let urls = mj.query_bbox_3857(mx - eps, my - eps, mx + eps, my + eps);
            Ok((Bytes::from(serde_json::json!(urls).to_string()), "application/json"))
        }
        .await,
        ["mosaicjson", "tiles", tms, zs, xs, ys, "assets"] => async {
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let (Some(z), Some(x), Some(y)) = (parse_u8_like(zs), parse_u32_like(xs), parse_u32_like(ys)) else {
                return Err(EngineError::BadRequest("invalid z/x/y tile coord".into()));
            };
            if z > 30 {
                return Err(EngineError::NotFound(format!("invalid zoom level z={z} (expected 0..=30)")));
            }
            let urls = if *tms == "WebMercatorQuad" {
                let max_xy = 1u64 << (z as u32);
                if (x as u64) >= max_xy || (y as u64) >= max_xy {
                    return Err(EngineError::NotFound(format!(
                        "tile coordinate ({x}, {y}) out of range for WebMercatorQuad z={z} (expected x, y < {max_xy})"
                    )));
                }
                let b = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, 256);
                mj.query_bbox_3857(b[0], b[1], b[2], b[3])
            } else {
                let Some(tms_def) = crate::tms::lookup_tms(tms) else {
                    return Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")));
                };
                let Some(tb) = tms_def.tile_bounds(z, x, y, pq.buffer, 256) else {
                    return Err(EngineError::NotFound(format!(
                        "tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"
                    )));
                };
                let dst_crs = tms_def.crs_model()?;
                let wgs = bbox_to_wgs84(tb, Some(&dst_crs))?;
                query_mosaicjson_wgs84_bbox(&mj, wgs)
            };
            Ok((Bytes::from(serde_json::json!(urls).to_string()), "application/json"))
        }
        .await,
        ["mosaicjson", "tiles", zs, xs, ys, "assets"]
        | ["mosaicjson", zs, xs, ys, "assets"] => async {
            let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
            let mj = load_mosaicjson(&engine, &u).await?;
            let (Some(z), Some(x), Some(y)) = (parse_u8_like(zs), parse_u32_like(xs), parse_u32_like(ys)) else {
                return Err(EngineError::BadRequest("invalid z/x/y tile coord".into()));
            };
            if z > 30 {
                return Err(EngineError::NotFound(format!("invalid zoom level z={z} (expected 0..=30)")));
            }
            let max_xy = 1u64 << (z as u32);
            if (x as u64) >= max_xy || (y as u64) >= max_xy {
                return Err(EngineError::NotFound(format!(
                    "tile coordinate ({x}, {y}) out of range for WebMercatorQuad z={z} (expected x, y < {max_xy})"
                )));
            }
            let b = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, 256);
            let urls = mj.query_bbox_3857(b[0], b[1], b[2], b[3]);
            Ok((Bytes::from(serde_json::json!(urls).to_string()), "application/json"))
        }
        .await,
        ["mosaicjson", "tiles", _, zs, xs, ys]
        | ["mosaicjson", "tiles", zs, xs, ys] => {
            let tms = if segs.len() == 6 { segs[2] } else { "WebMercatorQuad" };
            if let (Some(z), Some(x), Some((y, _sc, ext))) = (
                parse_u8_like(zs),
                parse_u32_like(xs),
                parse_y_scale_ext(ys),
            ) && terrain::is_terrain_tile_request(ext, pq.format_param.as_deref())
            {
                let (params, _) = match terrain::terrain_tile_params(&pq, z, accept) {
                    Ok(p) => p,
                    Err(e) => return error_to_http_response(&e),
                };
                let t_key =
                    terrain::terrain_cache_key(path, raw_query, params.include_oct_normals, None);
                let mj_u = mj_url.as_deref();
                let cached = engine
                    .tile_cache
                    .get_or_render(t_key, || {
                        terrain::handle_mosaicjson_terrain_tile(
                            &engine,
                            &pq,
                            accept,
                            mj_u,
                            tms,
                            z,
                            x,
                            y,
                        )
                    })
                    .await;
                return to_http_response_cached(&engine, cached, if_none_match);
            }
            let cache_key = format!("{path}?{raw_query}");
            if let (Some(u), Some(z), Some(x), Some((y, _, _))) = (
                mj_url.as_deref(),
                parse_u8_like(zs),
                parse_u32_like(xs),
                parse_y_scale_ext(ys),
            ) && let Some(mj) = engine.mosaicjson_cache.get(u)
                && let Some(tms_def) = crate::tms::lookup_tms(tms)
                && let Some(b) = tms_def.tile_bounds(z, x, y, pq.buffer, 256)
            {
                let urls = if tms_def.id == "WebMercatorQuad" {
                    mj.query_bbox_3857(b[0], b[1], b[2], b[3])
                } else {
                    mj.query_bbox_3857(-20_037_508.34, -20_037_508.34, 20_037_508.34, 20_037_508.34)
                };
                let _ = engine.store.ensure_uris_fresh(&urls).await;
                engine.sync_tile_cache_epoch();
            }
            let failed_assets = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
            let failed_assets_inner = failed_assets.clone();
            let cached = engine
                .tile_cache
                .get_or_render(cache_key, || async {
                    let u = mj_url
                        .ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
                    let mj = load_mosaicjson(&engine, &u).await?;
                    let (Some(z), Some(x), Some((y, sc, ext))) = (
                        parse_u8_like(zs),
                        parse_u32_like(xs),
                        parse_y_scale_ext(ys),
                    ) else {
                        return Err(EngineError::BadRequest(
                            "invalid /mosaicjson/tiles coordinate path".into(),
                        ));
                    };
                    if z > 30 {
                        return Err(EngineError::NotFound(format!(
                            "invalid zoom level z={z} (expected 0..=30)"
                        )));
                    }
                    let tile = TileCoord { z, x, y };
                    let auto_fmt = ext.is_none() && pq.format_param.is_none();
                    if tms != "WebMercatorQuad" {
                        let tms_def = crate::tms::lookup_tms(tms).ok_or_else(|| {
                            EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'"))
                        })?;
                        let query_ts = match sc {
                            Some(s) if (1..=4).contains(&s) => s * 256,
                            _ => pq.tile_size,
                        };
                        let tb = tms_def
                            .tile_bounds(z, x, y, pq.buffer, query_ts)
                            .ok_or_else(|| {
                                EngineError::NotFound(format!(
                                    "tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"
                                ))
                            })?;
                        let dst_crs = tms_def.crs_model()?;
                        let wgs = bbox_to_wgs84(tb, Some(&dst_crs))?;
                        let urls = query_mosaicjson_wgs84_bbox(&mj, wgs);
                        let empty_default_bands = if pq.bidx.is_empty()
                            && (pq.colormap_explicit || pq.custom_colormap_json.is_some())
                        {
                            1
                        } else {
                            3
                        };
                        let (mut treq, ct) = build_tile_request_for_tms(
                            Some(&engine),
                            tile,
                            sc,
                            ext,
                            &pq,
                            empty_default_bands,
                            cogzilla_raster::SampleType::Uint8,
                            tms,
                            None,
                            true,
                        )?;
                        validate_mosaic_tile_params(&pq, treq.tile_size)?;
                        let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
                        if auto_fmt {
                            treq.format = OutputFormat::RawRgba;
                        }
                        if urls.is_empty() {
                            if !wgs84_bboxes_intersect(wgs, mj.bounds) {
                                return Err(EngineError::NotFound(format!(
                                    "Tile {tms}/{z}/{x}/{y} is outside mosaic bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                                    mj.bounds[0], mj.bounds[1], mj.bounds[2], mj.bounds[3]
                                )));
                            }
                            return Err(EngineError::NoContent);
                        }
                        let (data, used) = render_mosaic_bbox_composite(
                            &engine,
                            &urls,
                            tb,
                            &dst_crs,
                            out_dim,
                            out_dim,
                            None,
                            &pq,
                            treq.format,
                            if auto_fmt { "application/octet-stream" } else { ct },
                            tms_def.epsg,
                        )
                        .await?;
                        if auto_fmt {
                            return Ok(encode_auto_image(
                                out_dim as usize,
                                out_dim as usize,
                                &data,
                                pq.jpeg_quality,
                                pq.return_mask,
                            ));
                        }
                        let data = mosaic_array_in_its_type(
                            &engine,
                            array_asked(&pq, segs.last()),
                            &used,
                            pq.pixel_selection,
                            data,
                        )
                        .await;
                        return Ok((data, ct));
                    }
                    let query_ts = match sc {
                        Some(s) if (1..=4).contains(&s) => s * 256,
                        _ => pq.tile_size,
                    };
                    let buf_bbox =
                        web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, query_ts);
                    let urls = mj.query_bbox_3857(
                        buf_bbox[0],
                        buf_bbox[1],
                        buf_bbox[2],
                        buf_bbox[3],
                    );
                    if urls.is_empty() {
                        let empty_default_bands = if pq.bidx.is_empty()
                            && (pq.colormap_explicit || pq.custom_colormap_json.is_some())
                        {
                            1
                        } else {
                            3
                        };
                        let (treq, _) = build_tile_request(
                            Some(&engine),
                            tile,
                            sc,
                            ext,
                            &pq,
                            empty_default_bands,
                            cogzilla_raster::SampleType::Uint8,
                            false,
                            None,
                        )?;
                        validate_mosaic_tile_params(&pq, treq.tile_size)?;
                        let (lo0, la0) = mercator_to_lonlat_deg(buf_bbox[0], buf_bbox[1]);
                        let (lo1, la1) = mercator_to_lonlat_deg(buf_bbox[2], buf_bbox[3]);
                        let tile_wgs = [lo0.min(lo1), la0.min(la1), lo0.max(lo1), la0.max(la1)];
                        if !wgs84_bboxes_intersect(tile_wgs, mj.bounds) {
                            Err(EngineError::NotFound(format!(
                                "Tile WebMercatorQuad/{z}/{x}/{y} is outside mosaic bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                                mj.bounds[0], mj.bounds[1], mj.bounds[2], mj.bounds[3]
                            )))
                        } else {
                            Err(EngineError::NoContent)
                        }
                    } else {
                        let first_cog = open_first_mosaic_cog(&engine, &urls).await?;
                        let db = first_cog.index.full_res().samples_per_pixel;
                        let st = first_cog.index.full_res().sample_type;
                        let (mut treq, ct) = build_tile_request(
                            Some(&engine),
                            tile,
                            sc,
                            ext,
                            &pq,
                            db,
                            st,
                            false,
                            Some(&first_cog),
                        )?;
                        validate_mosaic_tile_params(&pq, treq.tile_size)?;
                        if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
                            treq.format = geotiff_render_format(
                                treq.format,
                                ct,
                                &pq,
                                Some(&first_cog),
                                &treq.bands,
                                st,
                                pq.return_mask && pq.pixel_selection == Selection::First,
                            );
                        }
                        let ts = treq.tile_size;
                        if auto_fmt {
                            treq.format = OutputFormat::RawRgba;
                        }
                        let fmt = treq.format;
                        let out_dim = (ts as f32 + 2.0 * pq.buffer).round() as u32;
                        let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, ts);
                        let mut failed = Vec::new();
                        let b = render_mosaic_tile_styled(
                            &engine,
                            &urls,
                            treq,
                            &pq,
                            first_cog.index.color_map.is_some(),
                            &mut failed,
                        )
                        .await?;
                        if !failed.is_empty() {
                            *failed_assets_inner.lock().unwrap_or_else(|e| e.into_inner()) = failed;
                        }
                        let (data, ct) = finalize_image_output(
                            b,
                            ct,
                            fmt,
                            auto_fmt,
                            out_dim,
                            out_dim,
                            buf_bbox,
                            3857,
                            pq.jpeg_quality,
                            pq.return_mask,
                        );
                        let data = mosaic_array_in_its_type(
                            &engine,
                            array_asked(&pq, segs.last()),
                            &urls,
                            pq.pixel_selection,
                            data,
                        )
                        .await;
                        Ok((data, ct))
                    }
                })
                .await;
            let mut resp = to_http_response_cached(&engine, cached, if_none_match);
            let failed = failed_assets.lock().unwrap_or_else(|e| e.into_inner()).clone();
            attach_x_failed_assets(&mut resp, &failed);
            if let (Some(z), Some(x), Some((y, sc, _))) =
                (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
            {
                attach_tile_geo_headers(&mut resp, tms, z, x, y, sc, &pq);
                if resp.status() == StatusCode::OK
                    && let Some(u) = pq.urls.first().map(String::as_str)
                    && let Some(mj) = engine.mosaicjson_cache.get(u)
                {
                    let query_ts = match sc {
                        Some(s) if (1..=4).contains(&s) => s * 256,
                        _ => pq.tile_size,
                    };
                    let tile_assets = if tms == "WebMercatorQuad" {
                        let b = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, query_ts);
                        mj.query_bbox_3857(b[0], b[1], b[2], b[3])
                    } else if let Some(tms_def) = crate::tms::lookup_tms(tms)
                        && let Some(tb) = tms_def.tile_bounds(z, x, y, pq.buffer, query_ts)
                        && let Ok(dst_crs) = tms_def.crs_model()
                        && let Ok(wgs) = bbox_to_wgs84(tb, Some(&dst_crs))
                    {
                        query_mosaicjson_wgs84_bbox(&mj, wgs)
                    } else {
                        Vec::new()
                    };
                    let ok_assets: Vec<String> = tile_assets
                        .into_iter()
                        .filter(|a| !failed.contains(a))
                        .collect();
                    attach_x_assets(&mut resp, &ok_assets);
                }
            }
            return resp;
        }
        _ => Err(EngineError::NotFound(path.to_string())),
    };
    let mut resp = to_http_response(&engine, res, if_none_match);
    if let Some((bbox, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
    }
    attach_x_assets(&mut resp, &x_assets);
    return resp;
}

if method == Method::GET && segs == ["mosaic", "layer.json"] {
    let res = terrain::handle_dynamic_mosaic_layer_json(
        &engine,
        &pq,
        host,
        "WorldCRS84Quad",
        raw_query,
    )
    .await;
    return to_http_response(&engine, res, if_none_match);
}

if method == Method::GET && segs.len() == 3 && segs[0] == "mosaic" && segs[2] == "layer.json" {
    let seg1 = segs[1];
    let res = if crate::tms::lookup_tms(seg1).is_some() {
        terrain::handle_dynamic_mosaic_layer_json(&engine, &pq, host, seg1, raw_query).await
    } else if let Some(catalog) = engine.get_catalog(seg1) {
        terrain::handle_catalog_mosaic_layer_json(
            &pq,
            host,
            seg1,
            &catalog,
            "WorldCRS84Quad",
            raw_query,
        )
        .await
    } else {
        Err(EngineError::NotFound(format!(
            "mosaic catalog or TileMatrixSet '{seg1}'"
        )))
    };
    return to_http_response(&engine, res, if_none_match);
}

if method == Method::GET && segs.len() == 4 && segs[0] == "mosaic" && segs[3] == "layer.json" {
    let cat_name = segs[1];
    let tms = segs[2];
    let res = match engine.get_catalog(cat_name) {
        None => Err(EngineError::NotFound(format!("mosaic catalog '{cat_name}'"))),
        Some(catalog) => {
            terrain::handle_catalog_mosaic_layer_json(&pq, host, cat_name, &catalog, tms, raw_query)
                .await
        }
    };
    return to_http_response(&engine, res, if_none_match);
}

// ------------------------------------------------------------------------
// Dynamic early-exit COG mosaic:
//   GET /mosaic/tiles/{tileMatrixSetId}/{z}/{x}/{y}[@scale][.{ext}]?url=a&url=b&...
//   GET /mosaic/tiles/{z}/{x}/{y}[@scale][.{ext}]?url=a&url=b&...
// Indexed spatial-catalog mosaic:
//   GET /mosaic/{name}/tiles/{tileMatrixSetId}/{z}/{x}/{y}[@scale][.{ext}]
//   GET /mosaic/{name}/tiles/{z}/{x}/{y}[@scale][.{ext}]
// ------------------------------------------------------------------------
if method == Method::GET && segs.first() == Some(&"mosaic") && segs.get(1) == Some(&"tiles") {
    let (tms, coords) = match segs {
        ["mosaic", "tiles", tms, zs, xs, ys] => (
            *tms,
            (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)),
        ),
        ["mosaic", "tiles", zs, xs, ys] => (
            "WebMercatorQuad",
            (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)),
        ),
        _ => ("WebMercatorQuad", (None, None, None)),
    };
    if let (Some(z), Some(x), Some((y, _sc, ext))) = coords
        && terrain::is_terrain_tile_request(ext, pq.format_param.as_deref())
    {
        let (params, _) = match terrain::terrain_tile_params(&pq, z, accept) {
            Ok(p) => p,
            Err(e) => return error_to_http_response(&e),
        };
        if pq.urls.len() == 1 && crate::geoparquet_catalog::is_geoparquet_path(&pq.urls[0]) {
            let opts = geoparquet_opts_from_query(raw_query);
            let catalog = match resolve_geoparquet_catalog(&engine, &pq.urls[0], opts).await {
                Ok(c) => c as Arc<dyn SceneCatalog>,
                Err(e) => return to_http_response(&engine, Err(e), if_none_match),
            };
            let t_key =
                terrain::terrain_cache_key(path, raw_query, params.include_oct_normals, None);
            let cached = engine
                .tile_cache
                .get_or_render(t_key, || {
                    terrain::handle_catalog_mosaic_terrain_tile(
                        &engine,
                        &pq,
                        accept,
                        catalog,
                        tms,
                        z,
                        x,
                        y,
                    )
                })
                .await;
            return to_http_response_cached(&engine, cached, if_none_match);
        }
        let t_key = terrain::terrain_cache_key(path, raw_query, params.include_oct_normals, None);
        let cached = engine
            .tile_cache
            .get_or_render(t_key, || {
                terrain::handle_dynamic_mosaic_terrain_tile(&engine, &pq, accept, tms, z, x, y)
            })
            .await;
        return to_http_response_cached(&engine, cached, if_none_match);
    }
    if tms != "WebMercatorQuad" {
        if let (Some(z), Some(x), Some((y, sc, ext))) = coords {
            if z > 30 {
                return to_http_response(
                    &engine,
                    Err(EngineError::BadRequest(format!(
                        "invalid zoom level z={z} (expected 0..=30)"
                    ))),
                    if_none_match,
                );
            }
            let Some(tms_def) = crate::tms::lookup_tms(tms) else {
                return to_http_response(
                    &engine,
                    Err(EngineError::NotFound(format!(
                        "unknown TileMatrixSet '{tms}'"
                    ))),
                    if_none_match,
                );
            };
            if pq.urls.is_empty() {
                return to_http_response(
                    &engine,
                    Err(EngineError::BadRequest(
                        "missing required ?url= parameter(s) for /mosaic/tiles".into(),
                    )),
                    if_none_match,
                );
            }
            let query_ts = match sc {
                Some(s) if (1..=4).contains(&s) => s * 256,
                _ => pq.tile_size,
            };
            let Some(tb) = tms_def.tile_bounds(z, x, y, pq.buffer, query_ts) else {
                return to_http_response(
                    &engine,
                    Err(EngineError::NotFound(format!(
                        "tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"
                    ))),
                    if_none_match,
                );
            };
            let dst_crs = match tms_def.crs_model() {
                Ok(c) => c,
                Err(e) => return to_http_response(&engine, Err(e), if_none_match),
            };
            let cache_key = format!("{path}?{raw_query}");
            let cached = engine
                .tile_cache
                .get_or_render(cache_key, || async {
                    let first_cog = open_first_mosaic_cog(&engine, &pq.urls).await?;
                    let db = first_cog.index.full_res().samples_per_pixel;
                    let st = first_cog.index.full_res().sample_type;
                    let auto_fmt = ext.is_none() && pq.format_param.is_none();
                    let (mut treq, ct) = build_tile_request_for_tms(
                        Some(&engine),
                        TileCoord { z, x, y },
                        sc,
                        ext,
                        &pq,
                        db,
                        st,
                        tms,
                        Some(&first_cog),
                        true,
                    )?;
                    validate_mosaic_tile_params(&pq, treq.tile_size)?;
                    let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
                    if auto_fmt {
                        treq.format = OutputFormat::RawRgba;
                    }
                    let (data, _used) = render_mosaic_bbox_composite(
                        &engine,
                        &pq.urls,
                        tb,
                        &dst_crs,
                        out_dim,
                        out_dim,
                        None,
                        &pq,
                        treq.format,
                        if auto_fmt { "application/octet-stream" } else { ct },
                        tms_def.epsg,
                    )
                    .await?;
                    if auto_fmt {
                        return Ok(encode_auto_image(
                            out_dim as usize,
                            out_dim as usize,
                            &data,
                            pq.jpeg_quality,
                            pq.return_mask,
                        ));
                    }
                    Ok((data, ct))
                })
                .await;
            return to_http_response_cached(&engine, cached, if_none_match);
        }
        return to_http_response(
            &engine,
            Err(EngineError::BadRequest(
                "invalid /mosaic/tiles coordinate path".into(),
            )),
            if_none_match,
        );
    }
    if pq.urls.len() == 1
        && crate::geoparquet_catalog::is_geoparquet_path(&pq.urls[0])
        && let (Some(z), Some(x), Some((y, sc, ext))) = coords
    {
        let opts = geoparquet_opts_from_query(raw_query);
        let catalog = match resolve_geoparquet_catalog(&engine, &pq.urls[0], opts).await {
            Ok(c) => c as Arc<dyn SceneCatalog>,
            Err(e) => return to_http_response(&engine, Err(e), if_none_match),
        };
        return render_scene_catalog_tile(
            &engine,
            catalog,
            (z, x, y, sc, ext),
            &pq,
            path,
            raw_query,
            if_none_match,
        )
        .await;
    }
    let cache_key = format!("{path}?{raw_query}");
    let res = match coords {
        (Some(z), Some(x), Some((y, sc, ext))) => {
            if z > 30 {
                Err(EngineError::BadRequest(format!(
                    "invalid zoom level z={z} (expected 0..=30)"
                )))
            } else if pq.urls.is_empty() {
                Err(EngineError::BadRequest(
                    "missing required ?url= parameter(s) for /mosaic/tiles".into(),
                ))
            } else if pq.urls.len() > 16 {
                Err(EngineError::BadRequest(format!(
                    "too many ?url= parameters ({}; max 16)",
                    pq.urls.len()
                )))
            } else {
                if let Err(e) = engine.store.ensure_uris_fresh(&pq.urls).await {
                    engine.sync_tile_cache_epoch();
                    if !matches!(e.root(), cogzilla_io::IoError::Fs(io) if io.kind() == std::io::ErrorKind::NotFound) {
                        return to_http_response(
                            &engine,
                            Err(EngineError::Io(e)),
                            if_none_match,
                        );
                    }
                } else {
                    engine.sync_tile_cache_epoch();
                }
                let failed_assets = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
                let failed_assets_inner = failed_assets.clone();
                let cached = engine
                    .tile_cache
                    .get_or_render(cache_key, || async {
                        let first_cog = open_first_mosaic_cog(&engine, &pq.urls).await?;
                        let db = first_cog.index.full_res().samples_per_pixel;
                        let st = first_cog.index.full_res().sample_type;
                        let (mut treq, ct) = build_tile_request(
                            Some(&engine),
                            TileCoord { z, x, y },
                            sc,
                            ext,
                            &pq,
                            db,
                            st,
                            false,
                            Some(&first_cog),
                        )?;
                        validate_mosaic_tile_params(&pq, treq.tile_size)?;
                        if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
                            treq.format = geotiff_render_format(
                                treq.format,
                                ct,
                                &pq,
                                Some(&first_cog),
                                &treq.bands,
                                st,
                                pq.return_mask && pq.pixel_selection == Selection::First,
                            );
                        }
                        let ts = treq.tile_size;
                        let fmt = treq.format;
                        let out_dim = (ts as f32 + 2.0 * pq.buffer).round() as u32;
                        let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, ts);
                        let mut failed = Vec::new();
                        let b = render_mosaic_tile_styled(
                            &engine,
                            &pq.urls,
                            treq,
                            &pq,
                            first_cog.index.color_map.is_some(),
                            &mut failed,
                        )
                        .await?;
                        if !failed.is_empty() {
                            *failed_assets_inner.lock().unwrap_or_else(|e| e.into_inner()) = failed;
                        }
                        let b = wrap_geotiff_fmt(
                            b,
                            ct,
                            fmt,
                            out_dim,
                            out_dim,
                            buf_bbox,
                            3857,
                            pq.return_mask,
                        );
                        let b = mosaic_array_in_its_type(
                            &engine,
                            array_asked(&pq, segs.last()),
                            &pq.urls,
                            pq.pixel_selection,
                            b,
                        )
                        .await;
                        Ok((b, ct))
                    })
                    .await;
                let mut resp = to_http_response_cached(&engine, cached, if_none_match);
                let failed = failed_assets.lock().unwrap_or_else(|e| e.into_inner()).clone();
                attach_x_failed_assets(&mut resp, &failed);
                attach_tile_geo_headers(&mut resp, "WebMercatorQuad", z, x, y, sc, &pq);
                if resp.status() == StatusCode::OK {
                    let ok_assets: Vec<String> = pq
                        .urls
                        .iter()
                        .filter(|a| !failed.contains(a))
                        .cloned()
                        .collect();
                    attach_x_assets(&mut resp, &ok_assets);
                }
                return resp;
            }
        }
        _ => Err(EngineError::BadRequest(
            "invalid /mosaic/tiles coordinate path".into(),
        )),
    };
    return to_http_response(&engine, res, if_none_match);
}

if method == Method::GET && segs.len() == 3 && segs[0] == "mosaic" && segs[2] == "bounds" {
    let cat_name = segs[1];
    let res = match engine.get_catalog(cat_name) {
        None => Err(EngineError::NotFound(format!("mosaic catalog '{cat_name}'"))),
        Some(catalog) => {
            let body = serde_json::json!({
                "bounds": catalog.bounds_wgs84(),
                "scenes": catalog.len(),
            })
            .to_string();
            Ok((Bytes::from(body), "application/json"))
        }
    };
    return to_http_response(&engine, res, if_none_match);
}

if method == Method::GET && segs.first() == Some(&"mosaic") && segs.get(2) == Some(&"tiles") {
    let cat_name = segs[1];
    let (tms, coords) = match segs {
        ["mosaic", _, "tiles", tms, zs, xs, ys] => (
            *tms,
            (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)),
        ),
        ["mosaic", _, "tiles", zs, xs, ys] => (
            "WebMercatorQuad",
            (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)),
        ),
        _ => ("WebMercatorQuad", (None, None, None)),
    };
    return match (engine.get_catalog(cat_name), coords) {
        (None, _) => to_http_response(
            &engine,
            Err(EngineError::NotFound(format!("mosaic catalog '{cat_name}'"))),
            if_none_match,
        ),
        (Some(catalog), (Some(z), Some(x), Some((y, sc, ext)))) => {
            if terrain::is_terrain_tile_request(ext, pq.format_param.as_deref()) {
                let (params, _) = match terrain::terrain_tile_params(&pq, z, accept) {
                    Ok(p) => p,
                    Err(e) => return error_to_http_response(&e),
                };
                let t_key =
                    terrain::terrain_cache_key(path, raw_query, params.include_oct_normals, None);
                let cached = engine
                    .tile_cache
                    .get_or_render(t_key, || {
                        terrain::handle_catalog_mosaic_terrain_tile(
                            &engine,
                            &pq,
                            accept,
                            catalog,
                            tms,
                            z,
                            x,
                            y,
                        )
                    })
                    .await;
                return to_http_response_cached(&engine, cached, if_none_match);
            }
            if tms != "WebMercatorQuad" {
                return to_http_response(
                    &engine,
                    Err(EngineError::NotFound(format!(
                        "raster tiles on /mosaic/{{name}}/tiles currently require WebMercatorQuad (got '{tms}')"
                    ))),
                    if_none_match,
                );
            }
            render_scene_catalog_tile(
                &engine,
                catalog,
                (z, x, y, sc, ext),
                &pq,
                path,
                raw_query,
                if_none_match,
            )
            .await
        }
        _ => to_http_response(
            &engine,
            Err(EngineError::BadRequest(
                "invalid /mosaic/{name}/tiles coordinate path".into(),
            )),
            if_none_match,
        ),
    };
}
    let allow = if matches!(
        segs,
        ["mosaicjson", "validate" | "feature" | "points" | "profile", ..]
    ) {
        "POST"
    } else if matches!(segs, ["mosaicjson", "statistics"]) {
        "GET, POST, HEAD"
    } else {
        "GET, HEAD"
    };
    if segs.first() == Some(&"mosaicjson")
        || matches!(
            segs,
            ["mosaic", "layer.json"]
                | ["mosaic", _, "layer.json"]
                | ["mosaic", _, _, "layer.json"]
                | ["mosaic", "tiles", ..]
                | ["mosaic", _, "tiles", ..]
        )
    {
        method_not_allowed_resp(allow)
    } else {
        json_error_resp(StatusCode::NOT_FOUND, path)
    }
}

async fn handle_mosaic_statistics<B>(
    engine: &Arc<TileEngine>,
    method: &Method,
    pq: ParsedQuery,
    req: Request<B>,
) -> Result<Resp, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let ndjson = super::statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST {
        read_limited_body(req.into_body()).await?
    } else {
        Bytes::new()
    };
    super::statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    let u = pq
        .urls
        .first()
        .cloned()
        .ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
    let mj = load_mosaicjson(engine, &u).await?;
    let stats_opts = build_stats_options(&pq, false)?;
    let pq_shared = Arc::new(pq.clone());

    let compute_for_mask = {
        let eng_m = Arc::clone(engine);
        let mj_m = mj.clone();
        let opts_m = stats_opts.clone();
        let pq_m = Arc::clone(&pq_shared);
        Arc::new(move |mask: Arc<PolygonMask>, bbox: [f64; 4]| {
            let eng = Arc::clone(&eng_m);
            let mj_c = mj_m.clone();
            let opts = opts_m.clone();
            let pq_c = Arc::clone(&pq_m);
            async move {
                if mask.is_empty() {
                    if let Some(first_url) = mj_c.first_asset() {
                        match eng
                            .store
                            .open_uri(first_url)
                            .await
                            .map(|c| eng.store.with_nodata(&c, pq_c.nodata))
                        {
                            Ok(cog) => {
                                let stats = compute_statistics_with_options(
                                    &eng,
                                    &cog,
                                    pq_c.max_size,
                                    Some(&mask),
                                    pq_c.unscale,
                                    pq_c.nodata,
                                    &opts,
                                )
                                .await?;
                                return Ok((stats, Vec::new()));
                            }
                            Err(e) if e.is_fatal() => {
                                return Err(EngineError::Io(e));
                            }
                            Err(_) => {}
                        }
                    }
                    let mut empty = compute_f32_band_stats(&[], "b1", &opts);
                    if let Some(o) = empty.as_object_mut() {
                        o.insert("area".into(), serde_json::Value::Null);
                    }
                    return Ok((serde_json::json!({"b1": empty}), Vec::new()));
                }
                let urls = query_mosaicjson_wgs84_bbox(&mj_c, bbox);
                match compute_mosaic_statistics_with_fold(
                    &eng,
                    &urls,
                    bbox,
                    Some(&mask),
                    &pq_c,
                    &opts,
                )
                .await
                {
                    Ok(res) => Ok(res),
                    Err(EngineError::NotFound(_)) if pq_c.zones_url.is_some() => {
                        let mut empty = compute_f32_band_stats(&[], "b1", &opts);
                        if let Some(o) = empty.as_object_mut() {
                            o.insert("area".into(), serde_json::Value::Null);
                        }
                        Ok((serde_json::json!({"b1": empty}), Vec::new()))
                    }
                    Err(e) => Err(e),
                }
            }
        })
    };

    if let Some(zones_url) = pq.zones_url.as_deref() {
        return super::statistics::execute_fgb_zones_statistics(
            engine,
            zones_url,
            pq.id_field.as_deref(),
            pq.return_geometry,
            pq.coord_crs.as_ref(),
            Some(mj.bounds),
            ndjson,
            move |mask, bbox| compute_for_mask(mask, bbox),
        )
        .await;
    }

    if *method == Method::GET || body_bytes.is_empty() {
        let [mx0, my0, mx1, my1] = crate::catalog::wgs84_bbox_to_3857(mj.bounds);
        let urls = mj.query_bbox_3857(mx0, my0, mx1, my1);
        let (json, used) = compute_mosaic_statistics_with_fold(
            engine,
            &urls,
            mj.bounds,
            None,
            &pq,
            &stats_opts,
        )
        .await?;
        let mut resp = plain_resp(
            StatusCode::OK,
            Bytes::from(json.to_string()),
            "application/json",
        );
        attach_x_assets(&mut resp, &used);
        return Ok(resp);
    }

    let mut geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let fc_crs = match pq.coord_crs.as_ref() {
        Some(c) => Some(c.clone()),
        None => crate::stats::extract_geojson_crs(&geojson)?,
    };
    if geojson.get("type").and_then(|v| v.as_str()) == Some("FeatureCollection") {
        let cfm = Arc::clone(&compute_for_mask);
        let used_batches =
            run_feature_collection_stats(&mut geojson, fc_crs.as_ref(), move |mask, bbox| {
                cfm(mask, bbox)
            })
            .await?;
        let mut x_assets = Vec::new();
        let mut seen_assets = std::collections::HashSet::new();
        for used in used_batches {
            for a in used {
                if seen_assets.insert(a.clone()) {
                    x_assets.push(a);
                }
            }
        }
        Ok(super::statistics::format_statistics_response(
            geojson,
            pq.return_geometry,
            ndjson,
            Some(&x_assets),
        ))
    } else {
        let (mask, bbox) = parse_feature_mask_or_null(&geojson, fc_crs.as_ref())?;
        let (stats, used) = compute_for_mask(Arc::new(mask), bbox).await?;
        let feat = if geojson.get("type").and_then(|v| v.as_str()) == Some("Feature") {
            if let Some(props) = geojson.get_mut("properties").and_then(|v| v.as_object_mut()) {
                props.insert("statistics".into(), stats);
            } else if let Some(obj) = geojson.as_object_mut() {
                obj.insert(
                    "properties".into(),
                    serde_json::json!({"statistics": stats}),
                );
            }
            geojson
        } else {
            serde_json::json!({
                "type": "Feature",
                "geometry": geojson,
                "properties": { "statistics": stats },
            })
        };
        Ok(super::statistics::format_statistics_response(
            feat,
            pq.return_geometry,
            ndjson,
            Some(&used),
        ))
    }
}

fn parse_string_list_json(v: &serde_json::Value) -> Vec<String> {
    match v {
        serde_json::Value::Array(arr) => arr
            .iter()
            .filter_map(|x| x.as_str().map(str::trim))
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        serde_json::Value::String(s) => s
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn geoparquet_opts_from_json(spec: &serde_json::Value) -> crate::geoparquet_catalog::GeoparquetOptions {
    let mut opts = crate::geoparquet_catalog::GeoparquetOptions::default();
    if let Some(v) = spec.get("assets") {
        opts.assets = parse_string_list_json(v);
    }
    if let Some(v) = spec.get("collections") {
        opts.collections = parse_string_list_json(v);
    }
    if let Some(n) = spec.get("scan_limit").and_then(|v| v.as_u64()) {
        opts.scan_limit = n as usize;
    }
    if let Some(b) = spec.get("sort_by_datetime").and_then(|v| v.as_bool()) {
        opts.sort_by_datetime = b;
    }
    opts
}

fn geoparquet_opts_from_query(raw_query: &str) -> crate::geoparquet_catalog::GeoparquetOptions {
    let mut opts = crate::geoparquet_catalog::GeoparquetOptions::default();
    for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
        let (k_raw, v_raw) = pair.split_once('=').unwrap_or((pair, ""));
        let k = query_key(k_raw);
        let v = percent_decode(v_raw);
        match k.as_ref() {
            "assets" => {
                for item in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    opts.assets.push(item.to_string());
                }
            }
            "collections" => {
                for item in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    opts.collections.push(item.to_string());
                }
            }
            "scan_limit" => {
                if let Ok(n) = v.trim().parse::<usize>() {
                    opts.scan_limit = n;
                }
            }
            "sort_by_datetime" => {
                opts.sort_by_datetime = crate::http::query::parse_bool(&v).unwrap_or(false);
            }
            _ => {}
        }
    }
    opts
}

async fn resolve_geoparquet_catalog(
    engine: &TileEngine,
    url: &str,
    opts: crate::geoparquet_catalog::GeoparquetOptions,
) -> Result<Arc<crate::geoparquet_catalog::GeoparquetCatalog>, EngineError> {
    let key = format!(
        "{url}|a={}|c={}|l={}|s={}",
        opts.assets.join(","),
        opts.collections.join(","),
        opts.scan_limit,
        opts.sort_by_datetime
    );
    if let Some(cached) = engine.geoparquet_cache.get(&key) {
        return Ok(cached.value().clone());
    }
    let cat = crate::geoparquet_catalog::GeoparquetCatalog::open(
        Arc::clone(&engine.store),
        url,
        opts,
    )
    .await?;
    if engine.geoparquet_cache.len() >= 64 {
        engine.geoparquet_cache.clear();
    }
    engine.geoparquet_cache.insert(key, Arc::clone(&cat));
    Ok(cat)
}

async fn render_scene_catalog_tile(
    engine: &TileEngine,
    catalog: Arc<dyn crate::catalog::SceneCatalog>,
    (z, x, y, sc, ext): (u8, u32, u32, Option<u32>, Option<&str>),
    pq: &ParsedQuery,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Resp {
    if z > 30 {
        return to_http_response(
            engine,
            Err(EngineError::BadRequest(format!(
                "invalid zoom level z={z} (expected 0..=30)"
            ))),
            if_none_match,
        );
    }
    let cache_key = format!("{path}?{raw_query}");
    let tile = TileCoord { z, x, y };
    let query_ts = match sc {
        Some(s) if (1..=4).contains(&s) => s * 256,
        _ => pq.tile_size,
    };
    let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, query_ts);
    let out_dim = (query_ts as f32 + 2.0 * pq.buffer).round() as u32;
    let grid = cogzilla_raster::coverage::SampleGrid::for_image(out_dim, out_dim, true);
    let urls_prefetched = match catalog
        .query_bbox_3857_async(buf_bbox[0], buf_bbox[1], buf_bbox[2], buf_bbox[3], grid)
        .await
    {
        Ok(u) => u,
        Err(e) => {
            return to_http_response(engine, Err(e), if_none_match);
        }
    };
    let _ = engine.store.ensure_uris_fresh(&urls_prefetched).await;
    engine.sync_tile_cache_epoch();

    let failed_assets = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let failed_assets_c = failed_assets.clone();
    let served_urls = urls_prefetched.clone();
    let cached = engine
        .tile_cache
        .get_or_render(cache_key, || async move {
            let urls = urls_prefetched;
            if urls.is_empty() {
                let empty_default_bands = if pq.bidx.is_empty()
                    && (pq.colormap_explicit || pq.custom_colormap_json.is_some())
                {
                    1
                } else {
                    3
                };
                let (treq, ct) = build_tile_request(
                    Some(engine),
                    tile,
                    sc,
                    ext,
                    pq,
                    empty_default_bands,
                    cogzilla_raster::SampleType::Uint8,
                    false,
                    None,
                )?;
                validate_mosaic_tile_params(pq, treq.tile_size)?;
                let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
                let nb = default_raw_band_count(&treq.bands, pq.pixel_selection);
                let b = if treq.format == OutputFormat::Npy {
                    let raw = cogzilla_kernel::empty_tile_bytes(
                        out_dim,
                        OutputFormat::RawF32,
                        nb,
                    );
                    cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                        raw,
                        nb,
                        out_dim,
                        out_dim,
                        pq.return_mask,
                    )
                } else {
                    cogzilla_kernel::empty_tile_bytes(out_dim, treq.format, nb)
                };
                let b = wrap_geotiff_fmt(
                    b,
                    ct,
                    treq.format,
                    out_dim,
                    out_dim,
                    buf_bbox,
                    3857,
                    pq.return_mask,
                );
                Ok((b, ct))
            } else {
                let first_cog = open_first_mosaic_cog(engine, &urls).await?;
                let db = first_cog.index.full_res().samples_per_pixel;
                let st = first_cog.index.full_res().sample_type;
                let (mut treq, ct) = build_tile_request(
                    Some(engine),
                    tile,
                    sc,
                    ext,
                    pq,
                    db,
                    st,
                    false,
                    Some(&first_cog),
                )?;
                validate_mosaic_tile_params(pq, treq.tile_size)?;
                if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
                    treq.format = geotiff_render_format(
                        treq.format,
                        ct,
                        pq,
                        Some(&first_cog),
                        &treq.bands,
                        st,
                        pq.return_mask && pq.pixel_selection == Selection::First,
                    );
                }
                let ts = treq.tile_size;
                let fmt = treq.format;
                let out_dim = (ts as f32 + 2.0 * pq.buffer).round() as u32;
                let mut failed = Vec::new();
                let b = render_mosaic_tile_styled(
                    engine,
                    &urls,
                    treq,
                    pq,
                    first_cog.index.color_map.is_some(),
                    &mut failed,
                )
                .await?;
                if !failed.is_empty()
                    && let Ok(mut guard) = failed_assets_c.lock()
                {
                    *guard = failed;
                }
                let b = wrap_geotiff_fmt(
                    b,
                    ct,
                    fmt,
                    out_dim,
                    out_dim,
                    buf_bbox,
                    3857,
                    pq.return_mask,
                );
                Ok((b, ct))
            }
        })
        .await;
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    attach_tile_geo_headers(&mut resp, "WebMercatorQuad", z, x, y, sc, pq);
    let failed = failed_assets
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    attach_x_failed_assets(&mut resp, &failed);
    if resp.status() == StatusCode::OK {
        let ok_assets: Vec<String> = served_urls
            .into_iter()
            .filter(|a| !failed.contains(a))
            .collect();
        attach_x_assets(&mut resp, &ok_assets);
    }
    resp
}
