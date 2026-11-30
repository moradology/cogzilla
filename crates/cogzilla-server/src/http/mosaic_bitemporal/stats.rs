//! Zonal and global statistics handler for multi-window temporal mosaics.

use super::*;
use super::super::{mosaicjson, plain_resp, statistics};

pub(super) async fn handle_temporal_mosaic_statistics<B>(
    engine: &Arc<TileEngine>,
    method: &Method,
    pq: ParsedQuery,
    catalog: Arc<dyn SceneCatalog>,
    req: hyper::Request<B>,
) -> Result<Resp, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let windows = Arc::new(parse_window_specs(&pq)?);
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let ndjson = statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST {
        read_limited_body(req.into_body()).await?
    } else {
        Bytes::new()
    };
    statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    let cat_bounds = catalog.bounds_wgs84();
    let stats_opts = build_stats_options(&pq, false)?;
    let pq_shared = Arc::new(pq.clone());

    let compute_for_mask = {
        let eng_m = Arc::clone(engine);
        let cat_m = Arc::clone(&catalog);
        let win_m = Arc::clone(&windows);
        let opts_m = stats_opts.clone();
        let pq_m = Arc::clone(&pq_shared);
        Arc::new(move |mask: Arc<PolygonMask>, mut bbox: [f64; 4]| {
            let eng = Arc::clone(&eng_m);
            let cat_c = Arc::clone(&cat_m);
            let wins_c = Arc::clone(&win_m);
            let opts = opts_m.clone();
            let pq_c = Arc::clone(&pq_m);
            async move {
                if mask.is_empty() {
                    let mut empty = compute_f32_band_stats(&[], "b1", &opts);
                    if let Some(o) = empty.as_object_mut() {
                        o.insert("area".into(), Value::Null);
                    }
                    return Ok((serde_json::json!({"b1": empty}), Vec::new()));
                }
                if bbox[2] <= bbox[0] {
                    bbox[0] -= 1e-4;
                    bbox[2] += 1e-4;
                }
                if bbox[3] <= bbox[1] {
                    bbox[1] -= 1e-4;
                    bbox[3] += 1e-4;
                }
                let bbox_3857 = wgs84_bbox_to_3857(bbox);
                let window_urls =
                    query_catalog_windows(cat_c.as_ref(), &wins_c, bbox_3857, None).await?;
                let (def_w, def_h) = aspect_preserving_dims(bbox, pq_c.max_size);
                let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq_c.width, pq_c.height);
                let comp = composite_temporal_windows_raster(
                    &eng,
                    &pq_c,
                    &wins_c,
                    &window_urls,
                    bbox,
                    &CrsModel::Geographic,
                    4326,
                    out_w,
                    out_h,
                    None,
                    || EngineError::NotFound("no matching scenes in temporal windows".into()),
                )
                .await?;
                let n_px = (out_w as usize).saturating_mul(out_h as usize);
                let keys: Vec<String> = (1..=comp.selected.bands).map(|b| format!("b{b}")).collect();
                let plane_refs: Vec<(&str, &str, &[f32])> = (0..comp.selected.bands)
                    .map(|b| {
                        let desc = comp
                            .expr_descs
                            .get(b)
                            .map(String::as_str)
                            .unwrap_or(keys[b].as_str());
                        (
                            keys[b].as_str(),
                            desc,
                            &comp.selected.values[b * n_px..(b + 1) * n_px],
                        )
                    })
                    .collect();
                let stats = crate::zonal::compute_exact_grid_polygon_stats_in_crs(
                    &plane_refs,
                    bbox,
                    &CrsModel::Geographic,
                    out_w as usize,
                    out_h as usize,
                    &mask,
                    &opts,
                );
                Ok((stats, comp.used_assets))
            }
        })
    };

    if let Some(zones_url) = pq.zones_url.as_deref() {
        return statistics::execute_zones_statistics(
            engine,
            zones_url,
            pq.id_field.as_deref(),
            pq.columns.as_deref(),
            pq.return_geometry,
            pq.coord_crs.as_ref(),
            cat_bounds,
            pq.bbox_param,
            pq.bbox_crs.as_ref().map(|(c, _)| c),
            ndjson,
            move |mask, bbox| compute_for_mask(mask, bbox),
        )
        .await;
    }

    if *method == Method::GET || body_bytes.is_empty() {
        let wgs_bbox = cat_bounds.ok_or_else(|| {
            EngineError::BadRequest(
                "GET /statistics on temporal catalog requires catalog bounds or POST GeoJSON geometry"
                    .into(),
            )
        })?;
        let bbox_3857 = wgs84_bbox_to_3857(wgs_bbox);
        let window_urls =
            query_catalog_windows(catalog.as_ref(), &windows, bbox_3857, None).await?;
        let (def_w, def_h) = aspect_preserving_dims(wgs_bbox, pq.max_size);
        let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq.width, pq.height);
        let comp = composite_temporal_windows_raster(
            engine,
            &pq,
            &windows,
            &window_urls,
            wgs_bbox,
            &CrsModel::Geographic,
            4326,
            out_w,
            out_h,
            None,
            || EngineError::NotFound("no matching scenes in temporal windows".into()),
        )
        .await?;
        let n_px = (out_w as usize).saturating_mul(out_h as usize);
        let mut map = serde_json::Map::new();
        for b in 0..comp.selected.bands {
            let desc = comp
                .expr_descs
                .get(b)
                .cloned()
                .unwrap_or_else(|| format!("b{}", b + 1));
            map.insert(
                format!("b{}", b + 1),
                compute_f32_band_stats_with_engine(
                    engine,
                    &comp.selected.values[b * n_px..(b + 1) * n_px],
                    &desc,
                    &stats_opts,
                ),
            );
        }
        let mut resp = plain_resp(
            StatusCode::OK,
            Bytes::from(Value::Object(map).to_string()),
            "application/json",
        );
        attach_x_assets(&mut resp, &comp.used_assets);
        return Ok(resp);
    }

    mosaicjson::dispatch_mosaic_geojson_stats(
        &body_bytes,
        pq.coord_crs.as_ref(),
        pq.return_geometry,
        ndjson,
        compute_for_mask,
    )
    .await
}

