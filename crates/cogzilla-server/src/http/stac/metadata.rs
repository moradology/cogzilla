//! Metadata, discovery, TileJSON, OGC Tileset, renders, and WMTS handlers for `/stac/*`.

use super::*;

fn bounds_polygon(b: [f64; 4]) -> serde_json::Value {
    serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]], [b[0], b[1]]]]
    })
}

fn combined_item_id(items: &[Arc<StacItem>]) -> String {
    if items.len() == 1 {
        items[0].id.clone()
    } else {
        items
            .iter()
            .map(|it| it.id.as_str())
            .collect::<Vec<_>>()
            .join("+")
    }
}

async fn load_optional_bounds(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
) -> Result<Option<[f64; 4]>, EngineError> {
    match stac_source.load_epochs(engine).await {
        Ok(items) => Ok(if items.len() <= 1 {
            items.first().and_then(|it| it.bbox)
        } else {
            compute_epochs_wgs84_bounds(engine, &items, None, pq)
                .await
                .ok()
        }),
        Err(e) => Ok(crate::engine::tolerate_asset_failure::<Option<[f64; 4]>>(Err(e))?.flatten()),
    }
}

pub(super) async fn handle_assets(
    engine: &TileEngine,
    stac_source: &StacSource,
) -> Result<(Bytes, &'static str), EngineError> {
    let items = stac_source.load_epochs(engine).await?;
    let keys: Vec<String> = if items.len() <= 1 {
        items[0].assets.keys().cloned().collect()
    } else {
        items
            .iter()
            .enumerate()
            .flat_map(|(idx, item)| {
                let e = idx + 1;
                item.assets.keys().map(move |k| format!("t{e}:{k}"))
            })
            .collect()
    };
    Ok((Bytes::from(serde_json::json!(keys).to_string()), "application/json"))
}

pub(super) async fn handle_bounds(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let items = stac_source.load_epochs(engine).await?;
    let bounds = compute_epochs_wgs84_bounds(engine, &items, None, pq).await?;
    let bounds = if let Some((ref dst, _)) = pq.bounds_crs {
        reproject_wgs84_bounds(bounds, dst)?
    } else {
        bounds
    };
    Ok((
        Bytes::from(serde_json::json!({"bounds": bounds}).to_string()),
        "application/json",
    ))
}

pub(super) async fn handle_info(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, None, None, false).await?;
    let mut map = serde_json::Map::new();
    for (name, asset) in raw.names.into_iter().zip(raw.resolved.as_polymorphic()) {
        map.insert(name, asset_info_json(engine, &asset, pq.bounds_crs.as_ref(), &ortho)?);
    }
    Ok((
        Bytes::from(serde_json::Value::Object(map).to_string()),
        "application/json",
    ))
}

pub(super) async fn handle_info_geojson(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, None, None, false).await?;
    let assets = raw.resolved.as_polymorphic();
    let mut props = serde_json::Map::new();
    for (name, asset) in raw.names.iter().zip(&assets) {
        props.insert(
            name.clone(),
            asset_info_json(engine, asset, pq.bounds_crs.as_ref(), &ortho)?,
        );
    }
    let geom = if raw.items.len() == 1 {
        raw.items[0]
            .geometry
            .clone()
            .unwrap_or_else(|| bounds_polygon(raw.items[0].bbox.unwrap_or([-180.0, -90.0, 180.0, 90.0])))
    } else {
        let b = compute_epochs_wgs84_bounds(
            engine,
            &raw.items,
            Some((&assets, &raw.slot_epochs, &raw.referenced_epochs, raw.footprint_mode)),
            pq,
        )
        .await?;
        bounds_polygon(b)
    };
    let feat = serde_json::json!({
        "type": "Feature",
        "geometry": geom,
        "properties": props,
    });
    Ok((Bytes::from(feat.to_string()), "application/geo+json"))
}

pub(super) async fn handle_tiles_list(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    host: &str,
    forwarded_prefix: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    let bounds = load_optional_bounds(engine, stac_source, pq).await?;
    let body = build_ogc_tilesets_list(host, forwarded_prefix, "stac", raw_query, bounds).to_string();
    Ok((Bytes::from(body), "application/json"))
}

pub(super) async fn handle_tileset(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    host: &str,
    forwarded_prefix: &str,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    let tms_def = cogzilla_tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let bounds = load_optional_bounds(engine, stac_source, pq).await?;
    let body = build_ogc_tileset_json(
        host,
        forwarded_prefix,
        "stac",
        tms_def,
        raw_query,
        bounds,
        pq.minzoom,
        pq.maxzoom,
    )
    .to_string();
    Ok((Bytes::from(body), "application/json"))
}

pub(super) async fn handle_tilejson(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    host: &str,
    stac_prefix: &str,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let raw =
        resolve_stac_epochs_raw(engine, stac_source, pq, pq.expr_raw.as_deref(), None, false).await?;
    let assets = raw.resolved.as_polymorphic();
    let mut tj = match &assets[0] {
        StacRasterAsset::Cog(cog) => build_tilejson_with_ortho(&engine.tiler, cog, host, tms, raw_query, &ortho)?,
        StacRasterAsset::Zarr(z) => {
            let tms_def = cogzilla_tms::lookup_tms(tms)
                .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
            let (minz, maxz) = crate::http::zarr::zarr_zoom_range(tms_def, z);
            let wgs = z.wgs84_bounds;
            let origin = if host.starts_with("http://") || host.starts_with("https://") {
                host.to_string()
            } else {
                format!("http://{host}")
            };
            let qs = if raw_query.is_empty() {
                String::new()
            } else {
                format!("?{raw_query}")
            };
            serde_json::json!({
                "tilejson": "3.0.0",
                "name": raw.items[0].id,
                "version": "1.0.0",
                "scheme": "xyz",
                "tiles": [format!("{origin}/{stac_prefix}/tiles/{tms}/{{z}}/{{x}}/{{y}}{qs}")],
                "minzoom": minz,
                "maxzoom": maxz,
                "bounds": wgs,
                "center": [0.5 * (wgs[0] + wgs[2]), 0.5 * (wgs[1] + wgs[3]), minz],
            })
        }
    };
    if raw.items.len() > 1 {
        let bounds = compute_epochs_wgs84_bounds(
            engine,
            &raw.items,
            Some((&assets, &raw.slot_epochs, &raw.referenced_epochs, raw.footprint_mode)),
            pq,
        )
        .await?;
        let minz = tj["minzoom"].as_u64().unwrap_or(0);
        tj["bounds"] = serde_json::json!(bounds);
        tj["center"] = serde_json::json!([
            0.5 * (bounds[0] + bounds[2]),
            0.5 * (bounds[1] + bounds[3]),
            minz
        ]);
    }
    apply_tilejson_overrides(&mut tj, pq, host, stac_prefix, tms, raw_query);
    tj["name"] = serde_json::json!(combined_item_id(&raw.items));
    if raw.items.len() == 1 && !raw.items[0].renders.is_empty() {
        tj["raster_layers"] = serde_json::json!(&raw.items[0].renders);
    }
    Ok((Bytes::from(tj.to_string()), "application/json"))
}

pub(super) async fn handle_renders(
    engine: &TileEngine,
    stac_source: StacSource,
    host: &str,
    forwarded_prefix: &str,
    render_id: Option<&str>,
) -> Result<(Bytes, &'static str), EngineError> {
    let u = match &stac_source {
        StacSource::Urls(urls) if urls.len() == 1 => urls[0].clone(),
        StacSource::Urls(urls) if urls.len() > 1 => {
            return Err(EngineError::BadRequest(
                "renders endpoint requires a single STAC ?url=".into(),
            ));
        }
        _ => return Err(EngineError::BadRequest("missing ?url=".into())),
    };
    let item = stac_source.load(engine).await?;
    if let Some(rid) = render_id {
        let dec_id = percent_decode_opts(rid, false);
        let render = item
            .renders
            .get(&dec_id)
            .or_else(|| item.renders.get(rid))
            .ok_or_else(|| EngineError::NotFound(format!("render '{dec_id}' not found")))?;
        let out = build_stac_render_entry(host, forwarded_prefix, &u, &dec_id, render);
        return Ok((Bytes::from(out.to_string()), "application/json"));
    }
    let suffix = if !forwarded_prefix.is_empty() && !host.ends_with(forwarded_prefix) {
        forwarded_prefix
    } else {
        ""
    };
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        format!("{host}{suffix}")
    } else {
        format!("http://{host}{suffix}")
    };
    let mut renders_map = serde_json::Map::new();
    for (rid, rval) in &item.renders {
        renders_map.insert(
            rid.clone(),
            build_stac_render_entry(host, forwarded_prefix, &u, rid, rval),
        );
    }
    let out = serde_json::json!({
        "renders": serde_json::Value::Object(renders_map),
        "links": [{
            "rel": "self",
            "type": "application/json",
            "href": format!("{origin}/stac/renders?url={}", percent_encode_component(&u)),
        }],
    });
    Ok((Bytes::from(out.to_string()), "application/json"))
}

pub(super) async fn handle_wmts(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    host: &str,
    explicit_tms: Option<&str>,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    if let Some(tms) = explicit_tms
        && cogzilla_tms::lookup_tms(tms).is_none()
    {
        return Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")));
    }
    let raw =
        resolve_stac_epochs_raw(engine, stac_source, pq, pq.expr_raw.as_deref(), None, false).await?;
    let assets = raw.resolved.as_polymorphic();
    let _ = asset_crs_and_bounds_with_ortho(engine, &assets[0], &ortho)?;
    let bounds = compute_epochs_wgs84_bounds(
        engine,
        &raw.items,
        Some((&assets, &raw.slot_epochs, &raw.referenced_epochs, raw.footprint_mode)),
        pq,
    )
    .await?;
    let item_id = combined_item_id(&raw.items);
    let fmt = pq.tile_format.as_deref().unwrap_or("png");
    let scale = pq.tile_scale.unwrap_or(1);
    let tile_q = filter_tile_template_query(raw_query);
    let xml = if let Some(tms) = explicit_tms {
        let (def_min, def_max) = if let Some(tms_def) = cogzilla_tms::lookup_tms(tms) {
            asset_zoom_range(engine, &assets[0], tms_def, &ortho)?
        } else if let Some(tms_def) = cogzilla_tms::lookup_tms("WebMercatorQuad") {
            asset_zoom_range(engine, &assets[0], tms_def, &ortho)?
        } else {
            (0, 24)
        };
        let (minz, maxz) = resolve_zoom_range(def_min, def_max, pq.minzoom, pq.maxzoom);
        build_wmts_capabilities(
            host, "stac", tms, &item_id, bounds, minz, maxz, fmt, scale, &tile_q, raw_query,
            pq.use_epsg,
        )
    } else {
        let mut entries: Vec<(&str, u8, u8)> = Vec::with_capacity(cogzilla_tms::ALL_TMS.len());
        for t in cogzilla_tms::ALL_TMS {
            let (dmin, dmax) = asset_zoom_range(engine, &assets[0], t, &ortho)?;
            let (z0, z1) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
            entries.push((t.id, z0, z1));
        }
        build_wmts_capabilities_multi(
            host, "stac", &entries, None, &item_id, bounds, fmt, scale, &tile_q, raw_query,
            pq.use_epsg,
        )
    };
    Ok((Bytes::from(xml), "application/xml"))
}
