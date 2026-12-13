//! Thin metadata, discovery, TileJSON, OGC Tileset, renders, and WMTS handlers for `/stac/*`.

use crate::api::metadata::{
    StacZarrTileJsonParams, build_tilejson_3, cog_tilejson_spec, stac_zarr_tilejson_spec,
};
use crate::api::ogc::build_renders_collection_json;
use crate::engine::TileEngine;
use crate::http::geo::reproject_wgs84_bounds;
use crate::http::ogc::{
    build_stac_render_entry, build_wmts_params, lookup_tms_or_404, ogc_tileset_resp,
    ogc_tilesets_list_resp, percent_encode_component,
};
use crate::http::parsing::{
    apply_tilejson_overrides, filter_tile_template_query, percent_decode_opts, resolve_zoom_range,
};
use crate::http::query::ParsedQuery;
use crate::http::stac::helpers::{
    asset_info_json, compute_epochs_wgs84_bounds, resolve_stac_epochs_raw,
};
use crate::stac::StacRasterAsset;
use crate::stac::StacSource;
use crate::stats::{build_wmts_capabilities, build_wmts_capabilities_multi};
use bytes::Bytes;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::stac::route_ops::ResolvedStacRaw;
use cogzilla_tiler::stac::server_helpers::{combined_item_id, list_item_asset_keys};

async fn load_optional_bounds(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
) -> Result<Option<[f64; 4]>, TilerError> {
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
) -> Result<(Bytes, &'static str), TilerError> {
    let items = stac_source.load_epochs(engine).await?;
    Ok((
        Bytes::from(serde_json::json!(list_item_asset_keys(&items)).to_string()),
        "application/json",
    ))
}

pub(super) async fn handle_bounds(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), TilerError> {
    let items = stac_source.load_epochs(engine).await?;
    let mut bounds = compute_epochs_wgs84_bounds(engine, &items, None, pq).await?;
    if let Some((ref dst, _)) = pq.bounds_crs {
        bounds = reproject_wgs84_bounds(bounds, dst)?;
    }
    Ok((
        Bytes::from(crate::http::geo::bounds_document(bounds, pq.bounds_crs.as_ref()).to_string()),
        "application/json",
    ))
}

pub(super) async fn handle_info(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    as_geojson: bool,
) -> Result<(Bytes, &'static str), TilerError> {
    let ortho = pq.ortho_options();
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, None, None, false).await?;
    let assets = raw.resolved().as_polymorphic();
    let mut map = serde_json::Map::new();
    for (name, asset) in raw.names().iter().zip(&assets) {
        map.insert(
            name.clone(),
            asset_info_json(engine, asset, pq.bounds_crs.as_ref(), &ortho)?,
        );
    }
    if !as_geojson {
        return Ok((
            Bytes::from(serde_json::Value::Object(map).to_string()),
            "application/json",
        ));
    }
    let multi_bounds = match &raw {
        ResolvedStacRaw::Multi(m) => {
            let slot_epochs = m.slot_epochs();
            Some(
                compute_epochs_wgs84_bounds(
                    engine,
                    &m.items,
                    Some((
                        &assets,
                        &slot_epochs,
                        &m.plan.referenced_epochs,
                        m.plan.footprint_mode,
                    )),
                    pq,
                )
                .await?,
            )
        }
        ResolvedStacRaw::Single { .. } => None,
    };
    let feat =
        cogzilla_tiler::stac::route_ops::build_stac_info_geojson(raw.items(), map, multi_bounds);
    Ok((Bytes::from(feat.to_string()), "application/geo+json"))
}

pub(super) async fn handle_tiles_list(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    host: &str,
    forwarded_prefix: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), TilerError> {
    let bounds = load_optional_bounds(engine, stac_source, pq).await?;
    Ok(ogc_tilesets_list_resp(
        host,
        forwarded_prefix,
        "stac",
        raw_query,
        bounds,
    ))
}

pub(super) async fn handle_tileset(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    host: &str,
    forwarded_prefix: &str,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), TilerError> {
    let tms_def = lookup_tms_or_404(tms)?;
    let bounds = load_optional_bounds(engine, stac_source, pq).await?;
    Ok(ogc_tileset_resp(
        host,
        forwarded_prefix,
        "stac",
        tms_def,
        raw_query,
        bounds,
        pq.minzoom,
        pq.maxzoom,
    ))
}

pub(super) async fn handle_tilejson(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    host: &str,
    stac_prefix: &str,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), TilerError> {
    let ortho = pq.ortho_options();
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, pq.expr_raw.as_deref(), None, false)
        .await?;
    let assets = raw.resolved().as_polymorphic();
    let items = raw.items();
    let mut spec = match &assets[0] {
        StacRasterAsset::Cog(cog) => {
            cog_tilejson_spec(&engine.tiler, cog, host, tms, raw_query, &ortho)?
        }
        StacRasterAsset::Zarr(z) => {
            let tms_def = cogzilla_tiler::lookup_tms(tms)
                .ok_or_else(|| TilerError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
            let (minz, maxz) = crate::http::zarr::zarr_zoom_range(tms_def, z);
            stac_zarr_tilejson_spec(&StacZarrTileJsonParams {
                item_id: &items[0].id,
                host,
                stac_prefix,
                tms,
                raw_query,
                minz,
                maxz,
                wgs: z.wgs84_bounds,
            })
        }
    };
    if let ResolvedStacRaw::Multi(m) = &raw {
        let slot_epochs = m.slot_epochs();
        let bounds = compute_epochs_wgs84_bounds(
            engine,
            &m.items,
            Some((
                &assets,
                &slot_epochs,
                &m.plan.referenced_epochs,
                m.plan.footprint_mode,
            )),
            pq,
        )
        .await?;
        spec.bounds = bounds;
    }
    let name = combined_item_id(items);
    spec.name = Some(&name);
    if let ResolvedStacRaw::Single { item, .. } = &raw
        && !item.renders.is_empty()
    {
        spec.extras
            .push(("raster_layers", serde_json::json!(&item.renders)));
    }
    let mut tj = build_tilejson_3(spec);
    apply_tilejson_overrides(&mut tj, pq, host, stac_prefix, tms, raw_query);
    Ok((Bytes::from(tj.to_string()), "application/json"))
}

pub(super) async fn handle_renders(
    engine: &TileEngine,
    stac_source: StacSource,
    host: &str,
    forwarded_prefix: &str,
    render_id: Option<&str>,
) -> Result<(Bytes, &'static str), TilerError> {
    let u = match &stac_source {
        StacSource::Urls(urls) if urls.len() == 1 => urls[0].clone(),
        StacSource::Urls(urls) if urls.len() > 1 => {
            return Err(TilerError::BadRequest(
                "renders endpoint requires a single STAC ?url=".into(),
            ));
        }
        _ => return Err(TilerError::BadRequest("missing ?url=".into())),
    };
    let item = stac_source.load(engine).await?;
    if let Some(rid) = render_id {
        let dec_id = percent_decode_opts(rid, false);
        let render = item
            .renders
            .get(&dec_id)
            .or_else(|| item.renders.get(rid))
            .ok_or_else(|| TilerError::NotFound(format!("render '{dec_id}' not found")))?;
        return Ok((
            Bytes::from(
                build_stac_render_entry(host, forwarded_prefix, &u, &dec_id, render).to_string(),
            ),
            "application/json",
        ));
    }
    let renders_map: serde_json::Map<_, _> = item
        .renders
        .iter()
        .map(|(rid, rval)| {
            (
                rid.clone(),
                build_stac_render_entry(host, forwarded_prefix, &u, rid, rval),
            )
        })
        .collect();
    let out = build_renders_collection_json(
        host,
        forwarded_prefix,
        &percent_encode_component(&u),
        renders_map,
    );
    Ok((Bytes::from(out.to_string()), "application/json"))
}

pub(super) async fn handle_wmts(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    host: &str,
    explicit_tms: Option<&str>,
    raw_query: &str,
) -> Result<(Bytes, &'static str), TilerError> {
    let ortho = pq.ortho_options();
    if let Some(tms) = explicit_tms {
        lookup_tms_or_404(tms)?;
    }
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, pq.expr_raw.as_deref(), None, false)
        .await?;
    let assets = raw.resolved().as_polymorphic();
    let _ = assets[0].crs_and_bounds_with_ortho(&engine.tiler, &ortho)?;
    let slot_epochs = raw.slot_epochs();
    let bounds = compute_epochs_wgs84_bounds(
        engine,
        raw.items(),
        Some((
            &assets,
            &slot_epochs,
            raw.referenced_epochs(),
            raw.footprint_mode(),
        )),
        pq,
    )
    .await?;
    let (item_id, fmt, scale, tile_q) = (
        combined_item_id(raw.items()),
        pq.tile_format.as_deref().unwrap_or("png"),
        pq.tile_scale.unwrap_or(1),
        filter_tile_template_query(raw_query),
    );
    let wmts_params = build_wmts_params(
        host, "stac", &item_id, bounds, pq, fmt, scale, &tile_q, raw_query,
    );
    let xml = if let Some(tms) = explicit_tms {
        let (dmin, dmax) = cogzilla_tiler::lookup_tms(tms)
            .or_else(|| cogzilla_tiler::lookup_tms("WebMercatorQuad"))
            .map(|t| assets[0].zoom_range(&engine.tiler, t, &ortho))
            .transpose()?
            .unwrap_or((0, 24));
        let (minz, maxz) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
        build_wmts_capabilities(tms, minz, maxz, &wmts_params)
    } else {
        let entries = cogzilla_tiler::stac::route_ops::stac_all_tms_zoom_entries(
            &engine.tiler,
            &assets[0],
            &ortho,
            pq.minzoom,
            pq.maxzoom,
        )?;
        build_wmts_capabilities_multi(&entries, None, &wmts_params)
    };
    Ok((Bytes::from(xml), "application/xml"))
}
