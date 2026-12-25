//! Thin HTTP handlers for Zarr metadata, dataset inspection, OGC Tilesets, TileJSON, WMTS,
//! and Map HTML routes, backed by [`ZarrReader`](cogzilla_tiler::ZarrReader) (`DatasetReader`).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::DatasetReader;
use cogzilla_tiler::{ZarrError, ZarrHierarchy, select_variable};
use http_body_util::Full;
use hyper::Response;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use serde_json::json;

use crate::engine::TileEngine;
use crate::stats::build_map_html;
use cogzilla_tiler::{TilerError, TmsDef, lookup_tms};

use super::query::{ZarrQuery, open_store_and_hierarchy, open_zarr_reader};
use crate::http::responses::json_full_ok as json_ok;

pub(super) fn require_tms(tms_id: &str) -> Result<&'static TmsDef, ZarrError> {
    lookup_tms(tms_id).ok_or_else(|| ZarrError::InvalidSelection {
        detail: format!("unknown TileMatrixSet {tms_id:?}"),
    })
}

fn text_ok(body: String, content_type: &'static str) -> Response<Full<Bytes>> {
    let mut resp = Response::new(Full::new(Bytes::from(body)));
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut()
        .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}

pub(super) async fn handle_info(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    as_geojson: bool,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let reader = open_zarr_reader(engine, q, false, false).await?;
    let (sel_var, group) = (reader.asset.selected_variable(), reader.group()?);
    let (mut info, wgs84) = cogzilla_tiler::zarr::build_zarr_info_json(
        &reader.asset.store,
        q.zp.group.as_deref(),
        &sel_var,
        &group,
        &reader.asset.geo,
        &q.common.zarr_sel,
        q.zp.temporal_op.as_deref(),
        q.zp.decode_times,
        q.zp.show_times,
    )
    .await?;
    if let Some((dst, epsg)) = q.common.bounds_crs.as_ref() {
        let proj_bounds = project_zarr_bounds(&reader.asset.geo, wgs84, dst, *epsg)?;
        if let Some(obj) = info.as_object_mut() {
            obj.insert("bounds".into(), serde_json::json!(proj_bounds));
            obj.insert(
                "crs".into(),
                serde_json::json!(crate::http::geo::crs_uri(*epsg)),
            );
        }
    }
    if as_geojson {
        let mut feature = cogzilla_tiler::zarr::build_zarr_info_geojson(info, wgs84);
        crate::http::parsing::set_info_geojson_footprint_from_properties(
            &mut feature,
            q.common.bounds_crs.as_ref(),
        );
        Ok(json_ok(&feature, "application/geo+json"))
    } else {
        Ok(json_ok(&info, "application/json"))
    }
}

fn project_zarr_bounds(
    geo: &cogzilla_tiler::ZarrGeo,
    wgs84: [f64; 4],
    dst: &cogzilla_tiler::CrsModel,
    epsg: u16,
) -> Result<[f64; 4], ZarrError> {
    if geo.crs.epsg == Some(u32::from(epsg)) {
        return Ok(geo.bounds);
    }
    cogzilla_tiler::geo::map_projected_bounds_or_wgs84(geo.bounds, &geo.crs.model, wgs84, dst)
        .map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{epsg}"),
            detail: e.to_string(),
        })
}

pub(super) async fn handle_bounds(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let reader = open_zarr_reader(engine, q, false, false).await?;
    let asked = q.common.bounds_crs.as_ref();
    let wgs84 = reader.info().bounds_wgs84;
    let bounds = if let Some((dst, epsg)) = asked {
        project_zarr_bounds(&reader.asset.geo, wgs84, dst, *epsg)?
    } else {
        wgs84
    };
    Ok(json_ok(
        &crate::http::geo::bounds_document(bounds, asked),
        "application/json",
    ))
}

pub(super) async fn handle_validate(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let (store, mut hierarchy, revision) = open_store_and_hierarchy(engine, q).await?;
    if hierarchy.is_unlistable()
        && let Some(var_name) =
            q.zp.variable
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
    {
        let mut probed = (*hierarchy).clone();
        if probed
            .probe_variable(&store, q.zp.group.as_deref(), var_name)
            .await?
        {
            hierarchy = Arc::new(probed);
        }
    }
    let sel_var = select_variable(&hierarchy, q.zp.group.as_deref(), q.zp.variable.as_deref())?;
    let group = hierarchy.group(q.zp.group.as_deref())?;
    let body = cogzilla_tiler::zarr::build_zarr_validate_json(
        &engine.tiler.zarr_caches,
        q.url(),
        &revision,
        &store,
        &hierarchy,
        q.zp.group.as_deref(),
        &sel_var,
        &group,
    )
    .await?;
    Ok(json_ok(&body, "application/json"))
}

fn require_listable_group<'a>(
    hierarchy: &'a ZarrHierarchy,
    group_path: Option<&str>,
) -> Result<cogzilla_tiler::GroupView<'a>, ZarrError> {
    let group = hierarchy.group(group_path)?;
    if group.is_unlistable()
        || hierarchy.has_unlistable_ancestor(group.path())
        || matches!(
            hierarchy.open_mode,
            cogzilla_tiler::OpenMode::V2Unlistable | cogzilla_tiler::OpenMode::V3Unlistable
        )
    {
        return Err(ZarrError::UnsupportedOperation {
            detail: "Zarr store has no consolidated metadata and does not support directory listing; cannot enumerate group children".into(),
        });
    }
    Ok(group)
}

pub(super) async fn handle_dataset_keys(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let (_, hierarchy, _) = open_store_and_hierarchy(engine, q).await?;
    let group = require_listable_group(&hierarchy, q.zp.group.as_deref())?;
    Ok(json_ok(&json!(group.data_variables()), "application/json"))
}

pub(super) async fn handle_dataset_dimensions(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let (_, hierarchy, _) = open_store_and_hierarchy(engine, q).await?;
    let group = require_listable_group(&hierarchy, q.zp.group.as_deref())?;
    Ok(json_ok(&json!(group.dimensions()), "application/json"))
}

pub(super) async fn handle_dataset_dict(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let (_, hierarchy, _) = open_store_and_hierarchy(engine, q).await?;
    let group = require_listable_group(&hierarchy, q.zp.group.as_deref())?;
    Ok(json_ok(
        &cogzilla_tiler::zarr::build_zarr_dataset_dict_json(&group),
        "application/json",
    ))
}

pub(super) async fn handle_dataset_coordinate(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    coord_name: &str,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let (store, hierarchy, _) = open_store_and_hierarchy(engine, q).await?;
    let group = hierarchy.group(q.zp.group.as_deref())?;
    let body = cogzilla_tiler::zarr::build_zarr_coordinate_json(
        &store,
        &group,
        coord_name,
        q.zp.decode_times,
    )
    .await?;
    Ok(json_ok(&body, "application/json"))
}

pub(super) async fn handle_tileset_list(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let reader = open_zarr_reader(engine, q, false, false).await?;
    Ok(json_ok(
        &crate::api::metadata::build_zarr_tileset_list_json(&reader.asset.geo, host, raw_query),
        "application/json",
    ))
}

pub(super) async fn handle_tileset(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let (tms, reader) = (
        require_tms(tms_id)?,
        open_zarr_reader(engine, q, false, false).await?,
    );
    Ok(json_ok(
        &crate::api::metadata::build_zarr_tileset_json_with_zoom(
            tms,
            &reader.asset.geo,
            host,
            raw_query,
            q.common.minzoom,
            q.common.maxzoom,
        ),
        "application/json",
    ))
}

pub(super) async fn handle_tilejson(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let (tms, reader) = (
        require_tms(tms_id)?,
        open_zarr_reader(engine, q, false, false).await?,
    );
    let mut tj = crate::api::metadata::build_zarr_tilejson(
        tms,
        &reader.asset.geo,
        &reader.asset.variable,
        host,
        raw_query,
    );
    crate::http::parsing::apply_tilejson_overrides(
        &mut tj, &q.common, host, "zarr", tms.id, raw_query,
    );
    Ok(json_ok(&tj, "application/json"))
}

pub(super) fn handle_map_html(
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let tms = require_tms(tms_id)?;
    let origin = crate::api::normalize_http_origin(host);
    let qs = crate::api::representation::query_suffix(raw_query);
    Ok(text_ok(
        build_map_html(&format!("{origin}/zarr/{}/tilejson.json{qs}", tms.id)),
        "text/html; charset=utf-8",
    ))
}

pub(super) async fn handle_wmts(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let (tms, reader) = (
        require_tms(tms_id)?,
        open_zarr_reader(engine, q, false, false).await?,
    );
    let tile_format = q
        .common
        .tile_format
        .as_deref()
        .unwrap_or(crate::api::representation::PNG.ext);
    let tile_scale = q.common.tile_scale.unwrap_or(1);
    Ok(text_ok(
        crate::api::metadata::build_zarr_wmts_xml_with_zoom(
            tms,
            &reader.asset.geo,
            &reader.asset.variable,
            &crate::api::metadata::ZarrWmtsOptions {
                host,
                raw_query,
                tile_format,
                tile_scale,
                use_epsg: q.common.use_epsg,
            },
            q.common.minzoom,
            q.common.maxzoom,
        ),
        "application/xml",
    ))
}
