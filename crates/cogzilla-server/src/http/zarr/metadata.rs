//! Thin HTTP handlers for Zarr metadata, dataset inspection, OGC Tilesets, TileJSON, WMTS,
//! and Map HTML routes.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_zarr::{ZarrError, select_variable};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use serde_json::json;

use crate::stats::build_map_html;
use cogzilla_tms::{TmsDef, lookup_tms};

use super::query::{ZarrQuery, open_store_and_hierarchy, open_zarr_ctx};
use super::routes::json_ok;
use super::server_zarr_caches;

pub(super) fn require_tms(tms_id: &str) -> Result<&'static TmsDef, ZarrError> {
    lookup_tms(tms_id).ok_or_else(|| ZarrError::InvalidSelection {
        detail: format!("unknown TileMatrixSet {tms_id:?}"),
    })
}

fn text_ok(body: String, content_type: &'static str) -> Response<Full<Bytes>> {
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(Full::new(Bytes::from(body)))
        .unwrap()
}

pub(super) async fn handle_info(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    as_geojson: bool,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let ctx = open_zarr_ctx(io, q, false).await?;
    let (sel_var, group) = (ctx.select_var(q)?, ctx.group()?);
    let (info, wgs84) = cogzilla_tiler::zarr::build_zarr_info_json(
        &ctx.store, q.zp.group.as_deref(), &sel_var, &group, &ctx.geo, &q.zp.sel,
        q.zp.temporal_op.as_deref(), q.zp.decode_times, q.zp.show_times,
    )
    .await?;
    if as_geojson {
        Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_info_geojson(info, wgs84), "application/geo+json"))
    } else {
        Ok(json_ok(&info, "application/json"))
    }
}

pub(super) async fn handle_bounds(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let ctx = open_zarr_ctx(io, q, false).await?;
    Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_bounds_json(&ctx.geo), "application/json"))
}

pub(super) async fn handle_validate(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.zp.group.as_deref(), q.zp.variable.as_deref())?;
    let group = hierarchy.group(q.zp.group.as_deref())?;
    let body = cogzilla_tiler::zarr::build_zarr_validate_json(
        server_zarr_caches(), q.url(), &validator, &store, &hierarchy, q.zp.group.as_deref(),
        &sel_var, &group,
    )
    .await?;
    Ok(json_ok(&body, "application/json"))
}

pub(super) async fn handle_dataset_keys(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (_, hierarchy, _) = open_store_and_hierarchy(io, q).await?;
    Ok(json_ok(&json!(hierarchy.group(q.zp.group.as_deref())?.data_variables()), "application/json"))
}

pub(super) async fn handle_dataset_dimensions(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (_, hierarchy, _) = open_store_and_hierarchy(io, q).await?;
    Ok(json_ok(&json!(hierarchy.group(q.zp.group.as_deref())?.dimensions()), "application/json"))
}

pub(super) async fn handle_dataset_dict(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (_, hierarchy, _) = open_store_and_hierarchy(io, q).await?;
    let group = hierarchy.group(q.zp.group.as_deref())?;
    Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_dataset_dict_json(&group), "application/json"))
}

pub(super) async fn handle_dataset_coordinate(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    coord_name: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, _) = open_store_and_hierarchy(io, q).await?;
    let group = hierarchy.group(q.zp.group.as_deref())?;
    let body = cogzilla_tiler::zarr::build_zarr_coordinate_json(
        &store, &group, coord_name, q.zp.decode_times,
    )
    .await?;
    Ok(json_ok(&body, "application/json"))
}

pub(super) async fn handle_tileset_list(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let ctx = open_zarr_ctx(io, q, false).await?;
    Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_tileset_list_json(&ctx.geo, host, raw_query), "application/json"))
}

pub(super) async fn handle_tileset(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (tms, ctx) = (require_tms(tms_id)?, open_zarr_ctx(io, q, false).await?);
    Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_tileset_json(tms, &ctx.geo, host, raw_query), "application/json"))
}

pub(super) async fn handle_tilejson(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (tms, ctx) = (require_tms(tms_id)?, open_zarr_ctx(io, q, false).await?);
    let sel_var = ctx.select_var(q)?;
    Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_tilejson(tms, &ctx.geo, &sel_var.name, host, raw_query), "application/json"))
}

pub(super) fn handle_map_html(
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let tms = require_tms(tms_id)?;
    let qs = if raw_query.is_empty() { String::new() } else { format!("?{raw_query}") };
    Ok(text_ok(build_map_html(&format!("{host}/zarr/{}/tilejson.json{qs}", tms.id)), "text/html; charset=utf-8"))
}

pub(super) async fn handle_wmts(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (tms, ctx) = (require_tms(tms_id)?, open_zarr_ctx(io, q, false).await?);
    let sel_var = ctx.select_var(q)?;
    Ok(text_ok(cogzilla_tiler::zarr::build_zarr_wmts_xml(tms, &ctx.geo, &sel_var.name, host, raw_query), "application/xml"))
}
