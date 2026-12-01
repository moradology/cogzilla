//! Thin HTTP handlers for Zarr metadata, dataset inspection, OGC Tilesets, TileJSON, WMTS,
//! and Map HTML routes, backed by [`ZarrReader`](cogzilla_tiler::ZarrReader) (`DatasetReader`).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::DatasetReader;
use cogzilla_tiler::deps::zarr::{ZarrError, select_variable};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::Response;
use serde_json::json;

use crate::stats::build_map_html;
use cogzilla_tiler::deps::tms::{TmsDef, lookup_tms};

use super::query::{ZarrQuery, open_store_and_hierarchy, open_zarr_reader};
use crate::http::responses::json_full_ok as json_ok;
use super::server_zarr_caches;

pub(super) fn require_tms(tms_id: &str) -> Result<&'static TmsDef, ZarrError> {
    lookup_tms(tms_id).ok_or_else(|| ZarrError::InvalidSelection {
        detail: format!("unknown TileMatrixSet {tms_id:?}"),
    })
}

fn text_ok(body: String, content_type: &'static str) -> Response<Full<Bytes>> {
    let mut resp = Response::new(Full::new(Bytes::from(body)));
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}

pub(super) async fn handle_info(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    q: &ZarrQuery,
    as_geojson: bool,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let reader = open_zarr_reader(io, None, q, false, false).await?;
    let (sel_var, group) = (reader.asset.selected_variable(), reader.group()?);
    let (info, wgs84) = cogzilla_tiler::zarr::build_zarr_info_json(
        &reader.asset.store, q.zp.group.as_deref(), &sel_var, &group, &reader.asset.geo,
        &q.zp.sel, q.zp.temporal_op.as_deref(), q.zp.decode_times, q.zp.show_times,
    )
    .await?;
    if as_geojson {
        Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_info_geojson(info, wgs84), "application/geo+json"))
    } else {
        Ok(json_ok(&info, "application/json"))
    }
}

pub(super) async fn handle_bounds(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let reader = open_zarr_reader(io, None, q, false, false).await?;
    let bounds = reader.info().bounds_wgs84;
    Ok(json_ok(
        &json!({ "bounds": bounds, "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84" }),
        "application/json",
    ))
}

pub(super) async fn handle_validate(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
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
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (_, hierarchy, _) = open_store_and_hierarchy(io, q).await?;
    Ok(json_ok(&json!(hierarchy.group(q.zp.group.as_deref())?.data_variables()), "application/json"))
}

pub(super) async fn handle_dataset_dimensions(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (_, hierarchy, _) = open_store_and_hierarchy(io, q).await?;
    Ok(json_ok(&json!(hierarchy.group(q.zp.group.as_deref())?.dimensions()), "application/json"))
}

pub(super) async fn handle_dataset_dict(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (_, hierarchy, _) = open_store_and_hierarchy(io, q).await?;
    let group = hierarchy.group(q.zp.group.as_deref())?;
    Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_dataset_dict_json(&group), "application/json"))
}

pub(super) async fn handle_dataset_coordinate(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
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
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    q: &ZarrQuery,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let reader = open_zarr_reader(io, None, q, false, false).await?;
    Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_tileset_list_json(&reader.asset.geo, host, raw_query), "application/json"))
}

pub(super) async fn handle_tileset(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (tms, reader) = (require_tms(tms_id)?, open_zarr_reader(io, None, q, false, false).await?);
    Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_tileset_json(tms, &reader.asset.geo, host, raw_query), "application/json"))
}

pub(super) async fn handle_tilejson(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (tms, reader) = (require_tms(tms_id)?, open_zarr_reader(io, None, q, false, false).await?);
    Ok(json_ok(&cogzilla_tiler::zarr::build_zarr_tilejson(tms, &reader.asset.geo, &reader.asset.variable, host, raw_query), "application/json"))
}

pub(super) fn handle_map_html(
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let tms = require_tms(tms_id)?;
    let origin = cogzilla_tiler::deps::tms::normalize_http_origin(host);
    let qs = if raw_query.is_empty() { String::new() } else { format!("?{raw_query}") };
    Ok(text_ok(build_map_html(&format!("{origin}/zarr/{}/tilejson.json{qs}", tms.id)), "text/html; charset=utf-8"))
}

pub(super) async fn handle_wmts(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (tms, reader) = (require_tms(tms_id)?, open_zarr_reader(io, None, q, false, false).await?);
    let tile_format = q.common.tile_format.as_deref().unwrap_or("png");
    let tile_scale = q.common.tile_scale.unwrap_or(1);
    Ok(text_ok(
        cogzilla_tiler::zarr::build_zarr_wmts_xml(
            tms,
            &reader.asset.geo,
            &reader.asset.variable,
            host,
            raw_query,
            tile_format,
            tile_scale,
            q.common.use_epsg,
        ),
        "application/xml",
    ))
}
