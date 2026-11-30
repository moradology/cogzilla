//! Thin HTTP handlers for Zarr metadata, dataset inspection, OGC Tilesets, TileJSON, WMTS,
//! and Map HTML routes.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_zarr::{ZarrError, select_variable};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use serde_json::{Value, json};

use crate::stats::build_map_html;
use cogzilla_tms::{TmsDef, lookup_tms};

use super::query::{ZarrQuery, open_store_and_hierarchy};
use super::routes::json_ok;
use super::{resolve_geo_cached, server_zarr_caches};

pub(super) fn require_tms(tms_id: &str) -> Result<&'static TmsDef, ZarrError> {
    lookup_tms(tms_id).ok_or_else(|| ZarrError::InvalidSelection {
        detail: format!("unknown TileMatrixSet {tms_id:?}"),
    })
}

pub(super) async fn handle_info(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    as_geojson: bool,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let (info, wgs84) = cogzilla_tiler::zarr::build_zarr_info_json(
        &store,
        q.group.as_deref(),
        &sel_var,
        &group,
        &geo,
        &q.sel,
        q.temporal_op.as_deref(),
        q.decode_times,
        q.show_times,
    )
    .await?;
    if as_geojson {
        let feature = cogzilla_tiler::zarr::build_zarr_info_geojson(info, wgs84);
        Ok(json_ok(&feature, "application/geo+json"))
    } else {
        Ok(json_ok(&info, "application/json"))
    }
}

pub(super) async fn handle_bounds(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let body = cogzilla_tiler::zarr::build_zarr_bounds_json(&geo);
    Ok(json_ok(&body, "application/json"))
}

pub(super) async fn handle_validate(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let body = cogzilla_tiler::zarr::build_zarr_validate_json(
        server_zarr_caches(),
        q.url.as_deref(),
        &validator,
        &store,
        &hierarchy,
        q.group.as_deref(),
        &sel_var,
        &group,
    )
    .await?;
    Ok(json_ok(&body, "application/json"))
}

pub(super) async fn handle_dataset_keys(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (_store, hierarchy, _validator) = open_store_and_hierarchy(io, q).await?;
    let group = hierarchy.group(q.group.as_deref())?;
    Ok(json_ok(&json!(group.data_variables()), "application/json"))
}

pub(super) async fn handle_dataset_dimensions(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (_store, hierarchy, _validator) = open_store_and_hierarchy(io, q).await?;
    let group = hierarchy.group(q.group.as_deref())?;
    Ok(json_ok(&json!(group.dimensions()), "application/json"))
}

pub(super) async fn handle_dataset_dict(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (_store, hierarchy, _validator) = open_store_and_hierarchy(io, q).await?;
    let group = hierarchy.group(q.group.as_deref())?;
    let body = cogzilla_tiler::zarr::build_zarr_dataset_dict_json(&group);
    Ok(json_ok(&body, "application/json"))
}

pub(super) async fn handle_dataset_coordinate(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    coord_name: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, _validator) = open_store_and_hierarchy(io, q).await?;
    let group = hierarchy.group(q.group.as_deref())?;
    let body =
        cogzilla_tiler::zarr::build_zarr_coordinate_json(&store, &group, coord_name, q.decode_times)
            .await?;
    Ok(json_ok(&body, "application/json"))
}

pub(super) async fn handle_tileset_list(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let wgs84 = geo.wgs84_bounds();
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tilesets: Vec<Value> = cogzilla_tms::ALL_TMS
        .iter()
        .map(|tms| {
            json!({
                "title": format!("Zarr tileset ({})", tms.id),
                "dataType": "map",
                "crs": tms.crs_uri,
                "tileMatrixSetURI": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", tms.id),
                "boundingBox": {
                    "lowerLeft": [wgs84[0], wgs84[1]],
                    "upperRight": [wgs84[2], wgs84[3]],
                    "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
                },
                "links": [
                    {
                        "href": format!("{host}/zarr/tiles/{}{qs}", tms.id),
                        "rel": "self",
                        "type": "application/json",
                    },
                    {
                        "href": format!("{host}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id),
                        "rel": "item",
                        "templated": true,
                    },
                ],
            })
        })
        .collect();
    Ok(json_ok(&json!({ "tilesets": tilesets }), "application/json"))
}

pub(super) async fn handle_tileset(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let tms = require_tms(tms_id)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = cogzilla_tiler::zarr::grid::zoom_range_for_zarr_geo(tms, &geo);
    let limits: Vec<Value> = (minz..=maxz)
        .filter_map(|z| {
            let m = tms.matrix(z)?;
            let (min_col, max_col, min_row, max_row) = tms.tile_limits_for_wgs84_bounds(m, wgs84);
            Some(json!({
                "tileMatrix": m.id,
                "minTileRow": min_row,
                "maxTileRow": max_row,
                "minTileCol": min_col,
                "maxTileCol": max_col,
            }))
        })
        .collect();
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let body = json!({
        "title": format!("Zarr tileset ({})", tms.id),
        "dataType": "map",
        "crs": tms.crs_uri,
        "tileMatrixSetURI": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", tms.id),
        "tileMatrixSetLimits": limits,
        "boundingBox": {
            "lowerLeft": [wgs84[0], wgs84[1]],
            "upperRight": [wgs84[2], wgs84[3]],
            "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
        },
        "links": [
            {
                "href": format!("{host}/zarr/tiles/{}{qs}", tms.id),
                "rel": "self",
                "type": "application/json",
            },
            {
                "href": format!("{host}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id),
                "rel": "item",
                "templated": true,
            },
        ],
    });
    Ok(json_ok(&body, "application/json"))
}

pub(super) async fn handle_tilejson(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let tms = require_tms(tms_id)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = cogzilla_tiler::zarr::grid::zoom_range_for_zarr_geo(tms, &geo);
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tile_url = format!("{host}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id);
    let body = json!({
        "tilejson": "3.0.0",
        "name": sel_var.name,
        "version": "1.0.0",
        "scheme": "xyz",
        "tiles": [tile_url],
        "minzoom": minz,
        "maxzoom": maxz,
        "bounds": wgs84,
        "center": [0.5 * (wgs84[0] + wgs84[2]), 0.5 * (wgs84[1] + wgs84[3]), minz],
    });
    Ok(json_ok(&body, "application/json"))
}

pub(super) fn handle_map_html(
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let tms = require_tms(tms_id)?;
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tj_url = format!("{host}/zarr/{}/tilejson.json{qs}", tms.id);
    let html = build_map_html(&tj_url);
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(Full::new(Bytes::from(html)))
        .unwrap())
}

pub(super) async fn handle_wmts(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let tms = require_tms(tms_id)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = cogzilla_tiler::zarr::grid::zoom_range_for_zarr_geo(tms, &geo);
    let qs_esc = raw_query.replace('&', "&amp;");
    let tile_href = format!(
        "{host}/zarr/tiles/{}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}.png?{qs_esc}",
        tms.id
    );
    let xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<Capabilities xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1" version="1.0.0">
  <Contents>
    <Layer>
      <ows:Title>{title}</ows:Title>
      <ows:Identifier>{title}</ows:Identifier>
      <ows:WGS84BoundingBox>
        <ows:LowerCorner>{minx} {miny}</ows:LowerCorner>
        <ows:UpperCorner>{maxx} {maxy}</ows:UpperCorner>
      </ows:WGS84BoundingBox>
      <Format>image/png</Format>
      <TileMatrixSetLink><TileMatrixSet>{tms_id}</TileMatrixSet></TileMatrixSetLink>
      <ResourceURL format="image/png" resourceType="tile" template="{tile_href}"/>
    </Layer>
    <TileMatrixSet>
      <ows:Identifier>{tms_id}</ows:Identifier>
      <ows:SupportedCRS>{crs_uri}</ows:SupportedCRS>
      <!-- minzoom={minz} maxzoom={maxz} -->
    </TileMatrixSet>
  </Contents>
</Capabilities>"#,
        title = sel_var.name,
        minx = wgs84[0],
        miny = wgs84[1],
        maxx = wgs84[2],
        maxy = wgs84[3],
        tms_id = tms.id,
        crs_uri = tms.crs_uri,
    );
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static("application/xml"))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(Full::new(Bytes::from(xml)))
        .unwrap())
}
