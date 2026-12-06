//! OGC API Tiles JSON builders and STAC render entry builders.

pub use cogzilla_tiler::deps::raster::text::percent_encode_component;
pub use cogzilla_tiler::stac::server_helpers::apply_point_filters;

use super::ogc_docs::{
    CRS84_URI, OgcTilesetSpec, TILING_SCHEME_REL, build_ogc_tileset_doc,
    build_ogc_tilesets_list_doc, tile_matrix_limits_json,
};

/// Parameters for [`build_ogc_tileset_json`].
#[derive(Debug, Clone, Copy)]
pub struct OgcTilesetParams<'a> {
    pub host: &'a str,
    pub forwarded_prefix: &'a str,
    pub route_prefix: &'a str,
    pub tms_def: &'a cogzilla_tiler::deps::tms::TmsDef,
    pub raw_query: &'a str,
    pub bounds: Option<[f64; 4]>,
    pub minzoom: Option<u8>,
    pub maxzoom: Option<u8>,
}

pub fn build_ogc_tileset_json(params: &OgcTilesetParams<'_>) -> serde_json::Value {
    let OgcTilesetParams {
        host,
        forwarded_prefix,
        route_prefix,
        tms_def,
        raw_query,
        bounds,
        minzoom,
        maxzoom,
    } = *params;
    let origin = super::normalize_http_origin_with_prefix(host, forwarded_prefix);
    let q_suffix = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tile_q = super::parsing::filter_tile_query(raw_query, &["use_epsg", "zooms", "crs"]);
    let tile_q_suffix = if tile_q.is_empty() {
        String::new()
    } else {
        format!("?{tile_q}")
    };
    let wgs84 = bounds.unwrap_or([-180.0, -90.0, 180.0, 90.0]);
    let limits: Vec<serde_json::Value> = tms_def
        .matrices
        .iter()
        .filter(|m| {
            let Ok(z) = m.id.parse::<u8>() else {
                return false;
            };
            minzoom.is_none_or(|mn| z >= mn) && maxzoom.is_none_or(|mx| z <= mx)
        })
        .map(|m| tile_matrix_limits_json(tms_def, m, wgs84))
        .collect();
    build_ogc_tileset_doc(OgcTilesetSpec {
        title: tms_def.id.to_string(),
        crs: tms_def.crs_uri,
        bounds: wgs84,
        bbox_crs: CRS84_URI,
        id: Some(tms_def.id),
        tile_matrix_set_id: Some(tms_def.id),
        tile_matrix_set_uri: Some(format!(
            "http://www.opengis.net/def/tilematrixset/OGC/1.0/{}",
            tms_def.id
        )),
        access_constraints: Some("unclassified"),
        limits: Some(limits),
        links: vec![
            serde_json::json!({
                "href": format!("{origin}/{route_prefix}/tiles/{}{q_suffix}", tms_def.id),
                "rel": "self",
                "type": "application/json",
                "title": tms_def.id,
            }),
            serde_json::json!({
                "href": format!("{origin}/tileMatrixSets/{}", tms_def.id),
                "rel": TILING_SCHEME_REL,
                "type": "application/json",
                "title": format!("Definition of '{}' tile matrix set", tms_def.id),
            }),
            serde_json::json!({
                "href": format!("{origin}/{route_prefix}/tiles/{}/{{tileMatrix}}/{{tileCol}}/{{tileRow}}{tile_q_suffix}", tms_def.id),
                "rel": "item",
                "type": "image/png",
                "title": "Tiles",
                "templated": true,
            }),
        ],
    })
}

pub fn build_ogc_tilesets_list(
    host: &str,
    forwarded_prefix: &str,
    route_prefix: &str,
    raw_query: &str,
    bounds: Option<[f64; 4]>,
) -> serde_json::Value {
    build_ogc_tilesets_list_doc(cogzilla_tiler::deps::tms::ALL_TMS.iter().map(|t| {
        build_ogc_tileset_json(&OgcTilesetParams {
            host,
            forwarded_prefix,
            route_prefix,
            tms_def: t,
            raw_query,
            bounds,
            minzoom: None,
            maxzoom: None,
        })
    }))
}

pub fn strip_null_object_fields(mut v: serde_json::Value) -> serde_json::Value {
    if let Some(obj) = v.as_object_mut() {
        obj.retain(|_, val| !val.is_null());
    }
    v
}

pub fn utc_now_rfc3339() -> String {
    use cogzilla_tiler::deps::raster::datetime::{NS_PER_SEC, format_utc_ns_rfc3339};
    #[cfg(not(target_arch = "wasm32"))]
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    #[cfg(target_arch = "wasm32")]
    let secs = 0i64;
    format_utc_ns_rfc3339(i128::from(secs) * NS_PER_SEC)
        .unwrap_or_else(|| "1970-01-01T00:00:00Z".into())
}

pub fn build_stac_render_entry(
    host: &str,
    forwarded_prefix: &str,
    stac_url: &str,
    render_id: &str,
    render: &serde_json::Value,
) -> serde_json::Value {
    let origin = super::normalize_http_origin_with_prefix(host, forwarded_prefix);
    let enc_url = percent_encode_component(stac_url);
    let enc_rid = percent_encode_component(render_id);
    let mut qs_parts = vec![format!("url={enc_url}")];
    if let Some(obj) = render.as_object() {
        for (k, v) in obj {
            let ek = percent_encode_component(k);
            match k.as_str() {
                "title" | "minmax_zoom" | "tilematrixsets" => continue,
                "assets" => {
                    if let Some(arr) = v.as_array() {
                        for a in arr {
                            if let Some(s) = a.as_str() {
                                qs_parts.push(format!("assets={}", percent_encode_component(s)));
                            }
                        }
                    }
                }
                "rescale" => {
                    if let Some(arr) = v.as_array() {
                        for pair in arr {
                            if let Some(p) = pair.as_array()
                                && p.len() == 2
                            {
                                qs_parts.push(format!("rescale={},{}", p[0], p[1]));
                            }
                        }
                    }
                }
                "bidx" => {
                    if let Some(arr) = v.as_array() {
                        for b in arr {
                            qs_parts.push(format!("bidx={b}"));
                        }
                    }
                }
                "colormap" => match v {
                    serde_json::Value::String(s) => {
                        qs_parts.push(format!("colormap={}", percent_encode_component(s)));
                    }
                    serde_json::Value::Object(_) | serde_json::Value::Array(_) => {
                        qs_parts.push(format!(
                            "colormap={}",
                            percent_encode_component(&v.to_string())
                        ));
                    }
                    _ => {}
                },
                _ => match v {
                    serde_json::Value::String(s) => {
                        qs_parts.push(format!("{ek}={}", percent_encode_component(s)));
                    }
                    serde_json::Value::Number(n) => qs_parts.push(format!("{ek}={n}")),
                    serde_json::Value::Bool(b) => qs_parts.push(format!("{ek}={b}")),
                    _ => {}
                },
            }
        }
    }
    let render_qs = qs_parts.join("&");
    serde_json::json!({
        "valid": true,
        "params": render,
        "links": [
            {
                "rel": "self",
                "type": "application/json",
                "href": format!("{origin}/stac/renders/{enc_rid}?url={enc_url}"),
            },
            {
                "rel": "tilesets-map",
                "type": "application/json",
                "title": "TileJSON",
                "href": format!("{origin}/stac/WebMercatorQuad/tilejson.json?{render_qs}"),
            },
            {
                "rel": "tilesets-map",
                "type": "application/xml",
                "title": "WMTS",
                "href": format!("{origin}/stac/WebMercatorQuad/WMTSCapabilities.xml?{render_qs}"),
            },
        ],
    })
}

/// Build the `/stac/renders` collection JSON payload with self link.
pub fn build_renders_collection_json(
    host: &str,
    forwarded_prefix: &str,
    encoded_url: &str,
    renders_map: serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let origin = super::normalize_http_origin_with_prefix(host, forwarded_prefix);
    serde_json::json!({
        "renders": serde_json::Value::Object(renders_map),
        "links": [{
            "rel": "self",
            "type": "application/json",
            "href": format!("{origin}/stac/renders?url={encoded_url}"),
        }],
    })
}

#[cfg(test)]
mod tests;
