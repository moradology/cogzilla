//! OGC API Tiles JSON builders and STAC render entry builders.

pub use cogzilla_tiler::deps::raster::text::percent_encode_component;
pub use cogzilla_tiler::stac::server_helpers::apply_point_filters;

use super::parsing::{filter_tile_template_query, query_key};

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
    let tile_q: String = filter_tile_template_query(raw_query)
        .split('&')
        .filter(|pair| !pair.is_empty() && query_key(pair.split('=').next().unwrap_or("")) != "crs")
        .collect::<Vec<_>>()
        .join("&");
    let tile_q_suffix = if tile_q.is_empty() {
        String::new()
    } else {
        format!("?{tile_q}")
    };
    let [w, s, e, n] = bounds.unwrap_or([-180.0, -90.0, 180.0, 90.0]);
    let limits: Vec<serde_json::Value> = tms_def
        .matrices
        .iter()
        .filter(|m| {
            let Ok(z) = m.id.parse::<u8>() else {
                return false;
            };
            minzoom.is_none_or(|mn| z >= mn) && maxzoom.is_none_or(|mx| z <= mx)
        })
        .map(|m| {
            let (min_col, max_col, min_row, max_row) =
                tms_def.tile_limits_for_wgs84_bounds(m, [w, s, e, n]);
            serde_json::json!({
                "tileMatrix": m.id,
                "minTileRow": min_row,
                "maxTileRow": max_row,
                "minTileCol": min_col,
                "maxTileCol": max_col,
            })
        })
        .collect();
    serde_json::json!({
        "title": tms_def.id,
        "id": tms_def.id,
        "tileMatrixSetId": tms_def.id,
        "tileMatrixSetURI": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", tms_def.id),
        "dataType": "map",
        "crs": tms_def.crs_uri,
        "accessConstraints": "unclassified",
        "boundingBox": {
            "lowerLeft": [w, s],
            "upperRight": [e, n],
            "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
        },
        "tileMatrixSetLimits": limits,
        "links": [
            {
                "href": format!("{origin}/{route_prefix}/tiles/{}{q_suffix}", tms_def.id),
                "rel": "self",
                "type": "application/json",
                "title": tms_def.id,
            },
            {
                "href": format!("{origin}/tileMatrixSets/{}", tms_def.id),
                "rel": "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme",
                "type": "application/json",
                "title": format!("Definition of '{}' tile matrix set", tms_def.id),
            },
            {
                "href": format!("{origin}/{route_prefix}/tiles/{}/{{tileMatrix}}/{{tileCol}}/{{tileRow}}{tile_q_suffix}", tms_def.id),
                "rel": "item",
                "type": "image/png",
                "title": "Tiles",
                "templated": true,
            },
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
    let tilesets: Vec<serde_json::Value> = cogzilla_tiler::deps::tms::ALL_TMS
        .iter()
        .map(|t| {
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
        })
        .collect();
    serde_json::json!({ "tilesets": tilesets })
}

pub fn strip_null_object_fields(mut v: serde_json::Value) -> serde_json::Value {
    if let Some(obj) = v.as_object_mut() {
        obj.retain(|_, val| !val.is_null());
    }
    v
}

pub fn utc_now_rfc3339() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    #[cfg(target_arch = "wasm32")]
    let secs = 0i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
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
mod tests {
    use super::*;

    #[test]
    fn strip_null_object_fields_removes_only_top_level_nulls() {
        let input = serde_json::json!({
            "a": 1,
            "b": null,
            "c": "ok",
            "nested": { "inner": null }
        });
        let stripped = strip_null_object_fields(input);
        assert_eq!(stripped.get("a"), Some(&serde_json::json!(1)));
        assert!(stripped.get("b").is_none());
        assert_eq!(stripped.get("c"), Some(&serde_json::json!("ok")));
        assert_eq!(stripped["nested"]["inner"], serde_json::Value::Null);

        let arr = serde_json::json!([1, null, 2]);
        assert_eq!(strip_null_object_fields(arr.clone()), arr);
    }

    #[test]
    fn utc_now_rfc3339_matches_iso8601_utc_shape() {
        let ts = utc_now_rfc3339();
        assert_eq!(ts.len(), 20, "unexpected timestamp: {ts}");
        assert_eq!(&ts[4..5], "-");
        assert_eq!(&ts[7..8], "-");
        assert_eq!(&ts[10..11], "T");
        assert_eq!(&ts[13..14], ":");
        assert_eq!(&ts[16..17], ":");
        assert_eq!(&ts[19..20], "Z");
        assert!(ts[0..4].chars().all(|c| c.is_ascii_digit()));
    }

    #[test]
    fn build_ogc_tileset_json_filters_zooms_strips_crs_and_applies_prefix() {
        let wmq = cogzilla_tiler::deps::tms::ALL_TMS
            .iter()
            .find(|t| t.id == "WebMercatorQuad")
            .expect("WebMercatorQuad TMS");
        let doc = build_ogc_tileset_json(&OgcTilesetParams {
            host: "https://tiles.example.com",
            forwarded_prefix: "/api/v1",
            route_prefix: "cog",
            tms_def: wmq,
            raw_query: "url=s3://b/a.tif&crs=EPSG:4326&bidx=1",
            bounds: Some([-10.0, 20.0, 10.0, 40.0]),
            minzoom: Some(2),
            maxzoom: Some(4),
        });
        assert_eq!(doc["id"], "WebMercatorQuad");
        assert_eq!(doc["boundingBox"]["lowerLeft"], serde_json::json!([-10.0, 20.0]));
        assert_eq!(doc["boundingBox"]["upperRight"], serde_json::json!([10.0, 40.0]));

        let limits = doc["tileMatrixSetLimits"].as_array().unwrap();
        assert_eq!(limits.len(), 3);
        assert_eq!(limits[0]["tileMatrix"], "2");
        assert_eq!(limits[2]["tileMatrix"], "4");

        let links = doc["links"].as_array().unwrap();
        let self_href = links[0]["href"].as_str().unwrap();
        assert!(self_href.starts_with("https://tiles.example.com/api/v1/cog/tiles/WebMercatorQuad?"));
        assert!(self_href.contains("crs=EPSG:4326"));

        let item_href = links[2]["href"].as_str().unwrap();
        assert!(item_href.starts_with("https://tiles.example.com/api/v1/cog/tiles/WebMercatorQuad/{tileMatrix}/{tileCol}/{tileRow}?"));
        assert!(!item_href.contains("crs="));
        assert!(item_href.contains("bidx=1"));
    }

    #[test]
    fn build_ogc_tilesets_list_contains_all_tms() {
        let list = build_ogc_tilesets_list("https://example.com", "", "cog", "", None);
        let tilesets = list["tilesets"].as_array().unwrap();
        assert_eq!(tilesets.len(), cogzilla_tiler::deps::tms::ALL_TMS.len());
    }

    #[test]
    fn build_stac_render_entry_and_collection_encode_render_params() {
        let render = serde_json::json!({
            "title": "True Color",
            "minmax_zoom": [0, 12],
            "tilematrixsets": ["WebMercatorQuad"],
            "assets": ["red", "green", "blue"],
            "rescale": [[0, 3000], [0, 3000], [0, 3000]],
            "bidx": [1, 2],
            "colormap": { "0": [0, 0, 0, 255] },
            "colormap_name": "viridis",
            "unscale": true,
            "nodata": 0
        });
        let entry = build_stac_render_entry(
            "https://example.com",
            "/v2",
            "https://stac.example.com/item.json",
            "true color",
            &render,
        );
        assert_eq!(entry["valid"], true);
        let links = entry["links"].as_array().unwrap();
        let self_href = links[0]["href"].as_str().unwrap();
        assert!(self_href.starts_with("https://example.com/v2/stac/renders/true%20color?url="));
        let tj_href = links[1]["href"].as_str().unwrap();
        assert!(tj_href.contains("assets=red"));
        assert!(tj_href.contains("rescale=0,3000"));
        assert!(tj_href.contains("bidx=1"));
        assert!(tj_href.contains("colormap_name=viridis"));
        assert!(tj_href.contains("unscale=true"));
        assert!(tj_href.contains("nodata=0"));
        assert!(!tj_href.contains("title="));
        assert!(!tj_href.contains("minmax_zoom="));

        let mut map = serde_json::Map::new();
        map.insert("rgb".into(), entry);
        let coll = build_renders_collection_json("https://example.com", "/v2", "https%3A%2F%2Fa", map);
        assert!(coll["renders"].get("rgb").is_some());
        assert_eq!(
            coll["links"][0]["href"],
            "https://example.com/v2/stac/renders?url=https%3A%2F%2Fa"
        );
    }
}
