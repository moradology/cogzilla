//! OGC API - Coverages, 2-D: `GET /{cog,zarr}/coverage` with `subset=` / `bbox=` over the
//! route's own `/bbox` render, and `GET /cog/coverage/{domainset,rangetype}` from `/cog/info`.
//! N-D CoverageJSON and multi-slice arrays are not offered.

use std::sync::Arc;

use bytes::Bytes;
use hyper::StatusCode;
use serde_json::{Value, json};

use super::Resp;
use crate::engine::TileEngine;
use crate::http::parsing::{percent_decode, query_key};
use crate::http::request_helpers::plain_resp;
use crate::http::responses::json_error_resp;
use crate::http::wms::{encode_component, internal_get, internal_get_resp};

const CRS84: &str = "http://www.opengis.net/def/crs/OGC/1.3/CRS84";

/// Answer `GET /{family}/coverage{/rest}`; `accept` is the request's `Accept` header.
pub(super) async fn handle_coverage(
    engine: &Arc<TileEngine>,
    family: &str,
    rest: &[&str],
    raw_query: &str,
    accept: Option<&str>,
) -> Resp {
    match (family, rest) {
        (_, []) => coverage(engine, family, raw_query, accept).await.unwrap_or_else(|e| *e),
        ("cog", [part @ ("domainset" | "rangetype")]) => description(engine, part, raw_query).await.unwrap_or_else(|e| *e),
        _ => json_error_resp(StatusCode::NOT_FOUND, "Not Found"),
    }
}

fn bad(msg: impl AsRef<str>) -> Box<Resp> {
    Box::new(json_error_resp(StatusCode::BAD_REQUEST, msg.as_ref()))
}

/// One axis of `subset=`: its name and a value or `low:high` interval, quotes removed.
fn parse_subset(raw: &str) -> Result<Vec<(String, Vec<String>)>, Box<Resp>> {
    let mut axes = Vec::new();
    let mut rest = raw.trim();
    while !rest.is_empty() {
        let open = rest.find('(').ok_or_else(|| bad(format!("invalid subset '{raw}' (expected axis(low:high))")))?;
        let close = rest.find(')').filter(|c| *c > open).ok_or_else(|| bad(format!("invalid subset '{raw}'")))?;
        let name = rest[..open].trim().to_string();
        let values = rest[open + 1..close].split(':').map(|v| v.trim().trim_matches('"').to_string()).collect::<Vec<_>>();
        if name.is_empty() || values.len() > 2 || values.iter().any(String::is_empty) {
            return Err(bad(format!("invalid subset '{raw}' (expected axis(low:high) or axis(value))")));
        }
        axes.push((name, values));
        rest = rest[close + 1..].trim_start().trim_start_matches(',').trim_start();
    }
    Ok(axes)
}

async fn coverage(engine: &Arc<TileEngine>, family: &str, raw_query: &str, accept: Option<&str>) -> Result<Resp, Box<Resp>> {
    let (mut x, mut y, mut format, mut crs) = (None::<[f64; 2]>, None::<[f64; 2]>, None::<String>, None::<String>);
    let mut passed: Vec<String> = Vec::new();
    for pair in raw_query.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let v = percent_decode(v);
        match query_key(k).to_ascii_lowercase().as_str() {
            "f" => format = Some(v),
            "subset-crs" | "bbox-crs" => crs = Some(v),
            "bbox" => {
                let n: Vec<f64> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                let [x0, y0, x1, y1] = n[..] else { return Err(bad(format!("invalid bbox '{v}'"))) };
                (x, y) = (Some([x0, x1]), Some([y0, y1]));
            }
            "subset" => {
                for (axis, values) in parse_subset(&v)? {
                    let range = || -> Result<[f64; 2], Box<Resp>> {
                        let n: Vec<f64> = values.iter().filter_map(|s| s.parse().ok()).collect();
                        match n[..] {
                            [lo, hi] if lo < hi => Ok([lo, hi]),
                            _ => Err(bad(format!("subset {axis} needs a numeric low:high interval"))),
                        }
                    };
                    match axis.to_ascii_lowercase().as_str() {
                        "x" | "lon" | "long" | "longitude" | "e" => x = Some(range()?),
                        "y" | "lat" | "latitude" | "n" => y = Some(range()?),
                        _ if family == "zarr" => {
                            // A non-spatial Zarr axis selects one slice through `sel=`.
                            let [value] = &values[..] else {
                                return Err(bad(format!("subset {axis} must name one slice (multi-slice coverages are not offered)")));
                            };
                            let dim = if axis.eq_ignore_ascii_case("t") { "time" } else { axis.as_str() };
                            passed.push(format!("sel={}", encode_component(&format!("{dim}={value}"))));
                        }
                        _ => return Err(bad(format!("unknown subset axis '{axis}' (use x/Lon and y/Lat)"))),
                    }
                }
            }
            _ => passed.push(pair.to_string()),
        }
    }
    let asked = format.as_deref().or(accept.and_then(|a| ["tiff", "png", "npy"].iter().find(|t| a.contains(*t)).copied()));
    let ext = match asked.map(|f| f.trim().to_ascii_lowercase()).as_deref() {
        None | Some("tif" | "tiff" | "geotiff" | "image/tiff" | "image/tiff; application=geotiff") => "tif",
        Some("png" | "image/png") => "png",
        Some("npy" | "application/x-npy") => "npy",
        Some(other) => return Err(bad(format!("unsupported coverage format '{other}' (use tif, png or npy)"))),
    };
    let mut query = passed.join("&");
    if let Some(crs) = crs {
        query.push_str(&format!("&coord_crs={}", encode_component(crs.trim())));
    }
    // An axis not subset spans the coverage.
    let (x, y) = match (x, y) {
        (Some(x), Some(y)) => (x, y),
        _ => {
            let bounds = bounds_of(engine, family, &query).await?;
            (x.unwrap_or([bounds[0], bounds[2]]), y.unwrap_or([bounds[1], bounds[3]]))
        }
    };
    Ok(internal_get_resp(engine, &format!("/{family}/bbox/{},{},{},{}.{ext}?{query}", x[0], y[0], x[1], y[1])).await)
}

async fn bounds_of(engine: &Arc<TileEngine>, family: &str, query: &str) -> Result<[f64; 4], Box<Resp>> {
    let doc = fetch_json(engine, &format!("/{family}/bounds?{query}")).await?;
    let _: &Value = &doc;
    serde_json::from_value(doc["bounds"].clone()).map_err(|_| bad("the dataset has no bounds"))
}

/// The JSON a route answers `uri` with, or its error response.
async fn fetch_json(engine: &Arc<TileEngine>, uri: &str) -> Result<Value, Box<Resp>> {
    let (status, body) = internal_get(engine, uri).await;
    if !status.is_success() {
        return Err(Box::new(plain_resp(status, body, "application/json")));
    }
    Ok(serde_json::from_slice(&body).unwrap_or_default())
}

/// `domainset` (the CRS84 grid) or `rangetype` (one field per band) of a COG.
async fn description(engine: &Arc<TileEngine>, part: &str, raw_query: &str) -> Result<Resp, Box<Resp>> {
    let info = fetch_json(engine, &format!("/cog/info?{raw_query}")).await?;
    let doc = if part == "rangetype" {
        let dtype = info["dtype"].as_str().unwrap_or("float32");
        let fields: Vec<Value> = info["band_descriptions"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|band| {
                let id = band[0].as_str().unwrap_or_default();
                json!({
                    "type": "Quantity",
                    "id": id,
                    "name": band[1].as_str().filter(|d| !d.is_empty()).unwrap_or(id),
                    "encodingInfo": { "dataType": format!("http://www.opengis.net/def/dataType/OGC/0/{dtype}") },
                })
            })
            .collect();
        json!({ "type": "DataRecord", "field": fields })
    } else {
        let [w, s, e, n] = bounds_of(engine, "cog", raw_query).await?;
        let (width, height) = (info["width"].as_f64().unwrap_or(1.0), info["height"].as_f64().unwrap_or(1.0));
        let axis = |label: &str, lo: f64, hi: f64, res: f64| {
            json!({ "type": "RegularAxis", "axisLabel": label, "lowerBound": lo, "upperBound": hi, "uomLabel": "deg", "resolution": res })
        };
        let index = |label: &str, size: f64| json!({ "type": "IndexAxis", "axisLabel": label, "lowerBound": 0, "upperBound": size - 1.0 });
        json!({
            "type": "DomainSet",
            "generalGrid": {
                "type": "GeneralGridCoverage",
                "srsName": CRS84,
                "axisLabels": ["Lon", "Lat"],
                "axis": [axis("Lon", w, e, (e - w) / width), axis("Lat", s, n, -(n - s) / height)],
                "gridLimits": {
                    "type": "GridLimits",
                    "srsName": "http://www.opengis.net/def/crs/OGC/0/Index2D",
                    "axisLabels": ["i", "j"],
                    "axis": [index("i", width), index("j", height)],
                },
            },
        })
    };
    Ok(plain_resp(StatusCode::OK, Bytes::from(doc.to_string()), "application/json"))
}
