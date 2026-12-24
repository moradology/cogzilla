//! WMS on the STAC, Zarr, MosaicJSON, mosaic catalog and pgSTAC routes: one adapter that checks
//! the WMS request, then answers it from the route's own `/bounds`, `/bbox` and `/point`.

use http_body_util::{BodyExt, Full};
use hyper::http::response::Parts;
use hyper::{Request, StatusCode};

use super::*;
use crate::api::wms::wms_dataset_query;
use crate::http::RespBody;
use crate::http::responses::{OutOfCoverage, RetryOnSourceChanged};

/// The layer name of a WMS endpoint the adapter serves, or `None` for any other path: the
/// route family (`stac`, `zarr`, `mosaicjson`), the catalog name, or the pgSTAC id.
pub(in crate::http) fn route_wms_layer<'a>(segs: &[&'a str]) -> Option<&'a str> {
    match segs {
        [family @ ("stac" | "zarr" | "mosaicjson"), "wms"] => Some(family),
        ["mosaic", name, "wms"] => Some(name),
        #[cfg(feature = "pgstac")]
        ["collections" | "searches", id, "wms"] => Some(id),
        _ => None,
    }
}

/// Answer a WMS request on `path` (`{base}/wms`). Every check the standard makes of the request
/// is done before the dataset is looked up, so a bad request is a 400 report, never a 404.
pub(in crate::http) async fn handle_route_wms(
    engine: &Arc<TileEngine>,
    host: &str,
    path: &str,
    raw_query: &str,
    layer: &str,
) -> Resp {
    let p = WmsParams::parse(raw_query);
    let pq = crate::http::query::parse_query(Some(raw_query));
    let call = match classify_wms_request(
        &p,
        layer,
        pq.webp_quality,
        pq.jpeg_quality,
        pq.jxl_quality,
        pq.quality_lossless,
    ) {
        Ok(call) => call,
        Err(report) => return outcome_resp(StatusCode::BAD_REQUEST, report),
    };
    // `/zarr/wms/` is `/zarr/wms`: the base is everything before the final `wms` segment.
    let trimmed = path.trim_end_matches('/');
    let base = trimmed.strip_suffix("/wms").unwrap_or(trimmed);
    let family = base
        .trim_start_matches('/')
        .split('/')
        .next()
        .unwrap_or_default();
    if let WmsCall::Map {
        version, request, ..
    } = &call
    {
        // The CRS is checked against what the capabilities offer before the dataset is opened.
        if let Err(fault) =
            check_crs_in(&request.crs_name, &wms_layer_crs(None, *version), *version)
        {
            return outcome_resp(StatusCode::BAD_REQUEST, fault.report(*version));
        }
    }
    let mut query = wms_dataset_query(raw_query)
        .split('&')
        .filter(|pair| {
            let key =
                query_key(pair.split_once('=').map_or(*pair, |(k, _)| k)).to_ascii_lowercase();
            !matches!(key.as_str(), "time_dim" | "elevation_dim")
        })
        .collect::<Vec<_>>()
        .join("&");
    let version = match &call {
        WmsCall::Capabilities { version, .. } | WmsCall::Map { version, .. } => *version,
    };
    if let Err(fault) = apply_dimensions(&p, family, raw_query, &mut query) {
        return outcome_resp(StatusCode::BAD_REQUEST, fault.report(version));
    }
    match call {
        WmsCall::Capabilities {
            version,
            content_type,
        } => {
            let route = if family == "collections" || family == "searches" {
                "info"
            } else {
                "bounds"
            };
            let (parts, body) = internal_get(engine, &format!("{base}/{route}?{query}")).await;
            if !parts.status.is_success() {
                return engine_fault(&parts, &body, version);
            }
            let doc: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let bounds = ["bounds", "bbox"]
                .iter()
                .find_map(|k| serde_json::from_value::<[f64; 4]>(doc[*k].clone()).ok())
                .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
            let service = match family {
                "stac" => "STAC",
                "zarr" => "Zarr",
                "mosaicjson" => "MosaicJSON",
                "mosaic" => "mosaic",
                _ => "pgSTAC",
            };
            let layer = WmsLayer {
                path,
                name: layer,
                title: layer,
                service,
            };
            let xml = build_wms_layer_capabilities(&layer, host, raw_query, bounds, None, version);
            plain_resp(StatusCode::OK, Bytes::from(xml), content_type)
        }
        WmsCall::Map {
            version,
            request,
            feature_info,
        } => {
            let GetMapRequest {
                bbox,
                dst_crs,
                dst_epsg,
                out_w,
                out_h,
                fmt,
                ct,
                transparent,
                bgcolor,
                ..
            } = *request;
            let crs = format!("EPSG:{dst_epsg}");
            if let Some(FeatureInfoPoint {
                column,
                row,
                info_format,
            }) = feature_info
            {
                // The centre of the pixel (WMS 1.3.0 §7.4.3.7), as `handle_cog_wms` takes it.
                let x =
                    bbox[0] + (f64::from(column) + 0.5) * (bbox[2] - bbox[0]) / f64::from(out_w);
                let y = bbox[3] - (f64::from(row) + 0.5) * (bbox[3] - bbox[1]) / f64::from(out_h);
                let resp = internal_get_resp(
                    engine,
                    &format!("{base}/point/{x},{y}?{query}&coord_crs={crs}"),
                )
                .await;
                let status = resp.status();
                let off_data = resp.extensions().get::<OutOfCoverage>().is_some();
                let (parts, body) = resp.into_parts();
                let body = collect_body(body).await;
                let point = if status.is_success() {
                    serde_json::from_slice(&body).unwrap_or_default()
                } else if off_data {
                    serde_json::json!({ "values": [null] })
                } else {
                    return engine_fault(&parts, &body, version);
                };
                let mut flat = Vec::new();
                flatten_values(&point, &mut flat);
                let text_point = serde_json::json!({ "values": flat });
                let body = if info_format.contains("json") {
                    feature_info_body(
                        &point,
                        SampleType::Float64,
                        info_format,
                        dst_crs.to_lonlat_deg_raw(x, y),
                    )
                } else {
                    feature_info_text(&text_point, SampleType::Int32)
                };
                let mut resp = plain_resp(StatusCode::OK, Bytes::from(body), info_format);
                if status.is_success() {
                    copy_result_headers(&parts.headers, &mut resp);
                }
                return resp;
            }
            let picture = matches!(
                fmt,
                OutputFormat::Png
                    | OutputFormat::Webp { .. }
                    | OutputFormat::Avif { .. }
                    | OutputFormat::Jxl { .. }
                    | OutputFormat::Jpeg { .. }
            );
            let opaque = picture && !transparent.unwrap_or(false);
            let ext = match ct {
                "image/jpeg" => "jpg",
                "image/webp" => "webp",
                "image/avif" => "avif",
                "image/jxl" => "jxl",
                "image/png" => "png",
                _ => "tif",
            };
            // An opaque map is drawn as a masked PNG and laid on the background (§7.3.3.9).
            let render_ext = if opaque { "png" } else { ext };
            // The background is laid where the mask is clear, so an opaque map always asks for it,
            // while keeping any invalid `return_mask` value so validation still rejects it.
            let render_query = if opaque {
                let mut invalid_mask = false;
                let kept = query
                    .split('&')
                    .filter(|pair| {
                        let (k, v) = pair.split_once('=').unwrap_or((*pair, ""));
                        if query_key(k).eq_ignore_ascii_case("return_mask") {
                            if parse_bool_param(v).is_some() {
                                return false;
                            }
                            invalid_mask = true;
                        }
                        true
                    })
                    .collect::<Vec<_>>()
                    .join("&");
                if invalid_mask {
                    kept
                } else {
                    format!("{kept}&return_mask=true")
                }
            } else {
                query.clone()
            };
            let [x0, y0, x1, y1] = bbox;
            let uri = format!(
                "{base}/bbox/{x0},{y0},{x1},{y1}/{out_w}x{out_h}.{render_ext}?{render_query}&coord_crs={crs}&dst_crs={crs}"
            );
            let resp = internal_get_resp(engine, &uri).await;
            let status = resp.status();
            if status.is_success() && !opaque {
                let mut resp = resp;
                if ct == "image/tiff" {
                    resp.headers_mut().insert(
                        hyper::header::CONTENT_TYPE,
                        hyper::header::HeaderValue::from_static("image/tiff"),
                    );
                }
                return resp;
            }
            let off_data = resp.extensions().get::<OutOfCoverage>().is_some();
            let (parts, body) = resp.into_parts();
            let body = collect_body(body).await;
            let pixels = out_w as usize * out_h as usize;
            let mut rgba = if status.is_success() {
                match cogzilla_tiler::decode_png_rgba(&body) {
                    Ok((_, _, rgba)) if rgba.len() == pixels * 4 => rgba,
                    _ => {
                        return outcome_resp(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            WmsFault::uncoded("undecodable map".to_string()).report(version),
                        );
                    }
                }
            } else if picture && off_data {
                // A box off the layer gets a blank map (WMS 1.3.0 §7.3.3.6).
                vec![0u8; pixels * 4]
            } else {
                return engine_fault(&parts, &body, version);
            };
            if opaque {
                lay_on_background(&mut rgba, bgcolor);
            }
            let data = encode_rgba_output(out_w as usize, out_h as usize, &rgba, fmt, !opaque);
            let mut resp = plain_resp(StatusCode::OK, data, ct);
            if status.is_success() {
                copy_result_headers(&parts.headers, &mut resp);
            }
            resp
        }
    }
}

/// What a route said about its pixels or values still holds once WMS re-encodes them. Its
/// ETag does not: these are other bytes.
fn copy_result_headers(from: &hyper::HeaderMap, resp: &mut Resp) {
    for name in [
        "cache-control",
        "x-failed-assets",
        "x-assets",
        "content-bbox",
        "content-crs",
    ] {
        if let Some(value) = from.get(name) {
            resp.headers_mut().insert(name, value.clone());
        }
    }
}

/// Map `TIME` and `ELEVATION` onto the route's own selection: Zarr `sel=` (one slice: an
/// interval or list is `InvalidDimensionValue`, WMS 1.3.0 Annex C) and pgSTAC collection
/// `datetime=`. A registered search renders its stored query, so `TIME` there is refused.
fn apply_dimensions(
    p: &WmsParams,
    family: &str,
    raw_query: &str,
    query: &mut String,
) -> Result<(), WmsFault> {
    let pairs = || {
        raw_query
            .split('&')
            .filter(|pair| !pair.is_empty())
            .map(|pair| pair.split_once('=').unwrap_or((pair, "")))
    };
    let named = |key: &str, default: &str| {
        pairs()
            .find(|(k, _)| query_key(k).eq_ignore_ascii_case(key))
            .map_or_else(|| default.to_string(), |(_, v)| percent_decode(v))
    };
    let invalid = |message: String| WmsFault::coded("InvalidDimensionValue", message);
    match family {
        "zarr" => {
            // The `sel=` the caller already sent, as `(dimension, value)`.
            let sent: Vec<(String, String)> = pairs()
                .filter(|(k, _)| query_key(k).eq_ignore_ascii_case("sel"))
                .filter_map(|(_, v)| {
                    percent_decode(v)
                        .split_once('=')
                        .map(|(d, v)| (d.trim().to_string(), v.trim().to_string()))
                })
                .collect();
            for (name, value, key, dim) in [
                ("TIME", &p.time, "time_dim", named("time_dim", "time")),
                (
                    "ELEVATION",
                    &p.elevation,
                    "elevation_dim",
                    named("elevation_dim", "elevation"),
                ),
            ] {
                let Some(value) = value.as_deref().map(str::trim).filter(|v| !v.is_empty()) else {
                    continue;
                };
                if dim.is_empty()
                    || dim.chars().any(|c| {
                        matches!(c, ',' | '=' | '/') || c.is_whitespace() || c.is_control()
                    })
                {
                    return Err(invalid(format!("{key} '{dim}' is not a dimension name")));
                }
                if value.contains(['/', ',']) || value.contains("..") {
                    return Err(invalid(format!(
                        "WMS {name} '{value}' names more than one slice; give a single value"
                    )));
                }
                match sent.iter().find(|(d, _)| *d == dim) {
                    Some((_, given)) if given == value => {}
                    Some((_, given)) => {
                        return Err(invalid(format!(
                            "WMS {name} '{value}' conflicts with sel={dim}={given}"
                        )));
                    }
                    None => query.push_str(&format!(
                        "&sel={}",
                        encode_component(&format!("{dim}={value}"))
                    )),
                }
            }
        }
        "collections" => {
            if let Some(time) = p.time.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
                query.push_str(&format!("&datetime={}", encode_component(time)));
            }
        }
        "searches" if p.time.as_deref().is_some_and(|t| !t.trim().is_empty()) => {
            return Err(invalid("a registered search renders its stored query; TIME is not offered on /searches/{id}/wms".into()));
        }
        _ => {}
    }
    Ok(())
}

/// Percent-encode a query value (`=` and `:` kept, as `sel=dim=value` writes them).
pub(in crate::http) fn encode_component(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for b in value.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b':' | b'=') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Every number (or `null`) under a `values` key at any depth, in order: a mosaic answers per
/// asset (`assets[].values`), a single dataset with one `values` list.
fn flatten_values(value: &serde_json::Value, out: &mut Vec<serde_json::Value>) {
    fn numbers(value: &serde_json::Value, out: &mut Vec<serde_json::Value>) {
        match value {
            serde_json::Value::Array(items) => items.iter().for_each(|v| numbers(v, out)),
            serde_json::Value::Number(_) | serde_json::Value::Null => out.push(value.clone()),
            _ => {}
        }
    }
    match value {
        serde_json::Value::Object(map) => map.iter().for_each(|(k, v)| {
            if k == "values" {
                numbers(v, out)
            } else {
                flatten_values(v, out)
            }
        }),
        serde_json::Value::Array(items) => items.iter().for_each(|v| flatten_values(v, out)),
        _ => {}
    }
}

fn outcome_resp(status: StatusCode, outcome: WmsOutcome) -> Resp {
    match outcome {
        WmsOutcome::ServiceException(xml, ct) => plain_resp(status, Bytes::from(xml), ct),
        WmsOutcome::Payload(data, ct) => plain_resp(status, data, ct),
    }
}

/// A route's error as a service exception report, keeping its status (a missing dataset stays
/// a 404).
fn engine_fault(parts: &Parts, body: &[u8], version: WmsVersion) -> Resp {
    let detail = serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|doc| doc["detail"].as_str().map(str::to_string))
        .unwrap_or_else(|| String::from_utf8_lossy(body).into_owned());
    let mut resp = outcome_resp(parts.status, WmsFault::uncoded(detail).report(version));
    // The router only sees this response, so it must still ask for the route's replay.
    if let Some(retry) = parts.extensions.get::<RetryOnSourceChanged>() {
        resp.extensions_mut().insert(*retry);
    }
    resp
}

/// Answer `GET {uri}` through the router, as if a client had asked it. A plain function with a
/// declared `Send` future, so the router's future need not prove itself `Send` through itself
/// (dispatch -> WMS -> dispatch).
pub(in crate::http) fn internal_get_resp<'a>(
    engine: &'a Arc<TileEngine>,
    uri: &str,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Resp> + Send + 'a>> {
    let req = Request::get(uri).body(Full::new(Bytes::new()));
    Box::pin(async move {
        match req {
            Ok(req) => {
                let Ok(resp) =
                    crate::http::dispatch::handle_request_inner(engine, req, false).await;
                resp
            }
            Err(e) => plain_resp(
                StatusCode::BAD_REQUEST,
                Bytes::from(e.to_string()),
                "text/plain",
            ),
        }
    })
}

/// [`internal_get_resp`], collected: response head and body.
pub(in crate::http) async fn internal_get(engine: &Arc<TileEngine>, uri: &str) -> (Parts, Bytes) {
    let (parts, body) = internal_get_resp(engine, uri).await.into_parts();
    (parts, collect_body(body).await)
}

async fn collect_body(body: RespBody) -> Bytes {
    body.collect()
        .await
        .map(|c| c.to_bytes())
        .unwrap_or_default()
}

#[cfg(test)]
mod bare_dim_tests {
    use super::*;

    #[test]
    fn apply_dimensions_treats_bare_time_dim_same_as_empty_3270() {
        let params = WmsParams {
            time: Some("2024-01-01".into()),
            ..WmsParams::default()
        };
        let mut q_bare = String::new();
        let err_bare = apply_dimensions(&params, "zarr", "TIME=2024-01-01&time_dim", &mut q_bare)
            .expect_err("bare time_dim must fail like empty time_dim=");
        let mut q_empty = String::new();
        let err_empty =
            apply_dimensions(&params, "zarr", "TIME=2024-01-01&time_dim=", &mut q_empty)
                .expect_err("empty time_dim= must fail");
        assert_eq!(err_bare.code, Some("InvalidDimensionValue"));
        assert_eq!(err_bare.code, err_empty.code);
    }
}
