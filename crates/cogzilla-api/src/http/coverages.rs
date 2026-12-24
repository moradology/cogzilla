//! OGC API - Coverages, 2-D: `GET /{cog,zarr}/coverage` with `subset=` / `bbox=` over the
//! route's own `/bbox` render, and `GET /cog/coverage/{domainset,rangetype}` from `/cog/info`.
//! N-D CoverageJSON and multi-slice arrays are not offered.

use std::sync::Arc;

use bytes::Bytes;
use http_body_util::Full;
use hyper::{Response, StatusCode};
use serde_json::{Value, json};

use super::{Resp, RespBody};
use crate::api::ogc_docs::CRS84_URI as CRS84;
use crate::api::representation::{COVERAGES, NPY_ALIAS, Representation, TIFF};
use crate::engine::TileEngine;
use crate::http::parsing::{percent_decode, query_key};
use crate::http::request_helpers::plain_resp;
use crate::http::responses::json_error_resp;
use crate::http::wms::{encode_component, internal_get, internal_get_resp};

/// Answer `GET /{family}/coverage{/rest}`; `accept` is the request's `Accept` header.
pub(super) async fn handle_coverage(
    engine: &Arc<TileEngine>,
    family: &str,
    rest: &[&str],
    raw_query: &str,
    accept: Option<&str>,
) -> Resp {
    match (family, rest) {
        (_, []) => coverage(engine, family, raw_query, accept)
            .await
            .unwrap_or_else(|e| *e),
        ("cog", [part @ ("domainset" | "rangetype")]) => description(engine, part, raw_query)
            .await
            .unwrap_or_else(|e| *e),
        _ => json_error_resp(StatusCode::NOT_FOUND, "Not Found"),
    }
}

fn not_acceptable(msg: impl AsRef<str>) -> Box<Resp> {
    let mut resp = json_error_resp(StatusCode::NOT_ACCEPTABLE, msg.as_ref());
    super::finalize::append_vary_accept(resp.headers_mut());
    Box::new(resp)
}

/// RFC 9110 §12.5.1. Resolve the most specific range for each offered
/// representation before comparing quality, client order and server order.
fn negotiate_coverage_accept(accept: &str) -> Result<Representation, Box<Resp>> {
    if accept.trim().is_empty() {
        return Ok(TIFF);
    }
    let mut best = [None; COVERAGES.len()];
    for (index, item) in accept.split(',').enumerate() {
        let mut parts = item.split(';');
        let range = parts.next().unwrap_or_default().trim();
        let mut quality = 1.0f32;
        let mut geotiff = false;
        let valid = parts.all(|param| {
            let param = param.trim();
            if param.is_empty() {
                return true;
            }
            let Some((key, value)) = param.split_once('=') else {
                return false;
            };
            if key.trim().eq_ignore_ascii_case("q") {
                quality = value.trim().parse().unwrap_or(f32::NAN);
                return (0.0..=1.0).contains(&quality);
            }
            geotiff = key.trim().eq_ignore_ascii_case("application")
                && value
                    .trim()
                    .trim_matches('"')
                    .eq_ignore_ascii_case("geotiff");
            geotiff
        });
        if !valid {
            continue;
        }
        for (offer, slot) in COVERAGES.iter().zip(&mut best) {
            let media = offer.media_type.split(';').next().unwrap_or_default();
            let specificity = if range.eq_ignore_ascii_case(media) && geotiff && *offer == TIFF {
                3
            } else if geotiff {
                continue;
            } else if range.eq_ignore_ascii_case(media) {
                2
            } else if range == "*/*" {
                0
            } else if range.strip_suffix("/*").is_some_and(|ty| {
                ty.eq_ignore_ascii_case(media.split('/').next().unwrap_or_default())
            }) {
                1
            } else {
                continue;
            };
            let score = (specificity, quality, std::cmp::Reverse(index));
            if slot.is_none_or(|old| score > old) {
                *slot = Some(score);
            }
        }
    }
    let mut winner = None;
    for (offer, score) in COVERAGES.into_iter().zip(best) {
        let Some((specificity, q, position)) = score else {
            continue;
        };
        let rank = (q, specificity, position);
        if q > 0.0 && winner.is_none_or(|(_, old)| rank > old) {
            winner = Some((offer, rank));
        }
    }
    winner.map(|(offer, _)| offer).ok_or_else(|| {
        let types = COVERAGES.map(|offer| offer.media_type).join(", ");
        not_acceptable(format!(
            "no acceptable coverage representation (supported: {types})"
        ))
    })
}

fn bad(msg: impl AsRef<str>) -> Box<Resp> {
    Box::new(json_error_resp(StatusCode::BAD_REQUEST, msg.as_ref()))
}

/// The byte offsets of `sep` in `s` that fall outside `"..."` and `'...'` quotes.
fn unquoted(s: &str, sep: char) -> Vec<usize> {
    let mut quote = None;
    let mut at = Vec::new();
    for (i, c) in s.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if c == sep => at.push(i),
            None => {}
        }
    }
    at
}

/// `s` split at `sep` outside quotes.
fn split_unquoted(s: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    for i in unquoted(s, sep) {
        parts.push(&s[start..i]);
        start = i + sep.len_utf8();
    }
    parts.push(&s[start..]);
    parts
}

/// Each axis of `subset=`: its name and a value or `low:high` interval, quotes removed. `:` and
/// `,` inside quotes are part of the value (`time("2024-01-01T12:30:00Z")`).
fn parse_subset(raw: &str) -> Result<Vec<(String, Vec<String>)>, Box<Resp>> {
    let mut axes = Vec::new();
    let mut rest = raw.trim();
    while !rest.is_empty() {
        let open = rest
            .find('(')
            .ok_or_else(|| bad(format!("invalid subset '{raw}' (expected axis(low:high))")))?;
        let close = unquoted(rest, ')')
            .into_iter()
            .find(|c| *c > open)
            .ok_or_else(|| bad(format!("invalid subset '{raw}'")))?;
        let name = rest[..open].trim().to_string();
        let values = split_unquoted(&rest[open + 1..close], ':')
            .into_iter()
            .map(|v| v.trim().trim_matches(['"', '\'']).to_string())
            .collect::<Vec<_>>();
        if name.is_empty() || values.len() > 2 || values.iter().any(String::is_empty) {
            return Err(bad(format!(
                "invalid subset '{raw}' (expected axis(low:high) or axis(value))"
            )));
        }
        axes.push((name, values));
        rest = rest[close + 1..].trim_start();
        if let Some(next) = rest.strip_prefix(',') {
            rest = next.trim_start();
        } else if !rest.is_empty() {
            return Err(bad(format!(
                "invalid subset '{raw}' (axes are separated by ',')"
            )));
        }
    }
    Ok(axes)
}

async fn coverage(
    engine: &Arc<TileEngine>,
    family: &str,
    raw_query: &str,
    accept: Option<&str>,
) -> Result<Resp, Box<Resp>> {
    let (mut x, mut y, mut format, mut subset_crs) = (
        None::<[f64; 2]>,
        None::<[f64; 2]>,
        None::<String>,
        None::<String>,
    );
    let mut bbox_crs = None;
    let mut bbox = None;
    let mut native_axes = false;
    let mut explicit_crs = false;
    let mut explicit_size = false;
    let mut passed: Vec<String> = Vec::new();
    for pair in raw_query.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let v = percent_decode(v);
        match query_key(k).to_ascii_lowercase().as_str() {
            "f" => format = Some(v),
            "subset-crs" => subset_crs = Some(v),
            "bbox-crs" => bbox_crs = Some(v),
            "bbox" => {
                let n = v
                    .split(',')
                    .map(|s| s.trim().parse::<f64>().ok().filter(|f| f.is_finite()))
                    .collect::<Option<Vec<_>>>();
                let Some([x0, y0, x1, y1]) =
                    n.as_deref().and_then(|n| <[f64; 4]>::try_from(n).ok())
                else {
                    return Err(bad(format!(
                        "invalid bbox '{v}' (expected four numbers minx,miny,maxx,maxy)"
                    )));
                };
                bbox = Some(([x0, x1], [y0, y1]));
            }
            "subset" => {
                for (axis, values) in parse_subset(&v)? {
                    let range = || -> Result<[f64; 2], Box<Resp>> {
                        let n: Vec<f64> = values.iter().filter_map(|s| s.parse().ok()).collect();
                        match n[..] {
                            [lo, hi] if lo.is_finite() && hi.is_finite() && lo < hi => Ok([lo, hi]),
                            _ => Err(bad(format!(
                                "subset {axis} needs a numeric low:high interval"
                            ))),
                        }
                    };
                    let name = axis.to_ascii_lowercase();
                    native_axes |= matches!(name.as_str(), "e" | "n");
                    match name.as_str() {
                        "x" | "lon" | "long" | "longitude" | "e" => x = Some(range()?),
                        "y" | "lat" | "latitude" | "n" => y = Some(range()?),
                        _ if family == "zarr" => {
                            // A non-spatial Zarr axis selects one slice through `sel=`.
                            let [value] = &values[..] else {
                                return Err(bad(format!(
                                    "subset {axis} must name one slice (multi-slice coverages are not offered)"
                                )));
                            };
                            let dim = if axis.eq_ignore_ascii_case("t") {
                                "time"
                            } else {
                                axis.as_str()
                            };
                            passed.push(format!(
                                "sel={}",
                                encode_component(&format!("{dim}={value}"))
                            ));
                        }
                        _ => {
                            return Err(bad(format!(
                                "unknown subset axis '{axis}' (use x/Lon and y/Lat)"
                            )));
                        }
                    }
                }
            }
            key => {
                explicit_crs |= matches!(key, "crs" | "coord_crs" | "dst_crs");
                explicit_size |= matches!(key, "width" | "height" | "max_size");
                passed.push(pair.to_string());
            }
        }
    }
    let accept_selects = format.is_none();
    let offer = if let Some(f) = format.as_deref() {
        let fmt = f.trim().to_ascii_lowercase();
        match fmt.as_str() {
            "tiff" | "geotiff" | "image/tiff" => TIFF,
            _ => COVERAGES
                .into_iter()
                .find(|r| r.ext == fmt || r.media_type == fmt)
                .ok_or_else(|| {
                    bad(format!(
                        "unsupported coverage format '{f}' (use tif, png or npy)"
                    ))
                })?,
        }
    } else {
        negotiate_coverage_accept(accept.unwrap_or_default())?
    };
    let ext = offer.ext;
    // Grid metadata must not inherit render-only parameters like width or dst_crs.
    let metadata = passed
        .iter()
        .filter(|pair| {
            let key = query_key(pair.split('=').next().unwrap_or_default());
            matches!(
                key.as_ref(),
                "url"
                    | "variable"
                    | "variables"
                    | "group"
                    | "snapshot"
                    | "branch"
                    | "tag"
                    | "sel"
                    | "decode_times"
                    | "rpc"
                    | "rpc_height"
                    | "rpc_height_offset"
                    | "dem_url"
            )
        })
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join("&");
    let full_native = bbox.is_none() && x.is_none() && y.is_none() && !explicit_crs;
    let infer_size = family == "zarr" && !explicit_size && !explicit_crs;
    let need_native = bbox.is_none() && (native_axes || full_native) && subset_crs.is_none();
    let info = if infer_size || need_native {
        fetch_json(engine, &format!("/{family}/info?{metadata}")).await?
    } else {
        Value::Null
    };
    let passed = passed.join("&");
    let crs = if let Some((bx, by)) = bbox {
        if x.is_some() || y.is_some() {
            return Err(bad("bbox and spatial subset cannot be combined"));
        }
        (x, y) = (Some(bx), Some(by));
        bbox_crs
    } else if need_native {
        let native = info["crs"].as_str();
        if !full_native {
            Some(
                native
                    .ok_or_else(|| bad("native subset requires a dataset CRS"))?
                    .to_owned(),
            )
        } else if let Some(native) =
            native.filter(|crs| super::parse_coord_crs_with_epsg(crs).is_ok())
        {
            // Use the same envelope as domainset. A WGS84 round trip enlarges
            // projected bounds even when the destination CRS is the source CRS.
            if let Ok([w, s, e, n]) = serde_json::from_value::<[f64; 4]>(info["bounds"].clone()) {
                (x, y) = (Some([w, e]), Some([s, n]));
            }
            Some(native.to_owned())
        } else {
            // Leave both axes unset so /bounds supplies the WGS84 envelope.
            None
        }
    } else {
        subset_crs
    };
    let mut query = passed;
    if let Some(c) = &crs {
        query.push_str(&format!("&coord_crs={}", encode_component(c.trim())));
    }
    // An omitted axis spans the grid. For Zarr we also need its envelope
    // to derive the pixel spacing, since /zarr/bbox defaults to 256 square.
    let (x, y) = if let (Some(x), Some(y)) = (x, y)
        && !infer_size
    {
        (x, y)
    } else {
        let epsg = |s: &str| {
            super::parse_coord_crs_with_epsg(s.trim())
                .ok()
                .map(|(_, code)| code)
        };
        let native = info["crs"].as_str().and_then(epsg);
        let requested = epsg(crs.as_deref().unwrap_or("EPSG:4326"));
        let bounds = if infer_size
            && native.is_some()
            && native == requested
            && let Ok(bounds) = serde_json::from_value::<[f64; 4]>(info["bounds"].clone())
        {
            Some(bounds)
        } else {
            // For a different CRS (including CF fallback), compare extents
            // in the same units as the request.
            let bounds_query = match &crs {
                Some(c) => format!("{metadata}&crs={}", encode_component(c.trim())),
                None => metadata,
            };
            match bounds_of(engine, family, &bounds_query).await {
                Ok(b) => Some(b),
                Err(_) if x.is_some() && y.is_some() => None,
                Err(e) => return Err(e),
            }
        };
        let (xr, yr) = if let Some([west, south, east, north]) = bounds {
            let xr = x.unwrap_or([west, east]);
            let yr = y.unwrap_or([south, north]);
            if infer_size
                && let (Some(w), Some(h)) = (info["width"].as_u64(), info["height"].as_u64())
            {
                // A geographic window or envelope with min > max crosses the antimeridian,
                // as /zarr/bbox reads it.
                let geographic =
                    super::parse_coord_crs_with_epsg(crs.as_deref().unwrap_or("EPSG:4326").trim())
                        .is_ok_and(|(model, _)| model.is_geographic());
                let x_span = |[lo, hi]: [f64; 2]| {
                    if geographic && lo > hi {
                        hi + 360. - lo
                    } else {
                        (hi - lo).abs()
                    }
                };
                let y_span = |[lo, hi]: [f64; 2]| (hi - lo).abs();
                if let Some((width, height)) = native_size(
                    (x_span(xr), y_span(yr)),
                    (x_span([west, east]), y_span([south, north])),
                    (w, h),
                ) {
                    query.push_str(&format!("&width={width}&height={height}"));
                }
            }
            (xr, yr)
        } else {
            (x.unwrap_or([0., 0.]), y.unwrap_or([0., 0.]))
        };
        (xr, yr)
    };
    let mut resp = internal_get_resp(
        engine,
        &format!(
            "/{family}/bbox/{},{},{},{}.{ext}?{query}",
            x[0], y[0], x[1], y[1]
        ),
    )
    .await;
    // Preserve the TiTiler .npy default, but echo the explicitly negotiated alias.
    if resp.status().is_success() && offer.media_type == NPY_ALIAS {
        resp.headers_mut().insert(
            hyper::header::CONTENT_TYPE,
            hyper::header::HeaderValue::from_static(offer.media_type),
        );
    }
    if accept_selects {
        // Without `f=`, `Accept` chose the representation: shared caches must key on it.
        super::finalize::append_vary_accept(resp.headers_mut());
    }
    Ok(resp)
}

/// Output size of a `window` read at the native spacing of a `pixels` grid covering `extent`
/// (all `(x, y)`), with the long side capped at 4096 as on `/cog/coverage`. The window may
/// reach past the grid, so `pixels` sets the spacing and never limits the size. `None` when
/// the grid or window has no usable size.
fn native_size(window: (f64, f64), extent: (f64, f64), pixels: (u64, u64)) -> Option<(u32, u32)> {
    let side = |window: f64, extent: f64, pixels: u64| {
        let side = window / (extent / pixels as f64);
        (side.is_finite() && side > 0.).then_some(side)
    };
    let width = side(window.0, extent.0, pixels.0)?;
    let height = side(window.1, extent.1, pixels.1)?;
    // Shrink both together before the integer casts saturate and lose the aspect ratio.
    let shrink = (f64::from(u32::MAX) / width.max(height)).min(1.);
    let round = |side: f64| (side * shrink).round_ties_even().max(1.) as u32;
    Some(cogzilla_tiler::plan::dims::max_size_dims(
        round(width),
        round(height),
        4096,
    ))
}

async fn bounds_of(
    engine: &Arc<TileEngine>,
    family: &str,
    query: &str,
) -> Result<[f64; 4], Box<Resp>> {
    let doc = fetch_json(engine, &format!("/{family}/bounds?{query}")).await?;
    serde_json::from_value(doc["bounds"].clone()).map_err(|_| bad("the dataset has no bounds"))
}

/// The JSON a route answers `uri` with, or its error response.
async fn fetch_json(engine: &Arc<TileEngine>, uri: &str) -> Result<Value, Box<Resp>> {
    let (parts, body) = internal_get(engine, uri).await;
    if !parts.status.is_success() {
        return Err(Box::new(Response::from_parts(
            parts,
            RespBody::Full(Full::new(body)),
        )));
    }
    Ok(serde_json::from_slice(&body).unwrap_or_default())
}

/// `domainset` (the raster's own grid) or `rangetype` (one field per band) of a COG.
async fn description(
    engine: &Arc<TileEngine>,
    part: &str,
    raw_query: &str,
) -> Result<Resp, Box<Resp>> {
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
        // The grid is the source raster's: its own CRS and extent, one cell per pixel. A
        // rotated or GCP-placed raster is reported by its envelope in that CRS.
        let native = serde_json::from_value::<[f64; 4]>(info["bounds"].clone())
            .ok()
            .zip(info["crs"].as_str().map(str::to_string));
        let ([w, s, e, n], srs) = match native {
            Some(native) => native,
            None => (
                bounds_of(engine, "cog", raw_query).await?,
                CRS84.to_string(),
            ),
        };
        let geographic = srs == CRS84
            || super::parse_coord_crs_with_epsg(&srs).is_ok_and(|(model, _)| model.is_geographic());
        let (labels, uom) = if geographic {
            (["Lon", "Lat"], "deg")
        } else {
            (["E", "N"], "m")
        };
        let (width, height) = (
            info["width"].as_f64().unwrap_or(1.0),
            info["height"].as_f64().unwrap_or(1.0),
        );
        let axis = |label: &str, lo: f64, hi: f64, res: f64| json!({ "type": "RegularAxis", "axisLabel": label, "lowerBound": lo, "upperBound": hi, "uomLabel": uom, "resolution": res });
        let index = |label: &str, size: f64| json!({ "type": "IndexAxis", "axisLabel": label, "lowerBound": 0, "upperBound": size - 1.0 });
        json!({
            "type": "DomainSet",
            "generalGrid": {
                "type": "GeneralGridCoverage",
                "srsName": srs,
                "axisLabels": labels,
                "axis": [axis(labels[0], w, e, (e - w) / width), axis(labels[1], s, n, -(n - s) / height)],
                "gridLimits": {
                    "type": "GridLimits",
                    "srsName": "http://www.opengis.net/def/crs/OGC/0/Index2D",
                    "axisLabels": ["i", "j"],
                    "axis": [index("i", width), index("j", height)],
                },
            },
        })
    };
    Ok(plain_resp(
        StatusCode::OK,
        Bytes::from(doc.to_string()),
        "application/json",
    ))
}

#[cfg(test)]
mod tests {
    use super::{native_size, negotiate_coverage_accept, parse_subset};

    #[test]
    fn native_size_is_bounded_by_the_render_limit_not_the_store_3312() {
        let store = |window| native_size(window, (80., 64.), (80, 64));
        // Inside, past one edge, and around the store.
        assert_eq!(store((40., 32.)), Some((40, 32)));
        assert_eq!(store((119., 64.)), Some((119, 64)));
        assert_eq!(store((791., 631.)), Some((791, 631)));
        // The long side stops at 4096 on either axis.
        assert_eq!(store((8192., 4096.)), Some((4096, 2048)));
        assert_eq!(store((1000., 10_000.)), Some((410, 4096)));
        // A full read of a store larger than the limit.
        assert_eq!(
            native_size((10., 5.), (10., 5.), (10_000, 5000)),
            Some((4096, 2048))
        );
        // Sides past u32::MAX keep their ratio instead of both saturating.
        assert_eq!(store((8e12, 2e12)), Some((4096, 1024)));
        assert_eq!(store((1e-9, 64.)), Some((1, 64)));
        for none in [
            store((0., 64.)),
            store((f64::INFINITY, 64.)),
            native_size((1., 1.), (0., 64.), (80, 64)),
            native_size((1., 1.), (80., 64.), (0, 64)),
        ] {
            assert_eq!(none, None);
        }
    }

    #[test]
    fn subset_keeps_colons_and_commas_inside_quotes() {
        let axes = parse_subset(r#"time("2024-01-01T12:30:00Z"),Lon(-1:2),band('a,b')"#).unwrap();
        assert_eq!(
            axes[0],
            ("time".into(), vec!["2024-01-01T12:30:00Z".to_string()])
        );
        assert_eq!(
            axes[1],
            ("Lon".into(), vec!["-1".to_string(), "2".to_string()])
        );
        assert_eq!(axes[2], ("band".into(), vec!["a,b".to_string()]));
        assert_eq!(
            parse_subset(r#"t("2024-01-01T00:00:00Z":"2024-02-01T00:00:00Z")"#).unwrap()[0]
                .1
                .len(),
            2
        );
    }

    #[test]
    fn coverage_accept_negotiation_follows_rfc9110() {
        assert_eq!(negotiate_coverage_accept("").unwrap().ext, "tif");
        assert_eq!(negotiate_coverage_accept("*/*").unwrap().ext, "tif");
        assert_eq!(negotiate_coverage_accept("image/*").unwrap().ext, "tif");
        assert_eq!(negotiate_coverage_accept("image/png").unwrap().ext, "png");
        assert_eq!(
            negotiate_coverage_accept("application/x-npy").unwrap().ext,
            "npy"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff; application=geotiff")
                .unwrap()
                .ext,
            "tif"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff;q=0, image/png")
                .unwrap()
                .ext,
            "png"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff;q=0, image/*")
                .unwrap()
                .ext,
            "png"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff;q=0, image/png;q=0, */*")
                .unwrap()
                .ext,
            "npy"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff;q=0.5, image/png;q=0.8")
                .unwrap()
                .ext,
            "png"
        );
        assert_eq!(
            negotiate_coverage_accept("image/png, image/tiff")
                .unwrap()
                .ext,
            "png"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff; application=geotiff; q=0, image/png")
                .unwrap()
                .ext,
            "png"
        );
        assert_eq!(
            negotiate_coverage_accept("image/apng")
                .unwrap_err()
                .status(),
            hyper::StatusCode::NOT_ACCEPTABLE
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff;q=0, image/png;q=0, application/x-npy;q=0")
                .unwrap_err()
                .status(),
            hyper::StatusCode::NOT_ACCEPTABLE
        );
        assert_eq!(
            negotiate_coverage_accept("*/*;q=0").unwrap_err().status(),
            hyper::StatusCode::NOT_ACCEPTABLE
        );
    }
}
