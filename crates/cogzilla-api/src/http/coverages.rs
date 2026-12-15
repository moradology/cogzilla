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
    resp.headers_mut().append(
        hyper::header::VARY,
        hyper::header::HeaderValue::from_static("Accept"),
    );
    Box::new(resp)
}

/// Negotiate a coverage representation (`"tif"`, `"png"`, or `"npy"`) from an RFC 9110 §12.5.1
/// `Accept` header.
///
/// Matches exact media types/subtypes (`image/tiff`, `image/tiff; application=geotiff`,
/// `image/png`, `application/x-npy`), type wildcards (`image/*`, `application/*`), and `*/*`.
/// Applies RFC 9110 specificity (exact+param > exact > `type/*` > `*/*`) so explicit `q=0`
/// exclusions override broader wildcards, and never uses substring matching.
///
/// Returns `Ok(ext)` when at least one offered representation has `q > 0` (or when `Accept` is
/// empty/blank, defaulting to `"tif"`), and `Err(406)` when `Accept` excludes all offered formats.
fn negotiate_coverage_accept(accept: &str) -> Result<&'static str, Box<Resp>> {
    if accept.trim().is_empty() {
        return Ok("tif");
    }

    // Track best (q, earliest_pos) at each specificity tier:
    //   geotiff_param: image/tiff; application=geotiff (spec 3)
    //   exact:         image/tiff, image/png, application/x-npy (spec 2)
    //   type wild:     image/*, application/* (spec 1)
    //   any wild:      */* (spec 0)
    let mut best_geotiff: Option<(f32, usize)> = None;
    let mut best_tiff: Option<(f32, usize)> = None;
    let mut best_png: Option<(f32, usize)> = None;
    let mut best_npy: Option<(f32, usize)> = None;
    let mut best_img_wild: Option<(f32, usize)> = None;
    let mut best_app_wild: Option<(f32, usize)> = None;
    let mut best_any_wild: Option<(f32, usize)> = None;

    let record = |slot: &mut Option<(f32, usize)>, q: f32, idx: usize| {
        if slot.is_none_or(|(prev_q, _)| q > prev_q) {
            *slot = Some((q, idx));
        }
    };

    for (idx, raw_item) in accept.split(',').enumerate() {
        let item = raw_item.trim();
        if item.is_empty() {
            continue;
        }
        let mut parts = item.split(';');
        let media = parts.next().unwrap_or("").trim();
        let Some((ty, sub)) = media.split_once('/') else {
            continue;
        };
        let ty = ty.trim();
        let sub = sub.trim();
        if ty.is_empty() || sub.is_empty() || sub.contains('/') || (ty == "*" && sub != "*") {
            continue;
        }

        let mut q = 1.0f32;
        let mut seen_q = false;
        let mut valid_q = true;
        let mut geotiff_param = false;
        let mut other_media_param = false;

        for raw_param in parts {
            let p = raw_param.trim();
            if p.is_empty() {
                continue;
            }
            let Some((k, v)) = p.split_once('=') else {
                if !seen_q {
                    other_media_param = true;
                }
                continue;
            };
            let k = k.trim();
            let v = v.trim();
            if !seen_q && k.eq_ignore_ascii_case("q") {
                seen_q = true;
                match v.parse::<f32>() {
                    Ok(parsed) if parsed.is_finite() && (0.0..=1.0).contains(&parsed) => q = parsed,
                    _ => {
                        valid_q = false;
                        break;
                    }
                }
            } else if !seen_q {
                let unquoted_v = v.trim_matches('"');
                if ty.eq_ignore_ascii_case("image")
                    && sub.eq_ignore_ascii_case("tiff")
                    && k.eq_ignore_ascii_case("application")
                    && unquoted_v.eq_ignore_ascii_case("geotiff")
                {
                    geotiff_param = true;
                } else {
                    other_media_param = true;
                }
            }
        }

        if !valid_q || other_media_param {
            continue;
        }

        if ty.eq_ignore_ascii_case("image") && sub.eq_ignore_ascii_case("tiff") {
            if geotiff_param {
                record(&mut best_geotiff, q, idx);
            } else {
                record(&mut best_tiff, q, idx);
            }
        } else if ty.eq_ignore_ascii_case("image") && sub.eq_ignore_ascii_case("png") {
            record(&mut best_png, q, idx);
        } else if ty.eq_ignore_ascii_case("application") && sub.eq_ignore_ascii_case("x-npy") {
            record(&mut best_npy, q, idx);
        } else if ty.eq_ignore_ascii_case("image") && sub == "*" {
            record(&mut best_img_wild, q, idx);
        } else if ty.eq_ignore_ascii_case("application") && sub == "*" {
            record(&mut best_app_wild, q, idx);
        } else if ty == "*" && sub == "*" {
            record(&mut best_any_wild, q, idx);
        }
    }

    // Effective (q, specificity, client_pos) from the most-specific matching media range.
    let eff = |tiers: &[(Option<(f32, usize)>, u8)]| -> Option<(f32, u8, usize)> {
        for &(slot, spec) in tiers {
            if let Some((q, pos)) = slot {
                return (q > 0.0).then_some((q, spec, pos));
            }
        }
        None
    };

    // Server preference order on exact ties: tif > png > npy.
    let candidates = [
        (
            "tif",
            eff(&[
                (best_geotiff, 3),
                (best_tiff, 2),
                (best_img_wild, 1),
                (best_any_wild, 0),
            ]),
        ),
        (
            "png",
            eff(&[(best_png, 2), (best_img_wild, 1), (best_any_wild, 0)]),
        ),
        (
            "npy",
            eff(&[(best_npy, 2), (best_app_wild, 1), (best_any_wild, 0)]),
        ),
    ];

    let mut winner: Option<(&'static str, (f32, u8, usize))> = None;
    for (ext, score) in candidates {
        let Some((q, spec, pos)) = score else {
            continue;
        };
        let better = match winner {
            None => true,
            Some((_, (wq, wspec, wpos))) => {
                q > wq || (q == wq && (spec > wspec || (spec == wspec && pos < wpos)))
            }
        };
        if better {
            winner = Some((ext, (q, spec, pos)));
        }
    }

    winner.map(|(ext, _)| ext).ok_or_else(|| {
        not_acceptable(
            "no acceptable coverage representation (supported: image/tiff, image/png, application/x-npy)",
        )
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
    let (mut x, mut y, mut format, mut crs) = (
        None::<[f64; 2]>,
        None::<[f64; 2]>,
        None::<String>,
        None::<String>,
    );
    let mut passed: Vec<String> = Vec::new();
    for pair in raw_query.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let v = percent_decode(v);
        match query_key(k).to_ascii_lowercase().as_str() {
            "f" => format = Some(v),
            "subset-crs" | "bbox-crs" => crs = Some(v),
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
                (x, y) = (Some([x0, x1]), Some([y0, y1]));
            }
            "subset" => {
                for (axis, values) in parse_subset(&v)? {
                    let range = || -> Result<[f64; 2], Box<Resp>> {
                        let n: Vec<f64> = values.iter().filter_map(|s| s.parse().ok()).collect();
                        match n[..] {
                            [lo, hi] if lo < hi => Ok([lo, hi]),
                            _ => Err(bad(format!(
                                "subset {axis} needs a numeric low:high interval"
                            ))),
                        }
                    };
                    match axis.to_ascii_lowercase().as_str() {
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
            _ => passed.push(pair.to_string()),
        }
    }
    let accept_selects = format.is_none();
    let ext = if let Some(f) = format.as_deref() {
        match f.trim().to_ascii_lowercase().as_str() {
            "tif" | "tiff" | "geotiff" | "image/tiff" | "image/tiff; application=geotiff" => "tif",
            "png" | "image/png" => "png",
            "npy" | "application/x-npy" => "npy",
            other => {
                return Err(bad(format!(
                    "unsupported coverage format '{other}' (use tif, png or npy)"
                )));
            }
        }
    } else if let Some(a) = accept {
        negotiate_coverage_accept(a)?
    } else {
        "tif"
    };
    let passed = passed.join("&");
    let crs = crs.map(|c| encode_component(c.trim()));
    let query = match &crs {
        Some(crs) => format!("{passed}&coord_crs={crs}"),
        None => passed.clone(),
    };
    // An axis not subset spans the coverage, in the CRS the other axis was given in.
    let (x, y) = match (x, y) {
        (Some(x), Some(y)) => (x, y),
        _ => {
            // Only dataset selection and georeferencing affect the missing axis.
            // Sizing, styling and dst_crs belong to the final /bbox request.
            let mut bounds_query = passed
                .split('&')
                .filter(|pair| {
                    let key = pair.split_once('=').map_or(*pair, |(k, _)| k);
                    matches!(
                        query_key(key).as_ref(),
                        "url"
                            | "variable"
                            | "variables"
                            | "group"
                            | "sel"
                            | "snapshot"
                            | "branch"
                            | "tag"
                            | "decode_times"
                            | "rpc"
                            | "rpc_height"
                            | "rpc_height_offset"
                            | "dem_url"
                    )
                })
                .collect::<Vec<_>>()
                .join("&");
            if let Some(crs) = &crs {
                bounds_query.push_str(&format!("&crs={crs}"));
            }
            let bounds = bounds_of(engine, family, &bounds_query).await?;
            (
                x.unwrap_or([bounds[0], bounds[2]]),
                y.unwrap_or([bounds[1], bounds[3]]),
            )
        }
    };
    let mut resp = internal_get_resp(
        engine,
        &format!(
            "/{family}/bbox/{},{},{},{}.{ext}?{query}",
            x[0], y[0], x[1], y[1]
        ),
    )
    .await;
    if accept_selects {
        // Without `f=`, `Accept` chose the representation: shared caches must key on it.
        resp.headers_mut().append(
            hyper::header::VARY,
            hyper::header::HeaderValue::from_static("Accept"),
        );
    }
    Ok(resp)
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
    let (status, body) = internal_get(engine, uri).await;
    if !status.is_success() {
        return Err(Box::new(plain_resp(status, body, "application/json")));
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
        let geographic = srs == CRS84 || srs.ends_with("/EPSG/0/4326");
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
    use super::{negotiate_coverage_accept, parse_subset};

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
        assert_eq!(negotiate_coverage_accept("").unwrap(), "tif");
        assert_eq!(negotiate_coverage_accept("*/*").unwrap(), "tif");
        assert_eq!(negotiate_coverage_accept("image/*").unwrap(), "tif");
        assert_eq!(negotiate_coverage_accept("image/png").unwrap(), "png");
        assert_eq!(
            negotiate_coverage_accept("application/x-npy").unwrap(),
            "npy"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff; application=geotiff").unwrap(),
            "tif"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff;q=0, image/png").unwrap(),
            "png"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff;q=0, image/*").unwrap(),
            "png"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff;q=0, image/png;q=0, */*").unwrap(),
            "npy"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff;q=0.5, image/png;q=0.8").unwrap(),
            "png"
        );
        assert_eq!(
            negotiate_coverage_accept("image/png, image/tiff").unwrap(),
            "png"
        );
        assert_eq!(
            negotiate_coverage_accept("image/tiff; application=geotiff; q=0, image/png").unwrap(),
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
