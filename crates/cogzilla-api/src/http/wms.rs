//! OGC WMS 1.1.1 / 1.3.0 (`GET /cog/wms`) `GetCapabilities` and `GetMap` handler.

use bytes::Bytes;
use hyper::StatusCode;

use crate::engine::{EngineError, TileEngine};
use cogzilla_tiler::bbox::render_crs_bbox_style_with_ortho;

use super::{Resp, parse_coord_crs_with_epsg, query_key};
use crate::http::geo::cog_native_epsg_and_bounds;
use crate::http::array_resolve::{finalize_image_output, geotiff_stage_options};
use crate::http::band_request::{apply_unscale_cogs, resolve_resample};
use crate::http::format::{data_band_count, geotiff_render_format, widest_sample_type};
use crate::http::parsing::{parse_bbox4, percent_decode, resolve_input_bbox};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{open_query_urls, plain_resp, resolve_custom_lut};
use crate::http::query::parse_bool_encoded as parse_bool_param;
use crate::http::responses::{attach_geo_headers, to_http_response};

pub(super) use crate::api::wms::{
    WmsNativeCrs, WmsVersion, build_wms_capabilities, build_wms_service_exception,
    negotiate_wms_version, parse_wms_format, validate_wms_layers,
};

enum WmsOutcome {
    Payload(Bytes, &'static str),
    ServiceException(String, &'static str),
}

/// A request that is invalid by the WMS standard, which the server answers with a service
/// exception report (WMS 1.3.0 §6.11, WMS 1.1.1 §6.7). `code` is one of the codes those
/// standards define, or `None` where they define none.
struct WmsFault {
    code: Option<&'static str>,
    message: String,
}

impl WmsFault {
    fn uncoded(message: impl Into<String>) -> Self {
        Self { code: None, message: message.into() }
    }

    fn report(&self, version: WmsVersion) -> WmsOutcome {
        let (xml, ct) = build_wms_service_exception(self.code, &self.message, version);
        WmsOutcome::ServiceException(xml, ct)
    }
}

/// Handle OGC WMS 1.1.1 / 1.3.0 (`GET /cog/wms`) `GetCapabilities` and `GetMap` requests.
pub(super) async fn handle_cog_wms(
    engine: &TileEngine,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    if_none_match: Option<&str>,
) -> Resp {
    let mut geo_meta: Option<([f64; 4], Option<u16>, bool)> = None;
    let res = match handle_cog_wms_inner(engine, host, raw_query, pq, &mut geo_meta).await {
        Ok(WmsOutcome::Payload(data, ct)) => Ok((data, ct)),
        Ok(WmsOutcome::ServiceException(xml, ct)) => {
            return plain_resp(StatusCode::BAD_REQUEST, Bytes::from(xml), ct);
        }
        Err(e) => Err(e),
    };
    let mut resp = to_http_response(engine, res, if_none_match);
    if let Some((bbox, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
    }
    resp
}

async fn handle_cog_wms_inner(
    engine: &TileEngine,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<WmsOutcome, EngineError> {
    let mut wms_request: Option<String> = None;
    let mut wms_version: Option<String> = None;
    let mut wms_wmtver: Option<String> = None;
    let mut wms_layers_raw: Option<String> = None;
    let mut wms_srs: Option<String> = None;
    let mut wms_crs_raw: Option<String> = None;
    let mut wms_bbox_raw: Option<String> = None;
    let mut wms_width_raw: Option<String> = None;
    let mut wms_height_raw: Option<String> = None;
    let mut wms_format_raw: Option<String> = None;
    let mut wms_transparent: Option<bool> = None;
    for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        match query_key(k).to_ascii_lowercase().as_str() {
            "request" => wms_request = Some(percent_decode(v).trim().to_ascii_lowercase()),
            "version" => wms_version = Some(percent_decode(v).trim().to_string()),
            "wmtver" => wms_wmtver = Some(percent_decode(v).trim().to_string()),
            "layers" => wms_layers_raw = Some(percent_decode(v)),
            "srs" => wms_srs = Some(percent_decode(v)),
            "crs" => wms_crs_raw = Some(percent_decode(v)),
            "bbox" => wms_bbox_raw = Some(percent_decode(v)),
            "width" => wms_width_raw = Some(percent_decode(v)),
            "height" => wms_height_raw = Some(percent_decode(v)),
            "format" | "f" => wms_format_raw = Some(percent_decode(v)),
            "transparent" => {
                let dec = percent_decode(v);
                match parse_bool_param(dec.trim()) {
                    Some(b) => wms_transparent = Some(b),
                    None => {
                        return Err(EngineError::BadRequest(format!(
                            "invalid WMS TRANSPARENT '{dec}' (expected TRUE or FALSE)"
                        )));
                    }
                }
            }
            _ => {}
        }
    }

    // WMS 1.1.1 §7.1.3.1: WMS 1.0.0 named the parameter WMTVER, a later server accepts either
    // form, and VERSION takes precedence when both are given.
    let wms_version = wms_version.or(wms_wmtver);
    match wms_request.as_deref() {
        Some("getcapabilities") => {
            let version = negotiate_wms_version(wms_version.as_deref())?;
            let cogs = open_query_urls(engine, &pq.urls, None).await?;
            let crs = engine.get_or_build_crs(&cogs[0])?;
            let full = cogs[0].index.full_res();
            let bounds = crs.wgs84_bounds(
                &full.pixel_to_crs,
                full.gcp_poly.as_deref(),
                full.width,
                full.height,
            );
            // The dataset's own CRS is listed only when GetMap accepts it and the dataset has
            // an extent in it to state.
            let (native_epsg, native_bounds) = cog_native_epsg_and_bounds(&cogs[0]);
            let native = native_epsg.filter(|_| full.gcp_poly.is_none()).and_then(|epsg| {
                let (model, _) = parse_coord_crs_with_epsg(&format!("EPSG:{epsg}")).ok()?;
                let [x0, y0, x1, y1] = native_bounds;
                let has_area = native_bounds.iter().all(|v| v.is_finite()) && x0 < x1 && y0 < y1;
                has_area.then_some(WmsNativeCrs { epsg, bounds: native_bounds, latitude_first: model.is_geographic() })
            });
            let xml = build_wms_capabilities(host, raw_query, bounds, native, version);
            // WMS 1.1.1 §6.5.3 gives its capabilities document a MIME type of its own, and §6.6
            // has the server return it. WMS 1.3.0 §7.2.3.1: the default is text/xml, FORMAT may
            // ask for another advertised format, and an unsupported one gets the default.
            let content_type = match version {
                WmsVersion::V1_1_1 => "application/vnd.ogc.wms_xml",
                WmsVersion::V1_3_0 if wms_format_raw.as_deref().map(str::trim) == Some("application/xml") => "application/xml",
                WmsVersion::V1_3_0 => "text/xml",
            };
            Ok(WmsOutcome::Payload(Bytes::from(xml), content_type))
        }
        Some("getmap") => {
            // VERSION is mandatory in GetMap (WMS 1.3.0 §6.2.4 and Table 8, WMS 1.1.1 Table 8).
            // Without it the report is written for 1.3.0, or for 1.1.1 when the request names
            // its reference system the 1.1.1 way (SRS and no CRS).
            let Some(version) = wms_version.as_deref().filter(|v| !v.is_empty()) else {
                let report_as = if wms_crs_raw.is_none() && wms_srs.is_some() { WmsVersion::V1_1_1 } else { WmsVersion::V1_3_0 };
                return Ok(WmsFault::uncoded("WMS GetMap requires VERSION (1.3.0 or 1.1.1)").report(report_as));
            };
            let wms_ver = match negotiate_wms_version(Some(version)) {
                Ok(v) => v,
                Err(e) => return Ok(WmsFault::uncoded(e.to_string()).report(WmsVersion::V1_3_0)),
            };
            let is_wms_130 = wms_ver == WmsVersion::V1_3_0;
            if let Err(msg) = validate_wms_layers(wms_layers_raw.as_deref()) {
                return Ok(WmsFault { code: Some("LayerNotDefined"), message: msg }.report(wms_ver));
            }
            let bbox_str = wms_bbox_raw
                .as_deref()
                .ok_or_else(|| EngineError::BadRequest("WMS GetMap requires BBOX=minx,miny,maxx,maxy".into()))?;
            let (mut bbox, None) = parse_bbox4(bbox_str)
                .ok_or_else(|| EngineError::BadRequest(format!("invalid WMS BBOX '{bbox_str}'")))?
            else {
                return Err(EngineError::BadRequest(format!("invalid WMS BBOX '{bbox_str}'")));
            };
            let parse_dim = |raw: Option<&str>, name: &str| -> Result<u32, EngineError> {
                let s = raw.ok_or_else(|| EngineError::BadRequest(format!("WMS GetMap requires {name}")))?;
                let n = s
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| EngineError::BadRequest(format!("invalid WMS {name} '{s}'")))?;
                if !(1..=4096).contains(&n) {
                    return Err(EngineError::BadRequest(format!(
                        "WMS {name} must be between 1 and 4096 (got {n})"
                    )));
                }
                Ok(n)
            };
            let out_w = parse_dim(wms_width_raw.as_deref(), "WIDTH")?;
            let out_h = parse_dim(wms_height_raw.as_deref(), "HEIGHT")?;
            let crs_str = wms_crs_raw
                .as_deref()
                .or(wms_srs.as_deref())
                .unwrap_or("EPSG:3857");
            let (dst_crs, dst_epsg) =
                parse_coord_crs_with_epsg(crs_str).map_err(EngineError::BadRequest)?;
            let crs_lower = crs_str.trim().to_ascii_lowercase();
            let is_crs84 = crs_lower == "crs:84"
                || crs_lower == "crs84"
                || crs_lower.ends_with(":crs84")
                || crs_lower.ends_with("/crs84");
            // OGC WMS 1.3.0 specifies (lat, lon) axis order for geographic EPSG CRSes (unlike CRS:84 and WMS 1.1.1).
            if is_wms_130 && dst_crs.is_geographic() && !is_crs84 {
                bbox = [bbox[1], bbox[0], bbox[3], bbox[2]];
            }
            let bbox = resolve_input_bbox(bbox, Some(&dst_crs))?;
            let (fmt, ct) = parse_wms_format(
                wms_format_raw.as_deref(),
                pq.webp_quality,
                pq.jpeg_quality,
            )?;
            // Default transparent nodata mask for COG overlays unless TRANSPARENT=FALSE is passed.
            let return_mask = wms_transparent.unwrap_or(pq.return_mask);
            let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
            let full = cogs[0].index.full_res();
            let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(full) };
            let st = widest_sample_type(&cogs);
            let mut pq_wms = pq.clone();
            let mut bands = crate::http::ogc::build_resolved_style_for_output(
                engine,
                &mut pq_wms,
                &cogs,
                &crate::http::ogc::OutputStyleSpec { slot_bands: None, default_bands: db, sample_type: st, fmt, ct },
            )
            .await?;
            let pq = &pq_wms;
            let fmt = geotiff_render_format(fmt, ct, pq, Some(&cogs[0]), &bands, st, cogs.len() == 1);
            if pq.unscale {
                apply_unscale_cogs(&mut bands, &cogs, None);
            }
            let custom_lut = resolve_custom_lut(pq, &cogs[0], &bands)?;
            let cf = pq.parse_color_formula()?;
            let resample = resolve_resample(Some(engine), pq, Some(&cogs[0]), dst_epsg);
            let data = render_crs_bbox_style_with_ortho(&engine.tiler,
                &cogs,
                bbox,
                &dst_crs,
                out_w,
                out_h,
                None,
                &bands,
                resample,
                fmt,
                pq.nodata.map(|v| v as f32),
                custom_lut.as_ref(),
                cf.as_ref(),
                return_mask,
                pq.unscale,
                &pq.ortho_options(),
            )
            .await?;
            let (data, ct) = finalize_image_output(
                data,
                ct,
                fmt,
                false,
                out_w,
                out_h,
                bbox,
                dst_epsg,
                pq.jpeg_quality,
                return_mask,
                geotiff_stage_options(pq, fmt, ct, false),
            );
            *geo_meta = Some((bbox, Some(dst_epsg), is_crs84));
            Ok(WmsOutcome::Payload(data, ct))
        }
        Some(other) => Err(EngineError::BadRequest(format!(
            "unsupported WMS REQUEST '{other}' (use GetCapabilities or GetMap)"
        ))),
        None => Err(EngineError::BadRequest(
            "WMS requires REQUEST=GetCapabilities or REQUEST=GetMap".into(),
        )),
    }
}
