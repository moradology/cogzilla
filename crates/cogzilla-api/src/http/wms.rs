//! OGC WMS 1.1.1 / 1.3.0 (`GET /cog/wms`) `GetCapabilities`, `GetMap` and `GetFeatureInfo` handler.

use std::sync::Arc;

use bytes::Bytes;
use hyper::StatusCode;

use crate::engine::{EngineError, TileEngine};
use cogzilla_tiler::bbox::render_crs_bbox_style_with_ortho;
use cogzilla_tiler::deps::kernel::OutputFormat;
use cogzilla_tiler::deps::raster::SampleType;
use cogzilla_tiler::encode::encode_rgba_output;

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
    WMS_COG_LAYER, WMS_INFO_FORMATS, negotiate_wms_version, parse_wms_format, validate_wms_layers,
    wms_layer_crs, wms_projected_crs_is_northing_first,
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

    fn coded(code: &'static str, message: impl Into<String>) -> Self {
        Self { code: Some(code), message: message.into() }
    }

    fn report(&self, version: WmsVersion) -> WmsOutcome {
        let (xml, ct) = build_wms_service_exception(self.code, &self.message, version);
        WmsOutcome::ServiceException(xml, ct)
    }
}

/// Handle OGC WMS 1.1.1 / 1.3.0 (`GET /cog/wms`) `GetCapabilities`, `GetMap` and
/// `GetFeatureInfo` requests.
pub(super) async fn handle_cog_wms(
    engine: &Arc<TileEngine>,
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
    engine: &Arc<TileEngine>,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<WmsOutcome, EngineError> {
    let mut wms_request: Option<String> = None;
    let mut wms_version: Option<String> = None;
    let mut wms_wmtver: Option<String> = None;
    let mut wms_service: Option<String> = None;
    let mut wms_layers_raw: Option<String> = None;
    let mut wms_styles_raw: Option<String> = None;
    let mut wms_srs: Option<String> = None;
    let mut wms_crs_raw: Option<String> = None;
    let mut wms_bbox_raw: Option<String> = None;
    let mut wms_width_raw: Option<String> = None;
    let mut wms_height_raw: Option<String> = None;
    let mut wms_format_raw: Option<String> = None;
    let mut wms_transparent_raw: Option<String> = None;
    let mut wms_bgcolor_raw: Option<String> = None;
    let mut wms_query_layers: Option<String> = None;
    let mut wms_info_format: Option<String> = None;
    // The point of GetFeatureInfo: I and J in WMS 1.3.0, X and Y in WMS 1.1.1.
    let (mut wms_i, mut wms_j, mut wms_x, mut wms_y) = (None, None, None, None);
    for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        match query_key(k).to_ascii_lowercase().as_str() {
            "request" => wms_request = Some(percent_decode(v).trim().to_ascii_lowercase()),
            "version" => wms_version = Some(percent_decode(v).trim().to_string()),
            "wmtver" => wms_wmtver = Some(percent_decode(v).trim().to_string()),
            "service" => wms_service = Some(percent_decode(v)),
            "layers" => wms_layers_raw = Some(percent_decode(v)),
            "styles" => wms_styles_raw = Some(percent_decode(v)),
            "srs" => wms_srs = Some(percent_decode(v)),
            "crs" => wms_crs_raw = Some(percent_decode(v)),
            "bbox" => wms_bbox_raw = Some(percent_decode(v)),
            "width" => wms_width_raw = Some(percent_decode(v)),
            "height" => wms_height_raw = Some(percent_decode(v)),
            "format" | "f" => wms_format_raw = Some(percent_decode(v)),
            "transparent" => wms_transparent_raw = Some(percent_decode(v)),
            "bgcolor" => wms_bgcolor_raw = Some(percent_decode(v)),
            "query_layers" => wms_query_layers = Some(percent_decode(v)),
            "info_format" => wms_info_format = Some(percent_decode(v)),
            "i" => wms_i = Some(percent_decode(v)),
            "j" => wms_j = Some(percent_decode(v)),
            "x" => wms_x = Some(percent_decode(v)),
            "y" => wms_y = Some(percent_decode(v)),
            _ => {}
        }
    }

    // WMS 1.1.1 §7.1.3.1: WMS 1.0.0 named the parameter WMTVER, a later server accepts either
    // form, and VERSION takes precedence when both are given.
    let wms_version = wms_version.or(wms_wmtver);
    // The version a report is written for when the request's own cannot be used: the one it
    // names if that is a version number, else 1.1.1 for a request that names its reference
    // system the 1.1.1 way (SRS and no CRS), else 1.3.0.
    let report_as = match wms_version.as_deref().filter(|v| !v.is_empty()).map(|v| negotiate_wms_version(Some(v))) {
        Some(Ok(version)) => version,
        _ if wms_crs_raw.is_none() && wms_srs.is_some() => WmsVersion::V1_1_1,
        _ => WmsVersion::V1_3_0,
    };
    match wms_request.as_deref() {
        // WMS 1.1.1 §7.1.3.3: the WMS 1.0.0 value "capabilities" is deprecated, "but for
        // backwards compatibility a post-1.0.0 server shall accept either form without issuing
        // a Service Exception". §7.2.3.2 says "should" of the 1.0.0 value "map".
        Some(request @ ("getcapabilities" | "capabilities")) => {
            // SERVICE=WMS is mandatory in GetCapabilities (WMS 1.3.0 Table 3, WMS 1.1.1 Table 4).
            // The 1.0.0 request had no such parameter, so its form may leave it out.
            let service = wms_service.as_deref().map(str::trim);
            if service != Some("WMS") && !(request == "capabilities" && service.is_none()) {
                return Ok(WmsFault::uncoded("WMS GetCapabilities requires SERVICE=WMS").report(report_as));
            }
            let version = match negotiate_wms_version(wms_version.as_deref()) {
                Ok(version) => version,
                Err(e) => return Ok(WmsFault::uncoded(fault_text(&e)).report(report_as)),
            };
            let cogs = open_query_urls(engine, &pq.urls, None).await?;
            let crs = engine.get_or_build_crs(&cogs[0])?;
            let full = cogs[0].index.full_res();
            let bounds = crs.wgs84_bounds(
                &full.pixel_to_crs,
                full.gcp_poly.as_deref(),
                full.width,
                full.height,
            );
            let native = wms_native_crs(&cogs[0]);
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
        Some(request @ ("getmap" | "map" | "getfeatureinfo")) => {
            let operation = if request == "getfeatureinfo" { "GetFeatureInfo" } else { "GetMap" };
            // VERSION is mandatory in GetMap (WMS 1.3.0 §6.2.4 and Table 8, WMS 1.1.1 Table 8)
            // and in GetFeatureInfo (Table 9 of both). Without it the report is written for
            // 1.3.0, or for 1.1.1 when the request names its reference system the 1.1.1 way
            // (SRS and no CRS).
            let Some(version) = wms_version.as_deref().filter(|v| !v.is_empty()) else {
                return Ok(WmsFault::uncoded(format!("WMS {operation} requires VERSION (1.3.0 or 1.1.1)")).report(report_as));
            };
            let wms_ver = match negotiate_wms_version(Some(version)) {
                Ok(v) => v,
                Err(e) => return Ok(WmsFault::uncoded(fault_text(&e)).report(report_as)),
            };
            let is_wms_130 = wms_ver == WmsVersion::V1_3_0;
            // Everything the standard makes invalid in the request itself is checked here, before
            // the dataset is opened, and answered with a service exception report.
            let request = match parse_getmap_request(&GetMapParams {
                is_wms_130,
                layers: wms_layers_raw.as_deref(),
                styles: wms_styles_raw.as_deref(),
                // The reference system is CRS in 1.3.0 (Table 8) and SRS in 1.1.1 (Table 8).
                crs: if is_wms_130 { wms_crs_raw.as_deref() } else { wms_srs.as_deref() },
                bbox: wms_bbox_raw.as_deref(),
                width: wms_width_raw.as_deref(),
                height: wms_height_raw.as_deref(),
                format: wms_format_raw.as_deref(),
                transparent: wms_transparent_raw.as_deref(),
                bgcolor: wms_bgcolor_raw.as_deref(),
                webp_quality: pq.webp_quality,
                jpeg_quality: pq.jpeg_quality,
            }) {
                Ok(request) => request,
                Err(fault) => return Ok(fault.report(wms_ver)),
            };
            // GetFeatureInfo repeats the map request ("map request part", Table 9) and adds
            // its own parameters; they too are checked before the dataset is opened.
            let feature_info = if operation == "GetFeatureInfo" {
                let (column, row) = if is_wms_130 { (("I", &wms_i), ("J", &wms_j)) } else { (("X", &wms_x), ("Y", &wms_y)) };
                match parse_feature_info_request(&FeatureInfoParams {
                    is_wms_130,
                    query_layers: wms_query_layers.as_deref(),
                    info_format: wms_info_format.as_deref(),
                    column: (column.0, column.1.as_deref()),
                    row: (row.0, row.1.as_deref()),
                    width: request.out_w,
                    height: request.out_h,
                }) {
                    Ok(point) => Some(point),
                    Err(fault) => return Ok(fault.report(wms_ver)),
                }
            } else {
                None
            };
            let GetMapRequest { bbox, dst_crs, dst_epsg, is_crs84, out_w, out_h, fmt, ct, transparent: wms_transparent, bgcolor, crs_name } = request;
            let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
            if let Err(fault) = check_crs_is_offered(&crs_name, &cogs[0], wms_ver) {
                return Ok(fault.report(wms_ver));
            }
            if let Some(FeatureInfoPoint { column, row, info_format }) = feature_info {
                // "The point (I,J) represents the centre of the indicated pixel." (WMS 1.3.0
                // §7.4.3.7) I grows to the right from the west edge, J downward from the north.
                let x = bbox[0] + (f64::from(column) + 0.5) * (bbox[2] - bbox[0]) / f64::from(out_w);
                let y = bbox[3] - (f64::from(row) + 0.5) * (bbox[3] - bbox[1]) / f64::from(out_h);
                // The values are those of `/cog/point` at that coordinate, written as numbers
                // of the dataset's type. Where the layer has nothing every band reads `nan`.
                let kind = if pq.unscale || pq.expr_raw.is_some() {
                    SampleType::Float64
                } else {
                    widest_sample_type(&cogs)
                };
                let bands = if let Some(expression) = pq.expr_raw.as_deref() {
                    expression.split(';').count()
                } else if !pq.bidx.is_empty() {
                    pq.bidx.len()
                } else if cogs.len() > 1 {
                    cogs.len()
                } else {
                    usize::from(data_band_count(cogs[0].index.full_res()))
                };
                let body = match super::cog::cog_point_json(engine, pq, cogs, (x, y), Some(&dst_crs)).await {
                    Ok(json) => feature_info_text(&json, kind),
                    Err(EngineError::NotFound(why)) if why.contains("is outside dataset bounds") => {
                        vec!["nan"; bands.max(1)].join(",")
                    }
                    Err(e) => return Err(e),
                };
                return Ok(WmsOutcome::Payload(Bytes::from(body), info_format));
            }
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
            // "The default value is FALSE if this parameter is absent from the request. ... When
            // TRANSPARENT is set to FALSE, non-data pixels shall be set to the value of BGCOLOR"
            // (WMS 1.3.0 §7.3.3.9, WMS 1.1.1 §7.2.3.9). That is said of pictures (§6.6: "a
            // rectangular pixel array", PNG, JPEG, TIFF and the like). A GeoTIFF of sample
            // values has no colour to give a pixel, and keeps its nodata and mask as before.
            let picture = matches!(
                fmt,
                OutputFormat::Png | OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba
            );
            let opaque = picture && !wms_transparent.unwrap_or(false);
            let return_mask = if picture { !opaque } else { wms_transparent.unwrap_or(pq.return_mask) };
            // An opaque map is drawn masked, so that the pixels without data are known, and
            // laid on the background before it is encoded.
            let (render_fmt, render_mask) = if opaque { (OutputFormat::RawRgba, true) } else { (fmt, return_mask) };
            if pq.unscale {
                apply_unscale_cogs(&mut bands, &cogs, None);
            }
            let custom_lut = resolve_custom_lut(pq, &cogs[0], &bands)?;
            let cf = pq.parse_color_formula()?;
            let resample = resolve_resample(Some(engine), pq, Some(&cogs[0]), dst_epsg);
            let rendered = render_crs_bbox_style_with_ortho(&engine.tiler,
                &cogs,
                bbox,
                &dst_crs,
                out_w,
                out_h,
                None,
                &bands,
                resample,
                render_fmt,
                pq.nodata,
                custom_lut.as_ref(),
                cf.as_ref(),
                render_mask,
                pq.unscale,
                &pq.ortho_options(),
            )
            .await;
            // "If a request contains a BBOX whose area does not overlap at all with the
            // <BoundingBox> element in the service metadata for the requested layer, the server
            // shall return empty content (that is, a blank map ...) for that map." (WMS 1.3.0
            // §7.3.3.6; WMS 1.1.1 §6.5.6 says "should".) The renderer refuses such a box.
            let rendered = match rendered {
                Ok(data) => Some(data),
                Err(EngineError::NotFound(why)) if why.contains("is outside dataset bounds") => None,
                Err(e) => return Err(e),
            };
            let pixels = out_w as usize * out_h as usize;
            let (data, fmt) = match rendered {
                Some(data) if !opaque => (data, fmt),
                // An opaque map, or a blank picture: RGBA pixels, clear where there is no data.
                rendered if picture => {
                    let mut rgba = rendered.map_or_else(|| vec![0u8; pixels * 4], Vec::from);
                    if rgba.len() != pixels * 4 {
                        return Err(EngineError::NotImplemented("an opaque WMS map of this style (not an RGBA picture of the requested size)".into()));
                    }
                    if opaque {
                        lay_on_background(&mut rgba, bgcolor);
                    }
                    match fmt {
                        OutputFormat::RawRgba => (Bytes::from(rgba), fmt),
                        _ => (encode_rgba_output(out_w as usize, out_h as usize, &rgba, fmt, !opaque), fmt),
                    }
                }
                // A blank GeoTIFF of sample values: every sample is no data.
                _ => {
                    let samples = pixels * bands.output_bands().max(1);
                    if matches!(fmt, OutputFormat::RawF64) {
                        (Bytes::from(f64::NAN.to_le_bytes().repeat(samples)), fmt)
                    } else {
                        (Bytes::from(f32::NAN.to_le_bytes().repeat(samples)), OutputFormat::RawF32)
                    }
                }
            };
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
            // "the Content-type header of the response shall be exactly the MIME type given in
            // the valid request" (WMS 1.3.0 §6.10, WMS 1.1.1 §6.6): the GeoTIFF the other routes
            // label `image/tiff; application=geotiff` is the `image/tiff` this one advertises.
            let ct = if ct.starts_with("image/tiff") { "image/tiff" } else { ct };
            Ok(WmsOutcome::Payload(data, ct))
        }
        Some(other) => Ok(WmsFault::uncoded(format!(
            "unsupported WMS REQUEST '{other}' (use GetCapabilities, GetMap or GetFeatureInfo)"
        ))
        .report(report_as)),
        None => Ok(WmsFault::uncoded("WMS requires REQUEST=GetCapabilities, GetMap or GetFeatureInfo").report(report_as)),
    }
}

/// The background of a map when the request names none: "The default value is 0xFFFFFF
/// (corresponding to the colour white) if this parameter is absent from the request." (WMS
/// 1.3.0 §7.3.3.10, WMS 1.1.1 §7.2.3.10)
const WMS_DEFAULT_BGCOLOR: [u8; 3] = [0xFF, 0xFF, 0xFF];

/// "The format is 0xRRGGBB; either upper or lower case characters are allowed for RR, GG, and
/// BB values. The "0x" prefix shall have a lower case "x"." (WMS 1.3.0 §7.3.3.10)
fn parse_bgcolor(raw: &str) -> Option<[u8; 3]> {
    let digits = raw.strip_prefix("0x")?;
    if digits.len() != 6 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let value = u32::from_str_radix(digits, 16).ok()?;
    Some([(value >> 16) as u8, (value >> 8) as u8, value as u8])
}

/// Make an RGBA picture opaque on a background of `colour`: a clear pixel becomes the colour,
/// a half-clear one is blended over it.
fn lay_on_background(rgba: &mut [u8], colour: [u8; 3]) {
    // A map the layer covers has nothing to lay on anything; this pass has no branch in it.
    if rgba.chunks_exact(4).fold(0xFF, |all, p| all & p[3]) == 0xFF {
        return;
    }
    for p in rgba.chunks_exact_mut(4) {
        match p[3] {
            255 => {}
            0 => p.copy_from_slice(&[colour[0], colour[1], colour[2], 255]),
            a => {
                let a = u32::from(a);
                for (v, bg) in p.iter_mut().zip(colour) {
                    *v = ((u32::from(*v) * a + u32::from(bg) * (255 - a) + 127) / 255) as u8;
                }
                p[3] = 255;
            }
        }
    }
}

/// The dataset's own CRS as the layer offers it: only when GetMap can render in it and the
/// dataset has an extent in it to state.
fn wms_native_crs(cog: &cogzilla_tiler::deps::io::OpenedCog) -> Option<WmsNativeCrs> {
    let (native_epsg, native_bounds) = cog_native_epsg_and_bounds(cog);
    native_epsg.filter(|_| cog.index.full_res().gcp_poly.is_none()).and_then(|epsg| {
        let (model, _) = parse_coord_crs_with_epsg(&format!("EPSG:{epsg}")).ok()?;
        let [x0, y0, x1, y1] = native_bounds;
        let has_area = native_bounds.iter().all(|v| v.is_finite()) && x0 < x1 && y0 < y1;
        has_area.then_some(WmsNativeCrs { epsg, bounds: native_bounds, latitude_first: model.is_geographic() || wms_projected_crs_is_northing_first(epsg) })
    })
}

/// "If a request contains a CRS not offered by a particular server, the server shall throw a
/// service exception (code = "InvalidCRS")." (WMS 1.3.0 §7.3.3.5) WMS 1.1.1 §6.5.5: "If a
/// request contains an SRS not offered by a particular server, the server shall throw a Service
/// Exception (code = "InvalidSRS")." What the layer offers is what its capabilities list.
fn check_crs_is_offered(
    requested: &str,
    cog: &cogzilla_tiler::deps::io::OpenedCog,
    version: WmsVersion,
) -> Result<(), WmsFault> {
    let offered = wms_layer_crs(wms_native_crs(cog), version);
    if offered.iter().any(|crs| crs.eq_ignore_ascii_case(requested.trim())) {
        return Ok(());
    }
    let (name, code) = match version {
        WmsVersion::V1_3_0 => ("CRS", "InvalidCRS"),
        WmsVersion::V1_1_1 => ("SRS", "InvalidSRS"),
    };
    Err(WmsFault::coded(
        code,
        format!("the layer does not offer {name} '{}' (it offers {})", requested.trim(), offered.join(", ")),
    ))
}

/// An error's text for a service exception, without the prefix its type prints for JSON bodies.
fn fault_text(error: &impl std::fmt::Display) -> String {
    let text = error.to_string();
    text.strip_prefix("invalid request: ").map(str::to_string).unwrap_or(text)
}

/// The parameters GetFeatureInfo adds to the map request, as sent.
struct FeatureInfoParams<'a> {
    is_wms_130: bool,
    query_layers: Option<&'a str>,
    info_format: Option<&'a str>,
    /// The name and value of the pixel column: I in WMS 1.3.0, X in WMS 1.1.1.
    column: (&'static str, Option<&'a str>),
    /// The name and value of the pixel row: J in WMS 1.3.0, Y in WMS 1.1.1.
    row: (&'static str, Option<&'a str>),
    width: u32,
    height: u32,
}

/// A valid GetFeatureInfo request's own part.
struct FeatureInfoPoint {
    column: u32,
    row: u32,
    info_format: &'static str,
}

/// Check the GetFeatureInfo parameters against WMS 1.3.0 §7.4.3 / WMS 1.1.1 §7.3.3.
fn parse_feature_info_request(p: &FeatureInfoParams<'_>) -> Result<FeatureInfoPoint, WmsFault> {
    // "This parameter shall contain at least one layer name ... If any layer in the
    // QUERY_LAYERS parameter is not defined in the service metadata of the WMS, the server
    // shall issue a service exception (code = LayerNotDefined)." (1.3.0 §7.4.3.4) The one
    // layer is declared queryable, so LayerNotQueryable (§7.2.4.7.2) has no case to answer.
    let query_layers = p
        .query_layers
        .filter(|layers| !layers.trim().is_empty())
        .ok_or_else(|| WmsFault::uncoded(format!("WMS GetFeatureInfo requires QUERY_LAYERS (available layer: {WMS_COG_LAYER})")))?;
    validate_wms_layers(Some(query_layers)).map_err(|msg| WmsFault::coded("LayerNotDefined", msg))?;
    // INFO_FORMAT is mandatory in WMS 1.3.0 (Table 9) and optional in WMS 1.1.1 (Table 9),
    // where its absence gets the format the capabilities list first. "If the request
    // specifies a format not supported by the server, the server shall issue a service
    // exception (code = InvalidFormat)." (1.3.0 §7.4.3.5)
    let info_format = match p.info_format.map(str::trim).filter(|format| !format.is_empty()) {
        Some(asked) => *WMS_INFO_FORMATS.iter().find(|offered| **offered == asked).ok_or_else(|| {
            WmsFault::coded(
                "InvalidFormat",
                format!("unsupported WMS INFO_FORMAT '{asked}' (use {})", WMS_INFO_FORMATS.join(", ")),
            )
        })?,
        None if p.is_wms_130 => return Err(WmsFault::uncoded("WMS GetFeatureInfo requires INFO_FORMAT")),
        None => WMS_INFO_FORMATS[0],
    };
    // "the value of I shall be between 0 and the maximum value of the i axis; the value of J
    // shall be between 0 and the maximum value of the j axis ... If the value of I or of J is
    // invalid, the server shall issue a service exception (code = InvalidPoint)." (1.3.0
    // §7.4.3.7) WMS 1.1.1 has X and Y "within the borders of the WIDTH and HEIGHT parameters"
    // (§7.3.3.8) and no code for a point outside them.
    let pixel = |(name, raw): (&str, Option<&str>), size: u32| -> Result<u32, WmsFault> {
        let raw = raw.ok_or_else(|| WmsFault::uncoded(format!("WMS GetFeatureInfo requires {name}")))?;
        raw.trim().parse::<u32>().ok().filter(|v| *v < size).ok_or_else(|| {
            let message = format!("invalid WMS {name} '{raw}' (an integer from 0 to {})", size - 1);
            if p.is_wms_130 { WmsFault::coded("InvalidPoint", message) } else { WmsFault::uncoded(message) }
        })
    };
    Ok(FeatureInfoPoint { column: pixel(p.column, p.width)?, row: pixel(p.row, p.height)?, info_format })
}

/// The body of a GetFeatureInfo answer: the values of the point, one per band, separated by
/// commas, as TiTiler's WMS writes them (`str` of each NumPy scalar): an integer for an
/// integer dataset, the shortest text of the float otherwise, `nan` for a band without data.
fn feature_info_text(point: &serde_json::Value, kind: SampleType) -> String {
    let values = point.get("values").and_then(|v| v.as_array()).map(Vec::as_slice).unwrap_or_default();
    let text = |value: &serde_json::Value| -> String {
        let Some(v) = value.as_f64() else { return "nan".to_string() };
        let float = |text: String| if text.contains(['.', 'e', 'n', 'i']) { text } else { format!("{text}.0") };
        match kind {
            SampleType::Float16 | SampleType::Float32 | SampleType::CFloat32 => float((v as f32).to_string()),
            SampleType::Float64 | SampleType::CFloat64 => float(v.to_string()),
            _ if v.fract() == 0.0 && v.abs() < 9.0e15 => format!("{}", v as i64),
            _ => float(v.to_string()),
        }
    };
    values.iter().map(text).collect::<Vec<_>>().join(",")
}

/// The GetMap parameters the WMS standards define, as sent.
struct GetMapParams<'a> {
    is_wms_130: bool,
    layers: Option<&'a str>,
    styles: Option<&'a str>,
    crs: Option<&'a str>,
    bbox: Option<&'a str>,
    width: Option<&'a str>,
    height: Option<&'a str>,
    format: Option<&'a str>,
    transparent: Option<&'a str>,
    bgcolor: Option<&'a str>,
    webp_quality: Option<f32>,
    jpeg_quality: u8,
}

/// A GetMap request that is valid by the standard.
struct GetMapRequest {
    /// The box in `dst_crs`, east or longitude first.
    bbox: [f64; 4],
    dst_crs: cogzilla_tiler::deps::proj::CrsModel,
    dst_epsg: u16,
    is_crs84: bool,
    out_w: u32,
    out_h: u32,
    fmt: cogzilla_tiler::deps::kernel::OutputFormat,
    ct: &'static str,
    transparent: Option<bool>,
    /// The background of an opaque map.
    bgcolor: [u8; 3],
    /// The reference system as the request names it.
    crs_name: String,
}

/// Check a GetMap request against WMS 1.3.0 §7.3.3 / WMS 1.1.1 §7.2.3. An `Err` is a request
/// the standard calls invalid, with the exception code the standard gives that case, if any.
fn parse_getmap_request(p: &GetMapParams<'_>) -> Result<GetMapRequest, WmsFault> {
    validate_wms_layers(p.layers).map_err(|msg| WmsFault::coded("LayerNotDefined", msg))?;
    // "A server shall throw a service exception (code = StyleNotDefined) if an unadvertised
    // Style is requested. A client may request the default Style using a null value (as in
    // "STYLES=")." (1.3.0 §7.3.3.4) The layer advertises no named style.
    let styles = p.styles.ok_or_else(|| {
        WmsFault::uncoded("WMS GetMap requires STYLES (STYLES= asks for the default style)")
    })?;
    if let Some(named) = styles.split(',').map(str::trim).find(|style| !style.is_empty()) {
        return Err(WmsFault::coded(
            "StyleNotDefined",
            format!("unknown WMS style '{named}' (the layer has only its default style: STYLES=)"),
        ));
    }
    let crs_name = if p.is_wms_130 { "CRS" } else { "SRS" };
    let crs_str = p
        .crs
        .filter(|crs| !crs.trim().is_empty())
        .ok_or_else(|| WmsFault::uncoded(format!("WMS GetMap requires {crs_name}")))?;
    // "If a request contains a CRS not offered by a particular server, the server shall throw
    // a service exception (code = "InvalidCRS")" (1.3.0 §7.3.3.5); InvalidSRS in 1.1.1 §6.5.5.
    let (dst_crs, dst_epsg) = parse_coord_crs_with_epsg(crs_str)
        .map_err(|e| WmsFault::coded(if p.is_wms_130 { "InvalidCRS" } else { "InvalidSRS" }, e))?;
    let crs_lower = crs_str.trim().to_ascii_lowercase();
    let is_crs84 = crs_lower == "crs:84"
        || crs_lower == "crs84"
        || crs_lower.ends_with(":crs84")
        || crs_lower.ends_with("/crs84");
    let bbox_str = p.bbox.ok_or_else(|| WmsFault::uncoded("WMS GetMap requires BBOX=minx,miny,maxx,maxy"))?;
    let Some((mut bbox, None)) = parse_bbox4(bbox_str) else {
        return Err(WmsFault::uncoded(format!("invalid WMS BBOX '{bbox_str}'")));
    };
    // "If a request contains an invalid BBOX (e.g. one whose minimum X is greater than or equal
    // to the maximum X, or whose minimum Y is greater than or equal to the maximum Y) the
    // server shall throw a service exception." (1.3.0 §7.3.3.6)
    if !bbox.iter().all(|v| v.is_finite()) || bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
        return Err(WmsFault::uncoded(format!(
            "invalid WMS BBOX '{bbox_str}' (each minimum must be less than its maximum)"
        )));
    }
    // OGC WMS 1.3.0 specifies (lat, lon) axis order for geographic EPSG CRSes (unlike CRS:84 and WMS 1.1.1).
    // The same holds for a projected CRS whose first axis is northing (§6.7.4).
    if p.is_wms_130 && ((dst_crs.is_geographic() && !is_crs84) || wms_projected_crs_is_northing_first(dst_epsg)) {
        bbox = [bbox[1], bbox[0], bbox[3], bbox[2]];
    }
    let bbox = resolve_input_bbox(bbox, Some(&dst_crs)).map_err(|e| WmsFault::uncoded(fault_text(&e)))?;
    let dim = |raw: Option<&str>, name: &str| -> Result<u32, WmsFault> {
        let s = raw.ok_or_else(|| WmsFault::uncoded(format!("WMS GetMap requires {name}")))?;
        let n = s.trim().parse::<u32>().map_err(|_| WmsFault::uncoded(format!("invalid WMS {name} '{s}'")))?;
        if !(1..=4096).contains(&n) {
            return Err(WmsFault::uncoded(format!("WMS {name} must be between 1 and 4096 (got {n})")));
        }
        Ok(n)
    };
    let (out_w, out_h) = (dim(p.width, "WIDTH")?, dim(p.height, "HEIGHT")?);
    // "If the request specifies a format not supported by the server, the server shall issue a
    // service exception (code = InvalidFormat)." (1.3.0 §7.3.3.7)
    // "The mandatory FORMAT parameter states the desired format of the map. ... There is no
    // default format." (1.3.0 §7.3.3.7)
    let format = p
        .format
        .filter(|format| !format.trim().is_empty())
        .ok_or_else(|| WmsFault::uncoded("WMS GetMap requires FORMAT"))?;
    let (fmt, ct) = parse_wms_format(Some(format), p.webp_quality, p.jpeg_quality)
        .map_err(|e| WmsFault::coded("InvalidFormat", fault_text(&e)))?;
    let transparent = match p.transparent {
        None => None,
        Some(raw) => Some(parse_bool_param(raw.trim()).ok_or_else(|| {
            WmsFault::uncoded(format!("invalid WMS TRANSPARENT '{raw}' (expected TRUE or FALSE)"))
        })?),
    };
    let bgcolor = match p.bgcolor {
        None => WMS_DEFAULT_BGCOLOR,
        Some(raw) => parse_bgcolor(raw).ok_or_else(|| {
            WmsFault::uncoded(format!("invalid WMS BGCOLOR '{raw}' (expected 0xRRGGBB)"))
        })?,
    };
    Ok(GetMapRequest { bbox, dst_crs, dst_epsg, is_crs84, out_w, out_h, fmt, ct, transparent, bgcolor, crs_name: crs_str.to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query;
    use http_body_util::BodyExt;
    use hyper::header::CONTENT_TYPE;

    fn valid_getmap_130<'a>() -> GetMapParams<'a> {
        GetMapParams {
            is_wms_130: true,
            layers: Some(WMS_COG_LAYER),
            styles: Some(""),
            crs: Some("EPSG:4326"),
            bbox: Some("10,20,30,40"),
            width: Some("256"),
            height: Some("128"),
            format: Some("image/png"),
            transparent: None,
            bgcolor: None,
            webp_quality: None,
            jpeg_quality: 85,
        }
    }

    #[test]
    fn parse_bgcolor_accepts_valid_hex_and_rejects_malformed() {
        assert_eq!(parse_bgcolor("0xFFFFFF"), Some([255, 255, 255]));
        assert_eq!(parse_bgcolor("0x000000"), Some([0, 0, 0]));
        assert_eq!(parse_bgcolor("0x1a2B3c"), Some([0x1a, 0x2b, 0x3c]));
        // WMS 1.3.0 §7.3.3.10 requires lowercase "0x" and 6 hex digits.
        for bad in ["0XFFFFFF", "FFFFFF", "#FFFFFF", "0xFFF", "0xFFFFFFF", "0xGGGGGG", " 0xFFFFFF", ""] {
            assert_eq!(parse_bgcolor(bad), None, "expected {bad:?} to be rejected");
        }
    }

    #[test]
    fn lay_on_background_blends_transparent_semi_transparent_and_skips_opaque() {
        // Empty slice is a no-op.
        let mut empty: Vec<u8> = Vec::new();
        lay_on_background(&mut empty, [10, 20, 30]);
        assert!(empty.is_empty());

        // Fully opaque buffer takes fast path without modification.
        let mut opaque = vec![10, 20, 30, 255, 40, 50, 60, 255];
        let orig = opaque.clone();
        lay_on_background(&mut opaque, [255, 255, 255]);
        assert_eq!(opaque, orig);

        // Mix of opaque, fully transparent, and semi-transparent pixels.
        let mut mixed = vec![
            100, 150, 200, 255, // stays unchanged
            50, 60, 70, 0,      // replaced by bg
            255, 0, 100, 128,   // alpha-blended over bg
        ];
        lay_on_background(&mut mixed, [10, 200, 20]);
        assert_eq!(&mixed[0..4], &[100, 150, 200, 255]);
        assert_eq!(&mixed[4..8], &[10, 200, 20, 255]);
        // (v * 128 + bg * 127 + 127) / 255
        let exp_r = ((255 * 128 + 10 * 127 + 127) / 255) as u8;
        let exp_g = ((200 * 127 + 127) / 255) as u8;
        let exp_b = ((100 * 128 + 20 * 127 + 127) / 255) as u8;
        assert_eq!(&mixed[8..12], &[exp_r, exp_g, exp_b, 255]);
    }

    #[test]
    fn fault_text_and_wms_fault_report_versions() {
        assert_eq!(fault_text(&"invalid request: bad bbox"), "bad bbox");
        assert_eq!(fault_text(&"plain error"), "plain error");

        let WmsOutcome::ServiceException(xml130, ct130) =
            WmsFault::coded("InvalidCRS", "bad crs").report(WmsVersion::V1_3_0)
        else {
            panic!("expected ServiceException");
        };
        assert_eq!(ct130, "text/xml");
        assert!(xml130.contains("code=\"InvalidCRS\""));
        assert!(xml130.contains("bad crs"));

        let WmsOutcome::ServiceException(xml111, ct111) =
            WmsFault::uncoded("missing version").report(WmsVersion::V1_1_1)
        else {
            panic!("expected ServiceException");
        };
        assert_eq!(ct111, "application/vnd.ogc.se_xml");
        assert!(!xml111.contains("code="));
        assert!(xml111.contains("missing version"));
    }

    fn unwrap_ok<T>(res: Result<T, WmsFault>) -> T {
        match res {
            Ok(v) => v,
            Err(f) => panic!("unexpected WmsFault({:?}): {}", f.code, f.message),
        }
    }

    #[test]
    fn feature_info_text_formats_integers_floats_nulls_and_missing_values() {
        let doc = serde_json::json!({ "values": [42.0, null, 3.5] });
        assert_eq!(feature_info_text(&doc, SampleType::Uint8), "42,nan,3.5");
        assert_eq!(feature_info_text(&doc, SampleType::Int16), "42,nan,3.5");
        assert_eq!(feature_info_text(&doc, SampleType::Float32), "42.0,nan,3.5");
        assert_eq!(feature_info_text(&doc, SampleType::Float64), "42.0,nan,3.5");

        assert_eq!(feature_info_text(&serde_json::json!({}), SampleType::Uint8), "");
        assert_eq!(feature_info_text(&serde_json::json!({ "values": "not-array" }), SampleType::Float32), "");
    }

    #[test]
    fn parse_getmap_request_handles_130_and_111_axis_order_and_crs84() {
        // WMS 1.3.0 + EPSG:4326 swaps (lat, lon) -> (lon, lat).
        let req130 = unwrap_ok(parse_getmap_request(&valid_getmap_130()));
        assert_eq!(req130.bbox, [20.0, 10.0, 40.0, 30.0]);
        assert!(!req130.is_crs84);
        assert_eq!(req130.dst_epsg, 4326);
        assert_eq!(req130.out_w, 256);
        assert_eq!(req130.out_h, 128);
        assert_eq!(req130.bgcolor, WMS_DEFAULT_BGCOLOR);
        assert_eq!(req130.transparent, None);

        // WMS 1.3.0 + CRS:84 keeps (lon, lat) order.
        let mut crs84 = valid_getmap_130();
        crs84.crs = Some("CRS:84");
        crs84.bbox = Some("-10,20,30,40");
        let req_crs84 = unwrap_ok(parse_getmap_request(&crs84));
        assert!(req_crs84.is_crs84);
        assert_eq!(req_crs84.bbox, [-10.0, 20.0, 30.0, 40.0]);

        // WMS 1.1.1 + EPSG:4326 keeps (lon, lat) order.
        let mut wms111 = valid_getmap_130();
        wms111.is_wms_130 = false;
        wms111.bbox = Some("-10,20,30,40");
        let req111 = unwrap_ok(parse_getmap_request(&wms111));
        assert_eq!(req111.bbox, [-10.0, 20.0, 30.0, 40.0]);

        // WMS 1.3.0 + EPSG:3857 (easting-first projected) does not swap.
        let mut merc = valid_getmap_130();
        merc.crs = Some("EPSG:3857");
        merc.bbox = Some("100,200,300,400");
        let req_merc = unwrap_ok(parse_getmap_request(&merc));
        assert_eq!(req_merc.bbox, [100.0, 200.0, 300.0, 400.0]);
        assert_eq!(req_merc.dst_epsg, 3857);
    }

    #[test]
    fn parse_getmap_request_validates_errors_and_boundary_conditions() {
        // Unknown layer -> LayerNotDefined.
        let mut p = valid_getmap_130();
        p.layers = Some("nope");
        assert_eq!(parse_getmap_request(&p).err().unwrap().code, Some("LayerNotDefined"));

        // Missing STYLES -> uncoded; named style -> StyleNotDefined; whitespace-only commas -> ok.
        let mut p = valid_getmap_130();
        p.styles = None;
        assert_eq!(parse_getmap_request(&p).err().unwrap().code, None);
        p.styles = Some("fancy");
        assert_eq!(parse_getmap_request(&p).err().unwrap().code, Some("StyleNotDefined"));
        p.styles = Some(" , ");
        assert!(parse_getmap_request(&p).is_ok());

        // CRS / SRS missing and invalid codes differ between 1.3.0 and 1.1.1.
        let mut p = valid_getmap_130();
        p.crs = Some("   ");
        assert!(parse_getmap_request(&p).err().unwrap().message.contains("CRS"));
        p.crs = Some("EPSG:999999");
        assert_eq!(parse_getmap_request(&p).err().unwrap().code, Some("InvalidCRS"));
        p.is_wms_130 = false;
        assert_eq!(parse_getmap_request(&p).err().unwrap().code, Some("InvalidSRS"));
        p.crs = None;
        assert!(parse_getmap_request(&p).err().unwrap().message.contains("SRS"));

        // BBOX missing, malformed, degenerate, inverted.
        for bad_bbox in [None, Some("1,2,3"), Some("10,10,10,20"), Some("20,10,10,20"), Some("0,20,10,10")] {
            let mut p = valid_getmap_130();
            p.bbox = bad_bbox;
            assert!(parse_getmap_request(&p).is_err(), "expected bbox {bad_bbox:?} to fail");
        }

        // WIDTH / HEIGHT bounds: 1 and 4096 valid; 0, 4097, non-numeric rejected.
        let mut p = valid_getmap_130();
        p.width = Some("1");
        p.height = Some("4096");
        assert!(parse_getmap_request(&p).is_ok());
        for bad_dim in [None, Some("0"), Some("4097"), Some("-5"), Some("abc")] {
            let mut p = valid_getmap_130();
            p.width = bad_dim;
            assert!(parse_getmap_request(&p).is_err());
        }

        // FORMAT missing -> uncoded; unsupported -> InvalidFormat.
        let mut p = valid_getmap_130();
        p.format = Some("  ");
        assert_eq!(parse_getmap_request(&p).err().unwrap().code, None);
        p.format = Some("image/bmp");
        assert_eq!(parse_getmap_request(&p).err().unwrap().code, Some("InvalidFormat"));

        // TRANSPARENT and BGCOLOR parsing.
        let mut p = valid_getmap_130();
        p.transparent = Some("TRUE");
        p.bgcolor = Some("0x112233");
        let ok = unwrap_ok(parse_getmap_request(&p));
        assert_eq!(ok.transparent, Some(true));
        assert_eq!(ok.bgcolor, [0x11, 0x22, 0x33]);

        p.transparent = Some("maybe");
        assert!(parse_getmap_request(&p).is_err());
        p.transparent = Some("FALSE");
        p.bgcolor = Some("0X112233");
        assert!(parse_getmap_request(&p).is_err());
    }

    #[test]
    fn parse_feature_info_request_validates_130_and_111_params_and_bounds() {
        let supported_fmt = WMS_INFO_FORMATS[0];
        // Valid 1.3.0 at boundary corners (0, 0) and (width-1, height-1).
        let pt = unwrap_ok(parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: true,
            query_layers: Some(WMS_COG_LAYER),
            info_format: Some(supported_fmt),
            column: ("I", Some("0")),
            row: ("J", Some("9")),
            width: 10,
            height: 10,
        }));
        assert_eq!((pt.column, pt.row, pt.info_format), (0, 9, supported_fmt));

        // Valid 1.1.1 with omitted INFO_FORMAT defaults to WMS_INFO_FORMATS[0].
        let pt111 = unwrap_ok(parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: false,
            query_layers: Some(WMS_COG_LAYER),
            info_format: None,
            column: ("X", Some("9")),
            row: ("Y", Some("0")),
            width: 10,
            height: 10,
        }));
        assert_eq!((pt111.column, pt111.row, pt111.info_format), (9, 0, supported_fmt));

        // Missing INFO_FORMAT is rejected in 1.3.0.
        let err = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: true,
            query_layers: Some(WMS_COG_LAYER),
            info_format: None,
            column: ("I", Some("0")),
            row: ("J", Some("0")),
            width: 10,
            height: 10,
        })
        .err()
        .unwrap();
        assert_eq!(err.code, None);

        // Unsupported INFO_FORMAT -> InvalidFormat.
        let err = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: true,
            query_layers: Some(WMS_COG_LAYER),
            info_format: Some("application/xml"),
            column: ("I", Some("0")),
            row: ("J", Some("0")),
            width: 10,
            height: 10,
        })
        .err()
        .unwrap();
        assert_eq!(err.code, Some("InvalidFormat"));

        // Out-of-bounds I/J: coded InvalidPoint in 1.3.0, uncoded in 1.1.1.
        let err130 = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: true,
            query_layers: Some(WMS_COG_LAYER),
            info_format: Some(supported_fmt),
            column: ("I", Some("10")),
            row: ("J", Some("0")),
            width: 10,
            height: 10,
        })
        .err()
        .unwrap();
        assert_eq!(err130.code, Some("InvalidPoint"));

        let err111 = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: false,
            query_layers: Some(WMS_COG_LAYER),
            info_format: None,
            column: ("X", Some("10")),
            row: ("Y", Some("0")),
            width: 10,
            height: 10,
        })
        .err()
        .unwrap();
        assert_eq!(err111.code, None);

        // Unknown QUERY_LAYERS -> LayerNotDefined; empty QUERY_LAYERS -> uncoded.
        let err_layer = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: true,
            query_layers: Some("missing"),
            info_format: Some(supported_fmt),
            column: ("I", Some("0")),
            row: ("J", Some("0")),
            width: 10,
            height: 10,
        })
        .err()
        .unwrap();
        assert_eq!(err_layer.code, Some("LayerNotDefined"));

        let err_empty = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: true,
            query_layers: Some("   "),
            info_format: Some(supported_fmt),
            column: ("I", Some("0")),
            row: ("J", Some("0")),
            width: 10,
            height: 10,
        })
        .err()
        .unwrap();
        assert_eq!(err_empty.code, None);
    }

    #[tokio::test]
    async fn handle_cog_wms_validation_errors_return_service_exceptions_without_opening_dataset() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));

        // Missing REQUEST -> 400 text/xml (1.3.0 default).
        let pq = parse_query(Some("SERVICE=WMS"));
        let resp = handle_cog_wms(&engine, "http://localhost", "SERVICE=WMS", &pq, None).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "text/xml");
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(std::str::from_utf8(&body).unwrap().contains("REQUEST"));

        // Unsupported REQUEST with SRS (and no CRS) -> 400 application/vnd.ogc.se_xml (1.1.1).
        let q = "REQUEST=GetLegendGraphic&SRS=EPSG:4326";
        let pq = parse_query(Some(q));
        let resp = handle_cog_wms(&engine, "http://localhost", q, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "application/vnd.ogc.se_xml");

        // GetCapabilities without SERVICE=WMS -> 400.
        let q = "REQUEST=GetCapabilities&VERSION=1.3.0";
        let pq = parse_query(Some(q));
        let resp = handle_cog_wms(&engine, "http://localhost", q, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(std::str::from_utf8(&body).unwrap().contains("SERVICE=WMS"));

        // GetMap without VERSION uses 1.1.1 exception MIME type when SRS is supplied.
        let q = "REQUEST=GetMap&SRS=EPSG:4326";
        let pq = parse_query(Some(q));
        let resp = handle_cog_wms(&engine, "http://localhost", q, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "application/vnd.ogc.se_xml");
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(std::str::from_utf8(&body).unwrap().contains("VERSION"));

        // GetFeatureInfo with out-of-range I fails before opening any dataset with InvalidPoint.
        let q = "REQUEST=GetFeatureInfo&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=16&HEIGHT=16&FORMAT=image/png&QUERY_LAYERS=cog&INFO_FORMAT=text/html&I=16&J=0";
        let pq = parse_query(Some(q));
        let resp = handle_cog_wms(&engine, "http://localhost", q, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "text/xml");
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(std::str::from_utf8(&body).unwrap().contains("code=\"InvalidPoint\""));
    }

    struct TempTif {
        path: std::path::PathBuf,
    }

    impl TempTif {
        fn create(
            epsg: u16,
            bounds: [f64; 4],
            bands: usize,
            sample_type: SampleType,
            values: &[f64],
            w: u32,
            h: u32,
        ) -> Self {
            use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cogzilla_wms_unit_{}_{id}.tif",
                std::process::id()
            ));
            let tif = write_geotiff_typed_f64(
                values,
                bands,
                sample_type,
                GeoTiffGridSpec::uncompressed(w, h, bounds, epsg, false),
            );
            std::fs::write(&path, tif.as_ref()).unwrap();
            Self { path }
        }

        fn url(&self) -> String {
            self.path.to_string_lossy().to_string()
        }
    }

    impl Drop for TempTif {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn parse_getmap_request_swaps_northing_first_projected_crs_and_accepts_crs84_variants() {
        // WMS 1.3.0 + EPSG:3035 (ETRS89-LAEA, northing-first) swaps (northing, easting) -> (easting, northing).
        assert!(wms_projected_crs_is_northing_first(3035));
        let mut laea130 = valid_getmap_130();
        laea130.crs = Some("EPSG:3035");
        laea130.bbox = Some("2000000,3000000,2500000,3500000");
        let req130 = unwrap_ok(parse_getmap_request(&laea130));
        assert_eq!(req130.bbox, [3000000.0, 2000000.0, 3500000.0, 2500000.0]);
        assert_eq!(req130.dst_epsg, 3035);

        // WMS 1.1.1 + EPSG:3035 keeps (easting, northing) order.
        let mut laea111 = laea130;
        laea111.is_wms_130 = false;
        let req111 = unwrap_ok(parse_getmap_request(&laea111));
        assert_eq!(req111.bbox, [2000000.0, 3000000.0, 2500000.0, 3500000.0]);

        // CRS84 URI/URN/short variants all set is_crs84 and preserve (lon, lat) in 1.3.0.
        for crs84_name in [
            "crs84",
            "OGC:CRS84",
            "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
        ] {
            let mut p = valid_getmap_130();
            p.crs = Some(crs84_name);
            p.bbox = Some("-5,10,5,20");
            let req = unwrap_ok(parse_getmap_request(&p));
            assert!(req.is_crs84, "expected is_crs84 for {crs84_name}");
            assert_eq!(req.bbox, [-5.0, 10.0, 5.0, 20.0]);
        }

        // Invalid HEIGHT values and 5-element BBOX are rejected.
        for bad_h in [None, Some("0"), Some("4097"), Some("abc")] {
            let mut p = valid_getmap_130();
            p.height = bad_h;
            assert!(parse_getmap_request(&p).is_err(), "expected height {bad_h:?} to fail");
        }
        let mut p = valid_getmap_130();
        p.bbox = Some("1,2,3,4,5");
        assert!(parse_getmap_request(&p).is_err());
    }

    #[test]
    fn parse_feature_info_request_rejects_missing_or_non_numeric_coords_and_none_layers() {
        let fmt = WMS_INFO_FORMATS[0];

        // QUERY_LAYERS = None -> uncoded fault.
        let err = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: true,
            query_layers: None,
            info_format: Some(fmt),
            column: ("I", Some("0")),
            row: ("J", Some("0")),
            width: 8,
            height: 8,
        })
        .err()
        .unwrap();
        assert_eq!(err.code, None);
        assert!(err.message.contains("QUERY_LAYERS"));

        // Missing I or J -> uncoded fault naming the missing axis.
        let err_i = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: true,
            query_layers: Some(WMS_COG_LAYER),
            info_format: Some(fmt),
            column: ("I", None),
            row: ("J", Some("0")),
            width: 8,
            height: 8,
        })
        .err()
        .unwrap();
        assert_eq!(err_i.code, None);
        assert!(err_i.message.contains("requires I"));

        let err_j = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: false,
            query_layers: Some(WMS_COG_LAYER),
            info_format: None,
            column: ("X", Some("0")),
            row: ("Y", None),
            width: 8,
            height: 8,
        })
        .err()
        .unwrap();
        assert_eq!(err_j.code, None);
        assert!(err_j.message.contains("requires Y"));

        // Non-numeric and negative J -> InvalidPoint in 1.3.0, uncoded in 1.1.1.
        for bad in ["abc", "-1", "8"] {
            let err130 = parse_feature_info_request(&FeatureInfoParams {
                is_wms_130: true,
                query_layers: Some(WMS_COG_LAYER),
                info_format: Some(fmt),
                column: ("I", Some("0")),
                row: ("J", Some(bad)),
                width: 8,
                height: 8,
            })
            .err()
            .unwrap();
            assert_eq!(err130.code, Some("InvalidPoint"));

            let err111 = parse_feature_info_request(&FeatureInfoParams {
                is_wms_130: false,
                query_layers: Some(WMS_COG_LAYER),
                info_format: None,
                column: ("X", Some("0")),
                row: ("Y", Some(bad)),
                width: 8,
                height: 8,
            })
            .err()
            .unwrap();
            assert_eq!(err111.code, None);
        }
    }

    #[test]
    fn feature_info_text_handles_float16_complex_and_large_integers() {
        let doc = serde_json::json!({ "values": [7.0, -2.5, 1.0e16] });
        assert_eq!(feature_info_text(&doc, SampleType::Float16), "7.0,-2.5,10000000000000000.0");
        assert_eq!(feature_info_text(&doc, SampleType::CFloat32), "7.0,-2.5,10000000000000000.0");
        assert_eq!(feature_info_text(&doc, SampleType::CFloat64), "7.0,-2.5,10000000000000000.0");
        // For integer sample types, >= 9.0e15 falls back to float formatting.
        assert_eq!(feature_info_text(&doc, SampleType::Int32), "7,-2.5,10000000000000000.0");
    }

    #[tokio::test]
    async fn wms_native_crs_and_check_crs_is_offered_cover_geographic_and_projected() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

        // Geographic EPSG:4326 -> latitude_first = true.
        let tif_4326 = TempTif::create(4326, [-10.0, -5.0, 10.0, 5.0], 1, SampleType::Uint8, &[10.0; 16], 4, 4);
        let cog_4326 = open_query_urls(&engine, &[tif_4326.url()], None).await.unwrap().pop().unwrap();
        let native_4326 = wms_native_crs(&cog_4326).unwrap();
        assert_eq!(native_4326.epsg, 4326);
        assert!(native_4326.latitude_first);
        assert_eq!(native_4326.bounds, [-10.0, -5.0, 10.0, 5.0]);

        // Case-insensitive + whitespace-trimmed CRS matching.
        assert!(check_crs_is_offered(" epsg:4326 ", &cog_4326, WmsVersion::V1_3_0).is_ok());
        assert!(check_crs_is_offered("CRS:84", &cog_4326, WmsVersion::V1_3_0).is_ok());
        // CRS:84 is not offered in WMS 1.1.1 -> InvalidSRS.
        let err_crs84_111 = check_crs_is_offered("CRS:84", &cog_4326, WmsVersion::V1_1_1).unwrap_err();
        assert_eq!(err_crs84_111.code, Some("InvalidSRS"));
        // Unoffered UTM zone -> InvalidCRS in 1.3.0, InvalidSRS in 1.1.1.
        let err_utm_130 = check_crs_is_offered("EPSG:32610", &cog_4326, WmsVersion::V1_3_0).unwrap_err();
        assert_eq!(err_utm_130.code, Some("InvalidCRS"));
        let err_utm_111 = check_crs_is_offered("EPSG:32610", &cog_4326, WmsVersion::V1_1_1).unwrap_err();
        assert_eq!(err_utm_111.code, Some("InvalidSRS"));

        // Easting-first projected EPSG:32610 -> latitude_first = false, and EPSG:32610 is offered for it.
        let tif_utm = TempTif::create(
            32610,
            [500_000.0, 4_100_000.0, 504_000.0, 4_104_000.0],
            1,
            SampleType::Uint8,
            &[20.0; 16],
            4,
            4,
        );
        let cog_utm = open_query_urls(&engine, &[tif_utm.url()], None).await.unwrap().pop().unwrap();
        let native_utm = wms_native_crs(&cog_utm).unwrap();
        assert_eq!(native_utm.epsg, 32610);
        assert!(!native_utm.latitude_first);
        assert!(check_crs_is_offered("EPSG:32610", &cog_utm, WmsVersion::V1_3_0).is_ok());
        assert!(check_crs_is_offered("EPSG:32610", &cog_utm, WmsVersion::V1_1_1).is_ok());

        // Northing-first projected EPSG:3035 -> latitude_first = true.
        let tif_3035 = TempTif::create(
            3035,
            [3_000_000.0, 2_000_000.0, 3_004_000.0, 2_004_000.0],
            1,
            SampleType::Uint8,
            &[30.0; 16],
            4,
            4,
        );
        let cog_3035 = open_query_urls(&engine, &[tif_3035.url()], None).await.unwrap().pop().unwrap();
        let native_3035 = wms_native_crs(&cog_3035).unwrap();
        assert_eq!(native_3035.epsg, 3035);
        assert!(native_3035.latitude_first);
    }

    #[tokio::test]
    async fn handle_cog_wms_getcapabilities_supports_130_111_wmtver_formats_and_etag() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create(4326, [-10.0, -5.0, 10.0, 5.0], 1, SampleType::Uint8, &[42.0; 16], 4, 4);
        let url = tif.url();

        // 1.3.0 default content type is text/xml.
        let q130 = format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=1.3.0&url={url}");
        let pq = parse_query(Some(&q130));
        let resp = handle_cog_wms(&engine, "http://example.test", &q130, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "text/xml");
        let xml = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert!(xml.contains("<WMS_Capabilities"));
        assert!(xml.contains("<Name>cog</Name>"));

        // Wildcard If-None-Match returns 304 Not Modified.
        let resp_304 = handle_cog_wms(&engine, "http://example.test", &q130, &pq, Some("*")).await;
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);

        // 1.3.0 FORMAT=application/xml -> application/xml; unsupported FORMAT -> text/xml fallback.
        let q_app_xml = format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=1.3.0&FORMAT=application/xml&url={url}");
        let pq = parse_query(Some(&q_app_xml));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_app_xml, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "application/xml");

        let q_fallback = format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=1.3.0&FORMAT=text/plain&url={url}");
        let pq = parse_query(Some(&q_fallback));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_fallback, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "text/xml");

        // 1.1.1 returns application/vnd.ogc.wms_xml with WMT_MS_Capabilities.
        let q111 = format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=1.1.1&url={url}");
        let pq = parse_query(Some(&q111));
        let resp = handle_cog_wms(&engine, "http://example.test", &q111, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "application/vnd.ogc.wms_xml");
        let xml111 = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert!(xml111.contains("<WMT_MS_Capabilities"));

        // WMS 1.0.0 deprecated form REQUEST=capabilities + WMTVER=1.1.1 without SERVICE=WMS.
        let q100 = format!("REQUEST=capabilities&WMTVER=1.1.1&url={url}");
        let pq = parse_query(Some(&q100));
        let resp = handle_cog_wms(&engine, "http://example.test", &q100, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "application/vnd.ogc.wms_xml");

        // VERSION takes precedence over WMTVER when both are supplied.
        let q_both = format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=1.3.0&WMTVER=1.1.1&url={url}");
        let pq = parse_query(Some(&q_both));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_both, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "text/xml");

        // Invalid VERSION returns 400 ServiceException.
        let q_bad_ver = format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=bad&url={url}");
        let pq = parse_query(Some(&q_bad_ver));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_bad_ver, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn handle_cog_wms_getmap_renders_png_geotiff_opaque_transparent_and_blank_oob() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create(4326, [0.0, 0.0, 10.0, 10.0], 1, SampleType::Uint8, &[120.0; 16], 4, 4);
        let url = tif.url();

        // 1.3.0 opaque PNG with custom BGCOLOR and geo headers.
        let q_png = format!(
            "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=8&HEIGHT=8&FORMAT=image/png&BGCOLOR=0x112233&url={url}"
        );
        let pq = parse_query(Some(&q_png));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_png, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");
        assert_eq!(resp.headers().get("content-bbox").unwrap(), "0,0,10,10");
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 1.3.0 transparent PNG.
        let q_trans = format!(
            "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=8&HEIGHT=8&FORMAT=image/png&TRANSPARENT=TRUE&url={url}"
        );
        let pq = parse_query(Some(&q_trans));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_trans, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");

        // 1.3.0 GeoTIFF returns exact MIME type "image/tiff" (WMS 1.3.0 §6.10).
        let q_tiff = format!(
            "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=8&HEIGHT=8&FORMAT=image/tiff&url={url}"
        );
        let pq = parse_query(Some(&q_tiff));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_tiff, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/tiff");
        let tiff_bytes = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(tiff_bytes.starts_with(b"II*\0") || tiff_bytes.starts_with(b"MM\0*"));

        // WMS 1.1.1 deprecated REQUEST=map with SRS=EPSG:4326.
        let q_111 = format!(
            "REQUEST=map&VERSION=1.1.1&LAYERS=cog&STYLES=&SRS=EPSG:4326&BBOX=0,0,10,10&WIDTH=8&HEIGHT=8&FORMAT=image/png&url={url}"
        );
        let pq = parse_query(Some(&q_111));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_111, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");

        // Out-of-bounds BBOX returns a 200 blank PNG and a 200 blank GeoTIFF.
        let q_oob_png = format!(
            "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=50,50,60,60&WIDTH=8&HEIGHT=8&FORMAT=image/png&url={url}"
        );
        let pq = parse_query(Some(&q_oob_png));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_oob_png, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");
        let oob_png = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(oob_png.starts_with(b"\x89PNG\r\n\x1a\n"));

        let q_oob_tiff = format!(
            "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=50,50,60,60&WIDTH=4&HEIGHT=4&FORMAT=image/tiff&url={url}"
        );
        let pq = parse_query(Some(&q_oob_tiff));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_oob_tiff, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/tiff");

        // Unoffered CRS returns 400 with InvalidCRS (1.3.0) or InvalidSRS (1.1.1).
        let q_unoffered = format!(
            "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=EPSG:32610&BBOX=500000,4100000,504000,4104000&WIDTH=8&HEIGHT=8&FORMAT=image/png&url={url}"
        );
        let pq = parse_query(Some(&q_unoffered));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_unoffered, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(std::str::from_utf8(&body).unwrap().contains("code=\"InvalidCRS\""));

        // Invalid VERSION on GetMap returns 400 ServiceException.
        let q_bad_ver = format!(
            "REQUEST=GetMap&VERSION=nope&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=8&HEIGHT=8&FORMAT=image/png&url={url}"
        );
        let pq = parse_query(Some(&q_bad_ver));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_bad_ver, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn handle_cog_wms_getfeatureinfo_returns_pixel_values_expressions_and_oob_nans() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let tif = TempTif::create(4326, [0.0, 0.0, 10.0, 10.0], 1, SampleType::Uint8, &[42.0; 16], 4, 4);
        let url = tif.url();
        let info_fmt = WMS_INFO_FORMATS[0];

        // 1.3.0 GetFeatureInfo inside dataset bounds returns exact pixel value.
        let q130 = format!(
            "REQUEST=GetFeatureInfo&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=4&HEIGHT=4&FORMAT=image/png&QUERY_LAYERS=cog&INFO_FORMAT={info_fmt}&I=1&J=1&url={url}"
        );
        let pq = parse_query(Some(&q130));
        let resp = handle_cog_wms(&engine, "http://example.test", &q130, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), info_fmt);
        let body = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert_eq!(body, "42");

        // 1.1.1 GetFeatureInfo with omitted INFO_FORMAT defaults to WMS_INFO_FORMATS[0].
        let q111 = format!(
            "REQUEST=GetFeatureInfo&VERSION=1.1.1&LAYERS=cog&STYLES=&SRS=EPSG:4326&BBOX=0,0,10,10&WIDTH=4&HEIGHT=4&FORMAT=image/png&QUERY_LAYERS=cog&X=1&Y=1&url={url}"
        );
        let pq = parse_query(Some(&q111));
        let resp = handle_cog_wms(&engine, "http://example.test", &q111, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), info_fmt);
        let body = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert_eq!(body, "42");

        // Expression with two bands formats as Float64.
        let q_expr = format!(
            "REQUEST=GetFeatureInfo&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=4&HEIGHT=4&FORMAT=image/png&QUERY_LAYERS=cog&INFO_FORMAT={info_fmt}&I=1&J=1&expression=b1;b1*2&url={url}"
        );
        let pq = parse_query(Some(&q_expr));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_expr, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert_eq!(body, "42.0,84.0");

        // Outside dataset bounds returns "nan" for 1-band and "nan,nan" for 2-part expression.
        let q_oob = format!(
            "REQUEST=GetFeatureInfo&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=50,50,60,60&WIDTH=4&HEIGHT=4&FORMAT=image/png&QUERY_LAYERS=cog&INFO_FORMAT={info_fmt}&I=1&J=1&url={url}"
        );
        let pq = parse_query(Some(&q_oob));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_oob, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert_eq!(body, "nan");

        let q_oob_expr = format!("{q_oob}&expression=b1;b1*2");
        let pq = parse_query(Some(&q_oob_expr));
        let resp = handle_cog_wms(&engine, "http://example.test", &q_oob_expr, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert_eq!(body, "nan,nan");
    }
}
