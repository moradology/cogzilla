//! OGC WMS 1.1.1 / 1.3.0 (`GET /cog/wms`) `GetCapabilities`, `GetMap` and `GetFeatureInfo` handler.

use std::sync::Arc;

use bytes::Bytes;
use hyper::StatusCode;

use crate::engine::TileEngine;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::bbox::{BboxRenderRequest, render_bbox_with_request};
use cogzilla_tiler::encode::encode_rgba_output;

use super::{Resp, parse_coord_crs_with_epsg, query_key};
use crate::http::array_resolve::{geotiff_stage_options, try_finalize_image_output};
use crate::http::band_request::{apply_unscale_cogs, resolve_resample};
use crate::http::format::{
    data_band_count, geotiff_render_format, wants_scientific_jxl, widest_sample_type,
};
use crate::http::geo::cog_native_epsg_and_bounds;
use crate::http::parsing::{parse_bbox4, percent_decode, resolve_input_bbox};
use crate::http::query::ParsedQuery;
use crate::http::query::parse_bool_encoded as parse_bool_param;
use crate::http::request_helpers::{
    open_query_urls, open_query_urls_exact, plain_resp, resolve_custom_lut,
};
use crate::http::responses::{attach_geo_headers, to_http_response};

#[cfg(test)]
pub(super) use crate::api::wms::parse_wms_format;
#[cfg(test)]
pub(super) use crate::api::wms::validate_wms_layers;
pub(super) use crate::api::wms::{
    WMS_COG_LAYER, WMS_INFO_FORMATS, WmsLayer, WmsNativeCrs, WmsVersion, build_wms_capabilities,
    build_wms_layer_capabilities, build_wms_service_exception, negotiate_wms_version,
    parse_wms_format_with_quality, validate_wms_layer_names, wms_layer_crs,
    wms_projected_crs_is_northing_first,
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
        Self {
            code: None,
            message: message.into(),
        }
    }

    fn coded(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code: Some(code),
            message: message.into(),
        }
    }

    fn report(&self, version: WmsVersion) -> WmsOutcome {
        let (xml, ct) = build_wms_service_exception(self.code, &self.message, version);
        WmsOutcome::ServiceException(xml, ct)
    }
}

/// The WMS protocol parameters of a request, as sent (keys case-insensitive).
#[derive(Default)]
pub(super) struct WmsParams {
    pub(super) request: Option<String>,
    pub(super) version: Option<String>,
    pub(super) wmtver: Option<String>,
    pub(super) service: Option<String>,
    pub(super) layers: Option<String>,
    pub(super) styles: Option<String>,
    pub(super) srs: Option<String>,
    pub(super) crs: Option<String>,
    pub(super) bbox: Option<String>,
    pub(super) width: Option<String>,
    pub(super) height: Option<String>,
    pub(super) format: Option<String>,
    pub(super) transparent: Option<String>,
    pub(super) bgcolor: Option<String>,
    pub(super) query_layers: Option<String>,
    pub(super) info_format: Option<String>,
    /// The point of GetFeatureInfo: I and J in WMS 1.3.0, X and Y in WMS 1.1.1.
    pub(super) i: Option<String>,
    pub(super) j: Option<String>,
    pub(super) x: Option<String>,
    pub(super) y: Option<String>,
    pub(super) time: Option<String>,
    pub(super) elevation: Option<String>,
}

impl WmsParams {
    pub(super) fn parse(raw_query: &str) -> Self {
        let mut p = Self::default();
        for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            let slot = match query_key(k).to_ascii_lowercase().as_str() {
                "request" => {
                    p.request = Some(percent_decode(v).trim().to_ascii_lowercase());
                    continue;
                }
                "version" => {
                    p.version = Some(percent_decode(v).trim().to_string());
                    continue;
                }
                "wmtver" => {
                    p.wmtver = Some(percent_decode(v).trim().to_string());
                    continue;
                }
                "service" => &mut p.service,
                "layers" => &mut p.layers,
                "styles" => &mut p.styles,
                "srs" => &mut p.srs,
                "crs" => &mut p.crs,
                "bbox" => &mut p.bbox,
                "width" => &mut p.width,
                "height" => &mut p.height,
                "format" | "f" => &mut p.format,
                "transparent" => &mut p.transparent,
                "bgcolor" => &mut p.bgcolor,
                "query_layers" => &mut p.query_layers,
                "info_format" => &mut p.info_format,
                "i" => &mut p.i,
                "j" => &mut p.j,
                "x" => &mut p.x,
                "y" => &mut p.y,
                "time" => &mut p.time,
                "elevation" => &mut p.elevation,
                _ => continue,
            };
            *slot = Some(percent_decode(v));
        }
        p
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

/// A request that is valid by the WMS standard, checked before any dataset is opened.
enum WmsCall {
    Capabilities {
        version: WmsVersion,
        content_type: &'static str,
    },
    Map {
        version: WmsVersion,
        request: Box<GetMapRequest>,
        feature_info: Option<FeatureInfoPoint>,
    },
}

/// Check a WMS request against the standard for a service whose one layer is `layer`. An `Err`
/// is the service exception report the request gets.
fn classify_wms_request(
    p: &WmsParams,
    layer: &str,
    webp_quality: Option<f32>,
    jpeg_quality: u8,
    jxl_quality: Option<f32>,
    quality_lossless: bool,
) -> Result<WmsCall, WmsOutcome> {
    // WMS 1.1.1 §7.1.3.1: WMS 1.0.0 named the parameter WMTVER, a later server accepts either
    // form, and VERSION takes precedence when both are given.
    let wms_version = p.version.clone().or_else(|| p.wmtver.clone());
    // The version a report is written for when the request's own cannot be used: the one it
    // names if that is a version number, else 1.1.1 for a request that names its reference
    // system the 1.1.1 way (SRS and no CRS), else 1.3.0.
    let report_as = match wms_version
        .as_deref()
        .filter(|v| !v.is_empty())
        .map(|v| negotiate_wms_version(Some(v)))
    {
        Some(Ok(version)) => version,
        _ if p.crs.is_none() && p.srs.is_some() => WmsVersion::V1_1_1,
        _ => WmsVersion::V1_3_0,
    };
    match p.request.as_deref() {
        // WMS 1.1.1 §7.1.3.3: the WMS 1.0.0 value "capabilities" is deprecated, "but for
        // backwards compatibility a post-1.0.0 server shall accept either form without issuing
        // a Service Exception". §7.2.3.2 says "should" of the 1.0.0 value "map".
        Some(request @ ("getcapabilities" | "capabilities")) => {
            // SERVICE=WMS is mandatory in GetCapabilities (WMS 1.3.0 Table 3, WMS 1.1.1 Table 4).
            // The 1.0.0 request had no such parameter, so its form may leave it out.
            let service = p.service.as_deref().map(str::trim);
            if service != Some("WMS") && !(request == "capabilities" && service.is_none()) {
                return Err(
                    WmsFault::uncoded("WMS GetCapabilities requires SERVICE=WMS").report(report_as),
                );
            }
            let version = negotiate_wms_version(wms_version.as_deref())
                .map_err(|e| WmsFault::uncoded(fault_text(&e)).report(report_as))?;
            // WMS 1.1.1 §6.5.3 gives its capabilities document a MIME type of its own, and §6.6
            // has the server return it. WMS 1.3.0 §7.2.3.1: the default is text/xml, FORMAT may
            // ask for another advertised format, and an unsupported one gets the default.
            let content_type = match version {
                WmsVersion::V1_1_1 => "application/vnd.ogc.wms_xml",
                WmsVersion::V1_3_0
                    if p.format.as_deref().map(str::trim) == Some("application/xml") =>
                {
                    "application/xml"
                }
                WmsVersion::V1_3_0 => "text/xml",
            };
            Ok(WmsCall::Capabilities {
                version,
                content_type,
            })
        }
        Some(request @ ("getmap" | "map" | "getfeatureinfo")) => {
            let operation = if request == "getfeatureinfo" {
                "GetFeatureInfo"
            } else {
                "GetMap"
            };
            // VERSION is mandatory in GetMap (WMS 1.3.0 §6.2.4 and Table 8, WMS 1.1.1 Table 8)
            // and in GetFeatureInfo (Table 9 of both). Without it the report is written for
            // 1.3.0, or for 1.1.1 when the request names its reference system the 1.1.1 way
            // (SRS and no CRS).
            let Some(version) = wms_version.as_deref().filter(|v| !v.is_empty()) else {
                return Err(WmsFault::uncoded(format!(
                    "WMS {operation} requires VERSION (1.3.0 or 1.1.1)"
                ))
                .report(report_as));
            };
            let wms_ver = negotiate_wms_version(Some(version))
                .map_err(|e| WmsFault::uncoded(fault_text(&e)).report(report_as))?;
            let is_wms_130 = wms_ver == WmsVersion::V1_3_0;
            // Everything the standard makes invalid in the request itself is checked here, before
            // the dataset is opened, and answered with a service exception report.
            let request = parse_getmap_request_for(
                &GetMapParams {
                    is_wms_130,
                    layers: p.layers.as_deref(),
                    styles: p.styles.as_deref(),
                    // The reference system is CRS in 1.3.0 (Table 8) and SRS in 1.1.1 (Table 8).
                    crs: if is_wms_130 {
                        p.crs.as_deref()
                    } else {
                        p.srs.as_deref()
                    },
                    bbox: p.bbox.as_deref(),
                    width: p.width.as_deref(),
                    height: p.height.as_deref(),
                    format: p.format.as_deref(),
                    transparent: p.transparent.as_deref(),
                    bgcolor: p.bgcolor.as_deref(),
                    webp_quality,
                    jpeg_quality,
                    jxl_quality,
                    quality_lossless,
                },
                layer,
            )
            .map_err(|fault| fault.report(wms_ver))?;
            // GetFeatureInfo repeats the map request ("map request part", Table 9) and adds
            // its own parameters; they too are checked before the dataset is opened.
            let feature_info = if operation == "GetFeatureInfo" {
                let (column, row) = if is_wms_130 {
                    (("I", &p.i), ("J", &p.j))
                } else {
                    (("X", &p.x), ("Y", &p.y))
                };
                let point = parse_feature_info_request_for(
                    &FeatureInfoParams {
                        is_wms_130,
                        query_layers: p.query_layers.as_deref(),
                        info_format: p.info_format.as_deref(),
                        column: (column.0, column.1.as_deref()),
                        row: (row.0, row.1.as_deref()),
                        width: request.out_w,
                        height: request.out_h,
                    },
                    layer,
                )
                .map_err(|fault| fault.report(wms_ver))?;
                Some(point)
            } else {
                None
            };
            Ok(WmsCall::Map {
                version: wms_ver,
                request: Box::new(request),
                feature_info,
            })
        }
        Some(other) => Err(WmsFault::uncoded(format!(
            "unsupported WMS REQUEST '{other}' (use GetCapabilities, GetMap or GetFeatureInfo)"
        ))
        .report(report_as)),
        None => Err(WmsFault::uncoded(
            "WMS requires REQUEST=GetCapabilities, GetMap or GetFeatureInfo",
        )
        .report(report_as)),
    }
}

async fn handle_cog_wms_inner(
    engine: &Arc<TileEngine>,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<WmsOutcome, TilerError> {
    let (wms_ver, request, feature_info) = match classify_wms_request(
        &WmsParams::parse(raw_query),
        WMS_COG_LAYER,
        pq.webp_quality,
        pq.jpeg_quality,
        pq.jxl_quality,
        pq.quality_lossless,
    ) {
        Err(report) => return Ok(report),
        Ok(WmsCall::Capabilities {
            version,
            content_type,
        }) => {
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
            let xml = build_wms_capabilities(
                host,
                raw_query,
                bounds.to_unwrapped_bounds().to_array(),
                native,
                version,
            );
            return Ok(WmsOutcome::Payload(Bytes::from(xml), content_type));
        }
        Ok(WmsCall::Map {
            version,
            request,
            feature_info,
        }) => (version, *request, feature_info),
    };
    {
        {
            let GetMapRequest {
                bbox,
                dst_crs,
                dst_epsg,
                is_crs84,
                out_w,
                out_h,
                fmt,
                ct,
                transparent: wms_transparent,
                bgcolor,
                crs_name,
            } = request;
            let cogs =
                open_query_urls_exact(engine, &pq.urls, pq.nodata, pq.nodata_i64, pq.nodata_u64)
                    .await?;
            if let Err(fault) = check_crs_is_offered(&crs_name, &cogs[0], wms_ver) {
                return Ok(fault.report(wms_ver));
            }
            if let Some(FeatureInfoPoint {
                column,
                row,
                info_format,
            }) = feature_info
            {
                // "The point (I,J) represents the centre of the indicated pixel." (WMS 1.3.0
                // §7.4.3.7) I grows to the right from the west edge, J downward from the north.
                let x =
                    bbox[0] + (f64::from(column) + 0.5) * (bbox[2] - bbox[0]) / f64::from(out_w);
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
                let point = match super::cog::cog_point_json(
                    engine,
                    pq,
                    cogs,
                    (x, y),
                    Some(&dst_crs),
                )
                .await
                {
                    Ok(json) => json,
                    Err(TilerError::OutOfBounds(_)) => {
                        serde_json::json!({ "values": vec![serde_json::Value::Null; bands.max(1)] })
                    }
                    Err(TilerError::NotFound(why)) if why.contains("is outside dataset bounds") => {
                        serde_json::json!({ "values": vec![serde_json::Value::Null; bands.max(1)] })
                    }
                    Err(e) => return Err(e),
                };
                let body =
                    feature_info_body(&point, kind, info_format, dst_crs.to_lonlat_deg(x, y));
                return Ok(WmsOutcome::Payload(Bytes::from(body), info_format));
            }
            let full = cogs[0].index.full_res();
            let db = if cogs.len() > 1 {
                cogs.len() as u16
            } else {
                data_band_count(full)
            };
            let st = widest_sample_type(&cogs);
            let mut pq_wms = pq.clone();
            let mut bands = crate::http::ogc::build_resolved_style_for_output(
                engine,
                &mut pq_wms,
                &cogs,
                &crate::http::ogc::OutputStyleSpec {
                    slot_bands: None,
                    default_bands: db,
                    sample_type: st,
                    fmt,
                    ct,
                },
            )
            .await?;
            let pq = &pq_wms;
            let jxl_kind = wants_scientific_jxl(fmt, ct, pq, Some(&cogs[0]), &bands, st)?;
            let fmt =
                geotiff_render_format(fmt, ct, pq, Some(&cogs[0]), &bands, st, cogs.len() == 1);
            // "The default value is FALSE if this parameter is absent from the request. ... When
            // TRANSPARENT is set to FALSE, non-data pixels shall be set to the value of BGCOLOR"
            // (WMS 1.3.0 §7.3.3.9, WMS 1.1.1 §7.2.3.9). That is said of pictures (§6.6: "a
            // rectangular pixel array", PNG, JPEG, TIFF and the like). A GeoTIFF of sample
            // values has no colour to give a pixel, and keeps its nodata and mask as before.
            let picture = matches!(
                fmt,
                OutputFormat::Png
                    | OutputFormat::Webp { .. }
                    | OutputFormat::Avif { .. }
                    | OutputFormat::Jxl { .. }
                    | OutputFormat::Jpeg { .. }
                    | OutputFormat::RawRgba
            );
            let opaque = picture && !wms_transparent.unwrap_or(false);
            let return_mask = if picture {
                !opaque
            } else {
                wms_transparent.unwrap_or(pq.return_mask)
            };
            // An opaque map is drawn masked, so that the pixels without data are known, and
            // laid on the background before it is encoded.
            let (render_fmt, render_mask) = if opaque {
                (OutputFormat::RawRgba, true)
            } else {
                (fmt, return_mask)
            };
            if pq.unscale {
                apply_unscale_cogs(&mut bands, &cogs, None);
            }
            let custom_lut = resolve_custom_lut(pq, &cogs[0], &bands)?;
            let cf = pq.parse_color_formula()?;
            let resample = resolve_resample(Some(engine), pq, Some(&cogs[0]), dst_epsg);
            let rendered = render_bbox_with_request(
                &engine.tiler,
                &cogs,
                &BboxRenderRequest::new(bbox, out_w, out_h, &bands, render_fmt)
                    .dst_crs(&dst_crs)
                    .resample(resample)
                    .nodata(super::cog::effective_nodata_override(&cogs, pq.nodata))
                    .styling(custom_lut.as_ref(), cf.as_ref())
                    .return_mask(render_mask)
                    .unscale(pq.unscale)
                    .ortho(&pq.ortho_options()),
            )
            .await;
            // "If a request contains a BBOX whose area does not overlap at all with the
            // <BoundingBox> element in the service metadata for the requested layer, the server
            // shall return empty content (that is, a blank map ...) for that map." (WMS 1.3.0
            // §7.3.3.6; WMS 1.1.1 §6.5.6 says "should".) The renderer refuses such a box.
            let rendered = match rendered {
                Ok(data) => Some(data),
                Err(TilerError::OutOfBounds(_)) => None,
                Err(TilerError::NotFound(why)) if why.contains("is outside dataset bounds") => None,
                Err(e) => return Err(e),
            };
            let pixels = out_w as usize * out_h as usize;
            let (data, fmt) = match rendered {
                Some(data) if !opaque => (data, fmt),
                // An opaque map, or a blank picture: RGBA pixels, clear where there is no data.
                rendered if picture => {
                    let mut rgba = rendered.map_or_else(|| vec![0u8; pixels * 4], Vec::from);
                    if rgba.len() != pixels * 4 {
                        return Err(TilerError::NotImplemented("an opaque WMS map of this style (not an RGBA picture of the requested size)".into()));
                    }
                    if opaque {
                        lay_on_background(&mut rgba, bgcolor);
                    }
                    match fmt {
                        OutputFormat::RawRgba => (Bytes::from(rgba), fmt),
                        _ => (
                            encode_rgba_output(out_w as usize, out_h as usize, &rgba, fmt, !opaque),
                            fmt,
                        ),
                    }
                }
                // A blank GeoTIFF of sample values: every sample is no data.
                _ => {
                    let out_nb = bands.output_bands().max(1);
                    let samples = pixels * out_nb;
                    if matches!(fmt, OutputFormat::RawF64) {
                        (Bytes::from(f64::NAN.to_le_bytes().repeat(samples)), fmt)
                    } else if matches!(fmt, OutputFormat::Npy) {
                        let raw = Bytes::from(f32::NAN.to_le_bytes().repeat(samples));
                        (
                            cogzilla_tiler::wrap_raw_f32_as_npy_with_mask(
                                raw,
                                out_nb,
                                out_h,
                                out_w,
                                return_mask,
                            ),
                            OutputFormat::Npy,
                        )
                    } else {
                        (
                            Bytes::from(f32::NAN.to_le_bytes().repeat(samples)),
                            OutputFormat::RawF32,
                        )
                    }
                }
            };
            let (data, ct) = try_finalize_image_output(
                data,
                ct,
                fmt,
                jxl_kind,
                false,
                out_w,
                out_h,
                bbox,
                dst_epsg,
                pq.jpeg_quality,
                return_mask,
                geotiff_stage_options(pq, fmt, ct, false),
            )?;
            *geo_meta = Some((bbox, Some(dst_epsg), is_crs84));
            // "the Content-type header of the response shall be exactly the MIME type given in
            // the valid request" (WMS 1.3.0 §6.10, WMS 1.1.1 §6.6): the GeoTIFF the other routes
            // label `image/tiff; application=geotiff` is the `image/tiff` this one advertises.
            let ct = if ct.starts_with("image/tiff") {
                "image/tiff"
            } else {
                ct
            };
            Ok(WmsOutcome::Payload(data, ct))
        }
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
fn wms_native_crs(cog: &cogzilla_tiler::OpenedCog) -> Option<WmsNativeCrs> {
    let (native_epsg, native_bounds) = cog_native_epsg_and_bounds(cog);
    native_epsg
        .filter(|_| cog.index.full_res().gcp_poly.is_none())
        .and_then(|epsg| {
            let (model, _) = parse_coord_crs_with_epsg(&format!("EPSG:{epsg}")).ok()?;
            let [x0, y0, x1, y1] = native_bounds;
            let has_area = native_bounds.iter().all(|v| v.is_finite()) && x0 < x1 && y0 < y1;
            has_area.then_some(WmsNativeCrs {
                epsg,
                bounds: native_bounds,
                latitude_first: model.is_geographic() || wms_projected_crs_is_northing_first(epsg),
            })
        })
}

/// "If a request contains a CRS not offered by a particular server, the server shall throw a
/// service exception (code = "InvalidCRS")." (WMS 1.3.0 §7.3.3.5) WMS 1.1.1 §6.5.5: "If a
/// request contains an SRS not offered by a particular server, the server shall throw a Service
/// Exception (code = "InvalidSRS")." What the layer offers is what its capabilities list.
fn check_crs_is_offered(
    requested: &str,
    cog: &cogzilla_tiler::OpenedCog,
    version: WmsVersion,
) -> Result<(), WmsFault> {
    check_crs_in(
        requested,
        &wms_layer_crs(wms_native_crs(cog), version),
        version,
    )
}

/// [`check_crs_is_offered`] against a given list of offered CRSs.
fn check_crs_in(requested: &str, offered: &[String], version: WmsVersion) -> Result<(), WmsFault> {
    if offered
        .iter()
        .any(|crs| crs.eq_ignore_ascii_case(requested.trim()))
    {
        return Ok(());
    }
    let (name, code) = match version {
        WmsVersion::V1_3_0 => ("CRS", "InvalidCRS"),
        WmsVersion::V1_1_1 => ("SRS", "InvalidSRS"),
    };
    Err(WmsFault::coded(
        code,
        format!(
            "the layer does not offer {name} '{}' (it offers {})",
            requested.trim(),
            offered.join(", ")
        ),
    ))
}

/// An error's text for a service exception, without the prefix its type prints for JSON bodies.
fn fault_text(error: &impl std::fmt::Display) -> String {
    let text = error.to_string();
    text.strip_prefix("invalid request: ")
        .map(str::to_string)
        .unwrap_or(text)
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
#[cfg(test)]
fn parse_feature_info_request(p: &FeatureInfoParams<'_>) -> Result<FeatureInfoPoint, WmsFault> {
    parse_feature_info_request_for(p, WMS_COG_LAYER)
}

fn parse_feature_info_request_for(
    p: &FeatureInfoParams<'_>,
    layer: &str,
) -> Result<FeatureInfoPoint, WmsFault> {
    // "This parameter shall contain at least one layer name ... If any layer in the
    // QUERY_LAYERS parameter is not defined in the service metadata of the WMS, the server
    // shall issue a service exception (code = LayerNotDefined)." (1.3.0 §7.4.3.4) The one
    // layer is declared queryable, so LayerNotQueryable (§7.2.4.7.2) has no case to answer.
    let query_layers = p
        .query_layers
        .filter(|layers| !layers.trim().is_empty())
        .ok_or_else(|| {
            WmsFault::uncoded(format!(
                "WMS GetFeatureInfo requires QUERY_LAYERS (available layer: {layer})"
            ))
        })?;
    validate_wms_layer_names(Some(query_layers), layer)
        .map_err(|msg| WmsFault::coded("LayerNotDefined", msg))?;
    // INFO_FORMAT is mandatory in WMS 1.3.0 (Table 9) and optional in WMS 1.1.1 (Table 9),
    // where its absence gets the format the capabilities list first. "If the request
    // specifies a format not supported by the server, the server shall issue a service
    // exception (code = InvalidFormat)." (1.3.0 §7.4.3.5)
    let info_format = match p
        .info_format
        .map(str::trim)
        .filter(|format| !format.is_empty())
    {
        Some(asked) => *WMS_INFO_FORMATS
            .iter()
            .find(|offered| **offered == asked)
            .ok_or_else(|| {
                WmsFault::coded(
                    "InvalidFormat",
                    format!(
                        "unsupported WMS INFO_FORMAT '{asked}' (use {})",
                        WMS_INFO_FORMATS.join(", ")
                    ),
                )
            })?,
        None if p.is_wms_130 => {
            return Err(WmsFault::uncoded("WMS GetFeatureInfo requires INFO_FORMAT"));
        }
        None => WMS_INFO_FORMATS[0],
    };
    // "the value of I shall be between 0 and the maximum value of the i axis; the value of J
    // shall be between 0 and the maximum value of the j axis ... If the value of I or of J is
    // invalid, the server shall issue a service exception (code = InvalidPoint)." (1.3.0
    // §7.4.3.7) WMS 1.1.1 has X and Y "within the borders of the WIDTH and HEIGHT parameters"
    // (§7.3.3.8) and no code for a point outside them.
    let pixel = |(name, raw): (&str, Option<&str>), size: u32| -> Result<u32, WmsFault> {
        let raw =
            raw.ok_or_else(|| WmsFault::uncoded(format!("WMS GetFeatureInfo requires {name}")))?;
        raw.trim()
            .parse::<u32>()
            .ok()
            .filter(|v| *v < size)
            .ok_or_else(|| {
                let message = format!(
                    "invalid WMS {name} '{raw}' (an integer from 0 to {})",
                    size - 1
                );
                if p.is_wms_130 {
                    WmsFault::coded("InvalidPoint", message)
                } else {
                    WmsFault::uncoded(message)
                }
            })
    };
    Ok(FeatureInfoPoint {
        column: pixel(p.column, p.width)?,
        row: pixel(p.row, p.height)?,
        info_format,
    })
}

/// The body of a GetFeatureInfo answer: the values of the point, one per band, separated by
/// commas, as TiTiler's WMS writes them (`str` of each NumPy scalar): an integer for an
/// integer dataset, the shortest text of the float otherwise, `nan` for a band without data.
fn feature_info_text(point: &serde_json::Value, kind: SampleType) -> String {
    let values = point
        .get("values")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or_default();
    let text = |value: &serde_json::Value| -> String {
        if value.is_i64() || value.is_u64() {
            return value.to_string();
        }
        let Some(v) = value.as_f64() else {
            return "nan".to_string();
        };
        let float = |text: String| {
            if text.contains(['.', 'e', 'n', 'i']) {
                text
            } else {
                format!("{text}.0")
            }
        };
        match kind {
            SampleType::Float16 | SampleType::Float32 | SampleType::CFloat32 => {
                float((v as f32).to_string())
            }
            SampleType::Float64 | SampleType::CFloat64 => float(v.to_string()),
            _ if v.fract() == 0.0 && v.abs() < 9.0e15 => format!("{}", v as i64),
            _ => float(v.to_string()),
        }
    };
    values.iter().map(text).collect::<Vec<_>>().join(",")
}

/// The body of a GetFeatureInfo answer in `info_format`: the values as text (see
/// [`feature_info_text`]), or for JSON a GeoJSON FeatureCollection with one Point feature at
/// `at` (in the request CRS) whose properties are the point answer's fields.
/// `at` is the sampled pixel centre as WGS84 `(lon, lat)` degrees (RFC 7946 §4).
fn feature_info_body(
    point: &serde_json::Value,
    kind: SampleType,
    info_format: &str,
    at: (f64, f64),
) -> String {
    if !info_format.contains("json") {
        return feature_info_text(point, kind);
    }
    let mut properties = point.as_object().cloned().unwrap_or_default();
    properties.remove("coordinates");
    serde_json::json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": { "type": "Point", "coordinates": [at.0, at.1] },
            "properties": properties,
        }],
    })
    .to_string()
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
    jxl_quality: Option<f32>,
    quality_lossless: bool,
}

/// A GetMap request that is valid by the standard.
struct GetMapRequest {
    /// The box in `dst_crs`, east or longitude first.
    bbox: [f64; 4],
    dst_crs: cogzilla_tiler::CrsModel,
    dst_epsg: u16,
    is_crs84: bool,
    out_w: u32,
    out_h: u32,
    fmt: cogzilla_tiler::OutputFormat,
    ct: &'static str,
    transparent: Option<bool>,
    /// The background of an opaque map.
    bgcolor: [u8; 3],
    /// The reference system as the request names it.
    crs_name: String,
}

/// Check a GetMap request against WMS 1.3.0 §7.3.3 / WMS 1.1.1 §7.2.3. An `Err` is a request
/// the standard calls invalid, with the exception code the standard gives that case, if any.
#[cfg(test)]
fn parse_getmap_request(p: &GetMapParams<'_>) -> Result<GetMapRequest, WmsFault> {
    parse_getmap_request_for(p, WMS_COG_LAYER)
}

fn parse_getmap_request_for(p: &GetMapParams<'_>, layer: &str) -> Result<GetMapRequest, WmsFault> {
    validate_wms_layer_names(p.layers, layer)
        .map_err(|msg| WmsFault::coded("LayerNotDefined", msg))?;
    // "A server shall throw a service exception (code = StyleNotDefined) if an unadvertised
    // Style is requested. A client may request the default Style using a null value (as in
    // "STYLES=")." (1.3.0 §7.3.3.4) The layer advertises no named style.
    let styles = p.styles.ok_or_else(|| {
        WmsFault::uncoded("WMS GetMap requires STYLES (STYLES= asks for the default style)")
    })?;
    if let Some(named) = styles
        .split(',')
        .map(str::trim)
        .find(|style| !style.is_empty())
    {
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
    let (dst_crs, dst_epsg) = parse_coord_crs_with_epsg(crs_str).map_err(|e| {
        WmsFault::coded(
            if p.is_wms_130 {
                "InvalidCRS"
            } else {
                "InvalidSRS"
            },
            e,
        )
    })?;
    let crs_lower = crs_str.trim().to_ascii_lowercase();
    let is_crs84 = crs_lower == "crs:84"
        || crs_lower == "crs84"
        || crs_lower.ends_with(":crs84")
        || crs_lower.ends_with("/crs84");
    let bbox_str = p
        .bbox
        .ok_or_else(|| WmsFault::uncoded("WMS GetMap requires BBOX=minx,miny,maxx,maxy"))?;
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
    if p.is_wms_130
        && ((dst_crs.is_geographic() && !is_crs84)
            || u16::try_from(dst_epsg).is_ok_and(wms_projected_crs_is_northing_first))
    {
        bbox = [bbox[1], bbox[0], bbox[3], bbox[2]];
    }
    let bbox =
        resolve_input_bbox(bbox, Some(&dst_crs)).map_err(|e| WmsFault::uncoded(fault_text(&e)))?;
    let dim = |raw: Option<&str>, name: &str| -> Result<u32, WmsFault> {
        let s = raw.ok_or_else(|| WmsFault::uncoded(format!("WMS GetMap requires {name}")))?;
        let n = s
            .trim()
            .parse::<u32>()
            .map_err(|_| WmsFault::uncoded(format!("invalid WMS {name} '{s}'")))?;
        if !(1..=4096).contains(&n) {
            return Err(WmsFault::uncoded(format!(
                "WMS {name} must be between 1 and 4096 (got {n})"
            )));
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
    let (fmt, ct) = parse_wms_format_with_quality(
        Some(format),
        p.webp_quality,
        p.jpeg_quality,
        p.jxl_quality,
        p.quality_lossless,
    )
    .map_err(|e| WmsFault::coded("InvalidFormat", fault_text(&e)))?;
    let transparent = match p.transparent {
        None => None,
        Some(raw) => Some(parse_bool_param(raw.trim()).ok_or_else(|| {
            WmsFault::uncoded(format!(
                "invalid WMS TRANSPARENT '{raw}' (expected TRUE or FALSE)"
            ))
        })?),
    };
    let bgcolor = match p.bgcolor {
        None => WMS_DEFAULT_BGCOLOR,
        Some(raw) => parse_bgcolor(raw).ok_or_else(|| {
            WmsFault::uncoded(format!("invalid WMS BGCOLOR '{raw}' (expected 0xRRGGBB)"))
        })?,
    };
    let dst_epsg = u16::try_from(dst_epsg)
        .map_err(|_| WmsFault::coded("InvalidCRS", format!("unsupported WMS CRS '{crs_str}'")))?;
    Ok(GetMapRequest {
        bbox,
        dst_crs,
        dst_epsg,
        is_crs84,
        out_w,
        out_h,
        fmt,
        ct,
        transparent,
        bgcolor,
        crs_name: crs_str.to_string(),
    })
}

mod route;
pub(super) use route::{
    encode_component, handle_route_wms, internal_get, internal_get_resp, route_wms_layer,
};

#[cfg(test)]
mod tests;
