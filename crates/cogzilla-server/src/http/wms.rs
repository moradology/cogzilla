//! Shared OGC WMS 1.1.1 / 1.3.0 protocol kernel (`GetCapabilities`, `GetMap`, `GetFeatureInfo`,
//! `ServiceExceptionReport` XML errors, `BGCOLOR` compositing, and `TIME`/`ELEVATION` dimensions)
//! across `/cog`, `/stac`, `/zarr`, `/mosaicjson`, `/mosaic/{name}`, and pgSTAC routers.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
use hyper::StatusCode;
use serde_json::{Value, json};

use crate::catalog::SceneCatalog;
use crate::engine::{EngineError, TileEngine};
use crate::stac::StacSource;
use crate::stats::{encode_rgba_output_with_bg, render_crs_bbox};

use super::stac::{
    asset_crs_and_bounds, build_resolved_band_request_for_assets, primary_resample,
    resolve_stac_poly, sample_stac_point, target_grid_asset,
};
use super::{
    ParsedQuery, Resp, apply_unscale_cogs, attach_geo_headers, bbox_to_wgs84, data_band_count,
    error_to_full_http_response, expand_stac_asset_bidx, geotiff_render_format, json_error_resp,
    load_mosaicjson, lonlat_deg_to_mercator, open_query_urls, parse_bbox4, parse_bool_param,
    parse_coord_crs_with_epsg, parse_ext_format, percent_decode, percent_decode_opts, plain_resp,
    query_key, query_mosaicjson_wgs84_bbox, render_mosaic_bbox_composite, reproject_wgs84_bounds,
    resolve_custom_lut, resolve_custom_lut_opt, resolve_input_bbox, resolve_resample,
    to_http_response, widest_sample_type, wrap_geotiff_fmt,
};

const WMS_STRIP: &[&str] = &[
    "service",
    "request",
    "version",
    "wmtver",
    "layers",
    "styles",
    "crs",
    "srs",
    "bbox",
    "width",
    "height",
    "format",
    "f",
    "transparent",
    "bgcolor",
    "exceptions",
    "i",
    "j",
    "x",
    "y",
    "query_layers",
    "info_format",
    "feature_count",
    "time",
    "elevation",
    "updatesequence",
    "minzoom",
    "maxzoom",
    "tile_format",
    "tile_scale",
    "use_epsg",
    "zooms",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WmsExceptions {
    Xml,
    Json,
    Blank,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WmsExceptionCode {
    InvalidFormat,
    InvalidCrs,
    LayerNotDefined,
    InvalidPoint,
    InvalidDimensionValue,
    OperationNotSupported,
    InvalidParameterValue,
    MissingParameterValue,
    InternalError,
}

impl WmsExceptionCode {
    fn as_str(self, version_130: bool) -> &'static str {
        match self {
            Self::InvalidFormat => "InvalidFormat",
            Self::InvalidCrs => {
                if version_130 {
                    "InvalidCRS"
                } else {
                    "InvalidSRS"
                }
            }
            Self::LayerNotDefined => "LayerNotDefined",
            Self::InvalidPoint => "InvalidPoint",
            Self::InvalidDimensionValue => "InvalidDimensionValue",
            Self::OperationNotSupported => "OperationNotSupported",
            Self::InvalidParameterValue => "InvalidParameterValue",
            Self::MissingParameterValue => "MissingParameterValue",
            Self::InternalError => "NoApplicableCode",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct WmsError {
    pub(crate) status: StatusCode,
    pub(crate) code: WmsExceptionCode,
    pub(crate) message: String,
}

impl WmsError {
    pub(crate) fn bad_request(code: WmsExceptionCode, msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code,
            message: msg.into(),
        }
    }

    pub(crate) fn not_found(code: WmsExceptionCode, msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            code,
            message: msg.into(),
        }
    }

    pub(crate) fn from_engine_err(err: &EngineError) -> Self {
        let status = error_to_full_http_response(err).status();
        let message = err.to_string();
        let lower = message.to_ascii_lowercase();
        let code = match err {
            EngineError::NotFound(_) => WmsExceptionCode::LayerNotDefined,
            EngineError::Proj(_) => WmsExceptionCode::InvalidCrs,
            EngineError::BadRequest(_) => {
                if lower.contains("crs") || lower.contains("srs") || lower.contains("epsg") {
                    WmsExceptionCode::InvalidCrs
                } else if lower.contains("format") {
                    WmsExceptionCode::InvalidFormat
                } else if lower.contains("time")
                    || lower.contains("elevation")
                    || lower.contains("sel=")
                    || lower.contains("dimension")
                {
                    WmsExceptionCode::InvalidDimensionValue
                } else {
                    WmsExceptionCode::InvalidParameterValue
                }
            }
            _ => WmsExceptionCode::InternalError,
        };
        Self {
            status,
            code,
            message,
        }
    }
}

impl From<EngineError> for WmsError {
    fn from(err: EngineError) -> Self {
        Self::from_engine_err(&err)
    }
}

/// Serialize a WMS error according to `EXCEPTIONS` (`XML` default, `JSON`, or `BLANK`),
/// preserving the semantic HTTP status code (`400`, `404`, etc.).
pub(crate) fn wms_exception_response(
    version_130: bool,
    exceptions_mode: WmsExceptions,
    err: &WmsError,
) -> Resp {
    match exceptions_mode {
        WmsExceptions::Json => json_error_resp(err.status, &err.message),
        WmsExceptions::Blank => plain_resp(err.status, Bytes::new(), "application/vnd.ogc.se_blank"),
        WmsExceptions::Xml => {
            let code_str = err.code.as_str(version_130);
            let msg_esc = crate::stats::xml_escape(&err.message);
            let (xml, ct) = if version_130 {
                (
                    format!(
                        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
                         <ServiceExceptionReport version=\"1.3.0\" xmlns=\"http://www.opengis.net/ogc\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\n  \
                         <ServiceException code=\"{code_str}\">{msg_esc}</ServiceException>\n\
                         </ServiceExceptionReport>"
                    ),
                    "text/xml",
                )
            } else {
                (
                    format!(
                        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
                         <ServiceExceptionReport version=\"1.1.1\">\n  \
                         <ServiceException code=\"{code_str}\">{msg_esc}</ServiceException>\n\
                         </ServiceExceptionReport>"
                    ),
                    "application/vnd.ogc.se_xml",
                )
            };
            plain_resp(err.status, Bytes::from(xml), ct)
        }
    }
}

/// Peek `VERSION`/`WMTVER`, `CRS`/`SRS`, and `EXCEPTIONS` from a raw query string so pre-dispatch
/// validation errors on `/wms` routes serialize as `ServiceExceptionReport` XML when requested.
pub(crate) fn wms_validation_error_response(
    raw_query: &str,
    status: StatusCode,
    msg: &str,
) -> Resp {
    let (is_130, exc_mode) = peek_wms_version_and_exceptions(raw_query);
    let lower = msg.to_ascii_lowercase();
    let code = if status == StatusCode::NOT_FOUND {
        WmsExceptionCode::LayerNotDefined
    } else if lower.contains("crs") || lower.contains("srs") || lower.contains("epsg") {
        WmsExceptionCode::InvalidCrs
    } else if lower.contains("format") {
        WmsExceptionCode::InvalidFormat
    } else {
        WmsExceptionCode::InvalidParameterValue
    };
    wms_exception_response(
        is_130,
        exc_mode,
        &WmsError {
            status,
            code,
            message: msg.to_string(),
        },
    )
}

fn peek_wms_version_and_exceptions(raw_query: &str) -> (bool, WmsExceptions) {
    let mut ver: Option<String> = None;
    let mut has_crs = false;
    let mut has_srs = false;
    let mut exc_mode = WmsExceptions::Xml;
    for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        match query_key(k).to_ascii_lowercase().as_str() {
            "version" | "wmtver" => ver = Some(percent_decode(v).trim().to_string()),
            "crs" => has_crs = true,
            "srs" => has_srs = true,
            "exceptions" => {
                if let Ok(m) = parse_wms_exceptions(&percent_decode(v)) {
                    exc_mode = m;
                }
            }
            _ => {}
        }
    }
    let is_130 = match ver.as_deref() {
        Some(v) if v.starts_with("1.1") => false,
        Some(_) => true,
        None => has_crs || !has_srs,
    };
    (is_130, exc_mode)
}

fn parse_wms_exceptions(raw: &str) -> Result<WmsExceptions, WmsError> {
    let norm = raw.split(';').next().unwrap_or(raw).trim().to_ascii_lowercase();
    match norm.as_str() {
        "" | "xml" | "text/xml" | "application/vnd.ogc.se_xml" => Ok(WmsExceptions::Xml),
        "json" | "application/json" => Ok(WmsExceptions::Json),
        "blank" | "application/vnd.ogc.se_blank" => Ok(WmsExceptions::Blank),
        other => Err(WmsError::bad_request(
            WmsExceptionCode::InvalidParameterValue,
            format!("unsupported WMS EXCEPTIONS '{other}' (use XML, JSON, or BLANK)"),
        )),
    }
}

fn parse_wms_bgcolor(raw: &str) -> Result<[u8; 3], WmsError> {
    let s = raw.trim();
    let hex = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .or_else(|| s.strip_prefix('#'))
        .unwrap_or(s);
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(WmsError::bad_request(
            WmsExceptionCode::InvalidParameterValue,
            format!("invalid WMS BGCOLOR '{s}' (expected 0xRRGGBB)"),
        ));
    }
    let r = u8::from_str_radix(&hex[0..2], 16).unwrap();
    let g = u8::from_str_radix(&hex[2..4], 16).unwrap();
    let b = u8::from_str_radix(&hex[4..6], 16).unwrap();
    Ok([r, g, b])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WmsInfoFormat {
    Json,
    GeoJson,
    TextPlain,
}

impl WmsInfoFormat {
    fn parse(raw: Option<&str>) -> Result<Self, WmsError> {
        let norm = raw.map(|s| s.split(';').next().unwrap_or(s).trim().to_ascii_lowercase());
        match norm.as_deref() {
            None | Some("") | Some("application/json") => Ok(Self::Json),
            Some("application/geo+json") | Some("application/vnd.geo+json") => Ok(Self::GeoJson),
            Some("text/plain") => Ok(Self::TextPlain),
            Some(other) => Err(WmsError::bad_request(
                WmsExceptionCode::InvalidFormat,
                format!(
                    "unsupported WMS INFO_FORMAT '{other}' (use application/json, application/geo+json, or text/plain)"
                ),
            )),
        }
    }

    pub(crate) fn content_type(self) -> &'static str {
        match self {
            Self::Json => "application/json",
            Self::GeoJson => "application/geo+json",
            Self::TextPlain => "text/plain; charset=utf-8",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct WmsParams {
    pub(crate) request: String,
    pub(crate) is_wms_130: bool,
    pub(crate) exceptions: WmsExceptions,
    pub(crate) crs_raw: Option<String>,
    pub(crate) srs_raw: Option<String>,
    pub(crate) bbox_raw: Option<String>,
    pub(crate) width_raw: Option<String>,
    pub(crate) height_raw: Option<String>,
    pub(crate) format_raw: Option<String>,
    pub(crate) transparent: Option<bool>,
    pub(crate) bgcolor: Option<[u8; 3]>,
    pub(crate) i_raw: Option<String>,
    pub(crate) j_raw: Option<String>,
    pub(crate) x_raw: Option<String>,
    pub(crate) y_raw: Option<String>,
    pub(crate) info_format_raw: Option<String>,
    pub(crate) query_layers: Option<String>,
    #[cfg_attr(not(feature = "pgstac"), allow(dead_code))]
    pub(crate) layers: Option<String>,
    pub(crate) feature_count: usize,
    pub(crate) time: Option<String>,
    pub(crate) elevation: Option<String>,
}

impl WmsParams {
    pub(crate) fn parse(raw_query: &str) -> Result<Self, WmsError> {
        let mut request: Option<String> = None;
        let mut version: Option<String> = None;
        let mut srs_raw: Option<String> = None;
        let mut crs_raw: Option<String> = None;
        let mut bbox_raw: Option<String> = None;
        let mut width_raw: Option<String> = None;
        let mut height_raw: Option<String> = None;
        let mut format_raw: Option<String> = None;
        let mut transparent: Option<bool> = None;
        let mut bgcolor: Option<[u8; 3]> = None;
        let mut exceptions = WmsExceptions::Xml;
        let mut i_raw: Option<String> = None;
        let mut j_raw: Option<String> = None;
        let mut x_raw: Option<String> = None;
        let mut y_raw: Option<String> = None;
        let mut info_format_raw: Option<String> = None;
        let mut query_layers: Option<String> = None;
        let mut layers: Option<String> = None;
        let mut feature_count: usize = 1;
        let mut time: Option<String> = None;
        let mut elevation: Option<String> = None;

        // First pass: capture version & exceptions so errors from other params serialize properly.
        for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            match query_key(k).to_ascii_lowercase().as_str() {
                "version" | "wmtver" => version = Some(percent_decode(v).trim().to_string()),
                "crs" => crs_raw = Some(percent_decode(v)),
                "srs" => srs_raw = Some(percent_decode(v)),
                "exceptions" => exceptions = parse_wms_exceptions(&percent_decode(v))?,
                _ => {}
            }
        }
        let is_wms_130 = match version.as_deref() {
            Some(v) if v.starts_with("1.1") => false,
            Some(v) if v.starts_with("1.3") => true,
            Some(_) => true,
            None => !(crs_raw.is_none() && srs_raw.is_some()),
        };

        for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            match query_key(k).to_ascii_lowercase().as_str() {
                "request" => request = Some(percent_decode(v).trim().to_ascii_lowercase()),
                "bbox" => bbox_raw = Some(percent_decode(v)),
                "width" => width_raw = Some(percent_decode(v)),
                "height" => height_raw = Some(percent_decode(v)),
                "format" | "f" => format_raw = Some(percent_decode(v)),
                "transparent" => {
                    let dec = percent_decode(v);
                    match parse_bool_param(dec.trim()) {
                        Some(b) => transparent = Some(b),
                        None => {
                            return Err(WmsError::bad_request(
                                WmsExceptionCode::InvalidParameterValue,
                                format!("invalid WMS TRANSPARENT '{dec}' (expected TRUE or FALSE)"),
                            ));
                        }
                    }
                }
                "bgcolor" => {
                    let dec = percent_decode(v);
                    bgcolor = Some(parse_wms_bgcolor(&dec)?);
                }
                "i" => i_raw = Some(percent_decode(v)),
                "j" => j_raw = Some(percent_decode(v)),
                "x" => x_raw = Some(percent_decode(v)),
                "y" => y_raw = Some(percent_decode(v)),
                "info_format" => info_format_raw = Some(percent_decode_opts(v, false)),
                "query_layers" => query_layers = Some(percent_decode(v)),
                "layers" => layers = Some(percent_decode(v)),
                "feature_count" => {
                    let dec = percent_decode(v);
                    let n = dec.trim().parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| {
                        WmsError::bad_request(
                            WmsExceptionCode::InvalidParameterValue,
                            format!("invalid WMS FEATURE_COUNT '{dec}' (expected positive integer)"),
                        )
                    })?;
                    feature_count = n.min(64);
                }
                "time" => {
                    let dec = percent_decode_opts(v, false).trim().to_string();
                    if !dec.is_empty() {
                        time = Some(dec);
                    }
                }
                "elevation" => {
                    let dec = percent_decode_opts(v, false).trim().to_string();
                    if !dec.is_empty() {
                        elevation = Some(dec);
                    }
                }
                _ => {}
            }
        }

        let req_str = match request {
            Some(r) if !r.is_empty() => r,
            _ => {
                return Err(WmsError::bad_request(
                    WmsExceptionCode::MissingParameterValue,
                    "WMS requires REQUEST=GetCapabilities, GetMap, or GetFeatureInfo",
                ));
            }
        };

        Ok(Self {
            request: req_str,
            is_wms_130,
            exceptions,
            crs_raw,
            srs_raw,
            bbox_raw,
            width_raw,
            height_raw,
            format_raw,
            transparent,
            bgcolor,
            i_raw,
            j_raw,
            x_raw,
            y_raw,
            info_format_raw,
            query_layers,
            layers,
            feature_count,
            time,
            elevation,
        })
    }

    /// Resolve normalized `(bbox, dst_crs, dst_epsg, is_crs84, out_w, out_h)` for `GetMap` and `GetFeatureInfo`.
    pub(crate) fn resolve_map_grid(
        &self,
    ) -> Result<([f64; 4], cogzilla_proj::CrsModel, u16, bool, u32, u32), WmsError> {
        let bbox_str = self.bbox_raw.as_deref().ok_or_else(|| {
            WmsError::bad_request(
                WmsExceptionCode::MissingParameterValue,
                "WMS request requires BBOX=minx,miny,maxx,maxy",
            )
        })?;
        let (mut bbox, None) = parse_bbox4(bbox_str).ok_or_else(|| {
            WmsError::bad_request(
                WmsExceptionCode::InvalidParameterValue,
                format!("invalid WMS BBOX '{bbox_str}'"),
            )
        })?
        else {
            return Err(WmsError::bad_request(
                WmsExceptionCode::InvalidParameterValue,
                format!("invalid WMS BBOX '{bbox_str}'"),
            ));
        };
        let parse_dim = |raw: Option<&str>, name: &str| -> Result<u32, WmsError> {
            let s = raw.ok_or_else(|| {
                WmsError::bad_request(
                    WmsExceptionCode::MissingParameterValue,
                    format!("WMS request requires {name}"),
                )
            })?;
            let n = s.trim().parse::<u32>().map_err(|_| {
                WmsError::bad_request(
                    WmsExceptionCode::InvalidParameterValue,
                    format!("invalid WMS {name} '{s}'"),
                )
            })?;
            if !(1..=4096).contains(&n) {
                return Err(WmsError::bad_request(
                    WmsExceptionCode::InvalidParameterValue,
                    format!("WMS {name} must be between 1 and 4096 (got {n})"),
                ));
            }
            Ok(n)
        };
        let out_w = parse_dim(self.width_raw.as_deref(), "WIDTH")?;
        let out_h = parse_dim(self.height_raw.as_deref(), "HEIGHT")?;
        let crs_str = self
            .crs_raw
            .as_deref()
            .or(self.srs_raw.as_deref())
            .unwrap_or("EPSG:3857");
        let (dst_crs, dst_epsg) = parse_coord_crs_with_epsg(crs_str)
            .map_err(|msg| WmsError::bad_request(WmsExceptionCode::InvalidCrs, msg))?;
        let crs_lower = crs_str.trim().to_ascii_lowercase();
        let is_crs84 = crs_lower == "crs:84"
            || crs_lower == "crs84"
            || crs_lower.ends_with(":crs84")
            || crs_lower.ends_with("/crs84");
        // OGC WMS 1.3.0 mandates CRS-native axis order for both geographic EPSG CRSes
        // (lat, lon) and Northing-Easting projected EPSG CRSes (N, E), unlike CRS:84 and WMS 1.1.1.
        if self.is_wms_130 && !is_crs84 && cogzilla_proj::epsg_has_inverted_axes(dst_epsg) {
            bbox = [bbox[1], bbox[0], bbox[3], bbox[2]];
        }
        let bbox = resolve_input_bbox(bbox, Some(&dst_crs))?;
        Ok((bbox, dst_crs, dst_epsg, is_crs84, out_w, out_h))
    }

    /// Resolve validated `GetFeatureInfo` pixel `(col, row)` (`I`/`J` in 1.3.0, `X`/`Y` in 1.1.1)
    /// and `INFO_FORMAT`.
    pub(crate) fn resolve_feature_info_pixel(
        &self,
        out_w: u32,
        out_h: u32,
    ) -> Result<(u32, u32, WmsInfoFormat), WmsError> {
        if let Some(ref ql) = self.query_layers
            && ql.trim().is_empty()
        {
            return Err(WmsError::bad_request(
                WmsExceptionCode::LayerNotDefined,
                "WMS GetFeatureInfo QUERY_LAYERS must not be empty",
            ));
        }
        let info_fmt = WmsInfoFormat::parse(self.info_format_raw.as_deref())?;
        let (col_name, row_name, col_raw, row_raw) = if self.is_wms_130 {
            ("I", "J", self.i_raw.as_deref(), self.j_raw.as_deref())
        } else {
            ("X", "Y", self.x_raw.as_deref(), self.y_raw.as_deref())
        };
        let parse_coord = |raw: Option<&str>, name: &str, limit: u32| -> Result<u32, WmsError> {
            let s = raw.ok_or_else(|| {
                WmsError::bad_request(
                    WmsExceptionCode::InvalidPoint,
                    format!("WMS GetFeatureInfo requires {name}"),
                )
            })?;
            let val = s.trim().parse::<i64>().map_err(|_| {
                WmsError::bad_request(
                    WmsExceptionCode::InvalidPoint,
                    format!("invalid WMS GetFeatureInfo {name}='{s}' (expected integer)"),
                )
            })?;
            if val < 0 || val >= i64::from(limit) {
                return Err(WmsError::bad_request(
                    WmsExceptionCode::InvalidPoint,
                    format!(
                        "WMS GetFeatureInfo {name}={val} out of bounds [0, {limit})"
                    ),
                ));
            }
            Ok(val as u32)
        };
        let col = parse_coord(col_raw, col_name, out_w)?;
        let row = parse_coord(row_raw, row_name, out_h)?;
        Ok((col, row, info_fmt))
    }

    /// Background RGB color to composite over when `TRANSPARENT=FALSE` (defaults to white `0xFFFFFF`).
    pub(crate) fn effective_bgcolor(&self, pq: &ParsedQuery) -> Option<[u8; 3]> {
        if self.transparent == Some(false) || (self.transparent.is_none() && !pq.return_mask) {
            Some(self.bgcolor.unwrap_or([255, 255, 255]))
        } else {
            None
        }
    }
}

/// Map output pixel center `(col, row)` in normalized `dst_crs` `bbox` of size `(out_w, out_h)`
/// to `(lon, lat)` in WGS84 degrees (matching `render_crs_bbox`).
pub(crate) fn wms_pixel_to_lonlat(
    bbox: [f64; 4],
    out_w: u32,
    out_h: u32,
    dst_crs: &cogzilla_proj::CrsModel,
    col: u32,
    row: u32,
) -> Result<(f64, f64), EngineError> {
    let x = bbox[0] + (f64::from(col) + 0.5) * (bbox[2] - bbox[0]) / f64::from(out_w);
    let y = bbox[3] - (f64::from(row) + 0.5) * (bbox[3] - bbox[1]) / f64::from(out_h);
    let (lon, lat) = dst_crs.to_lonlat_deg(x, y);
    if !lon.is_finite() || !lat.is_finite() {
        return Err(EngineError::BadRequest(format!(
            "pixel ({col}, {row}) projects to non-finite coordinates"
        )));
    }
    Ok((lon, lat))
}

/// Strip WMS protocol parameters (case-insensitively) from a query string so `OnlineResource`
/// in `GetCapabilities` retains only dataset/rendering parameters (e.g. `url`, `bidx`, `rescale`)
/// and ends with `?` or `&` per OGC WMS 1.3.0 §6.3.3.
pub(crate) fn wms_online_resource(host: &str, route_prefix: &str, raw_query: &str) -> String {
    let prefix = route_prefix.trim_matches('/');
    let base_url = if prefix.is_empty() {
        format!("{}/wms", host.trim_end_matches('/'))
    } else {
        format!("{}/{prefix}/wms", host.trim_end_matches('/'))
    };
    let kept: Vec<&str> = raw_query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .filter(|pair| {
            let k = pair.split_once('=').map_or(*pair, |(k, _)| k);
            let kl = query_key(k).to_ascii_lowercase();
            !WMS_STRIP.contains(&kl.as_str())
        })
        .collect();
    if kept.is_empty() {
        format!("{base_url}?")
    } else {
        format!("{base_url}?{}&", kept.join("&"))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct WmsDimensionMeta {
    pub(crate) name: String,
    pub(crate) units: String,
    pub(crate) unit_symbol: Option<String>,
    pub(crate) default: Option<String>,
    pub(crate) nearest_value: bool,
    pub(crate) extent: String,
}

#[derive(Debug, Clone)]
pub(crate) struct WmsLayerMeta {
    pub(crate) name: String,
    pub(crate) title: String,
    pub(crate) bounds: [f64; 4],
    pub(crate) extra_crs: Vec<u16>,
    pub(crate) dimensions: Vec<WmsDimensionMeta>,
}

#[derive(Debug, Clone)]
pub(crate) struct WmsCapabilitiesMeta {
    pub(crate) service_title: String,
    pub(crate) layers: Vec<WmsLayerMeta>,
}

fn format_crs_bounding_box(code: u16, bounds: [f64; 4]) -> Option<String> {
    let crs = cogzilla_proj::CrsModel::from_epsg(code).ok()?;
    let [bx0, by0, bx1, by1] = reproject_wgs84_bounds(bounds, &crs).ok()?;
    if !bx0.is_finite() || !by0.is_finite() || !bx1.is_finite() || !by1.is_finite() {
        return None;
    }
    if cogzilla_proj::epsg_has_inverted_axes(code) {
        Some(format!(
            "      <BoundingBox CRS=\"EPSG:{code}\" minx=\"{by0}\" miny=\"{bx0}\" maxx=\"{by1}\" maxy=\"{bx1}\"/>\n"
        ))
    } else {
        Some(format!(
            "      <BoundingBox CRS=\"EPSG:{code}\" minx=\"{bx0}\" miny=\"{by0}\" maxx=\"{bx1}\" maxy=\"{by1}\"/>\n"
        ))
    }
}

/// Build an OGC WMS 1.3.0 `WMS_Capabilities` XML document for any router backend.
pub(crate) fn build_wms_capabilities_for(
    host: &str,
    route_prefix: &str,
    raw_query: &str,
    meta: &WmsCapabilitiesMeta,
) -> String {
    let online_href = wms_online_resource(host, route_prefix, raw_query);
    let href_esc = crate::stats::xml_escape(&online_href);
    let title_esc = crate::stats::xml_escape(&meta.service_title);

    let mut layers_xml = String::new();
    for layer in &meta.layers {
        let bounds = if layer.bounds.iter().all(|v| v.is_finite()) {
            layer.bounds
        } else {
            [-180.0, -90.0, 180.0, 90.0]
        };
        let [w, s, e, n] = bounds;
        let [mw, ms, me, mn] = crate::catalog::wgs84_bbox_to_3857(bounds);
        let lname_esc = crate::stats::xml_escape(&layer.name);
        let ltitle_esc = crate::stats::xml_escape(&layer.title);

        let mut extra_crs_xml = String::new();
        let mut extra_bbox_xml = String::new();
        let mut seen_crs = vec![4326u16, 3857u16];
        for &code in &layer.extra_crs {
            if seen_crs.contains(&code) {
                continue;
            }
            seen_crs.push(code);
            extra_crs_xml.push_str(&format!("      <CRS>EPSG:{code}</CRS>\n"));
            if let Some(bb) = format_crs_bounding_box(code, bounds) {
                extra_bbox_xml.push_str(&bb);
            }
        }

        let mut dims_xml = String::new();
        for dim in &layer.dimensions {
            let dname = crate::stats::xml_escape(&dim.name);
            let dunits = crate::stats::xml_escape(&dim.units);
            let mut attrs = format!("name=\"{dname}\" units=\"{dunits}\"");
            if let Some(ref sym) = dim.unit_symbol {
                attrs.push_str(&format!(" unitSymbol=\"{}\"", crate::stats::xml_escape(sym)));
            }
            if let Some(ref def) = dim.default {
                attrs.push_str(&format!(" default=\"{}\"", crate::stats::xml_escape(def)));
            }
            if dim.nearest_value {
                attrs.push_str(" nearestValue=\"1\"");
            }
            let extent_esc = crate::stats::xml_escape(&dim.extent);
            dims_xml.push_str(&format!("      <Dimension {attrs}>{extent_esc}</Dimension>\n"));
        }

        layers_xml.push_str(&format!(
            r#"    <Layer queryable="1">
      <Name>{lname_esc}</Name>
      <Title>{ltitle_esc}</Title>
      <CRS>CRS:84</CRS>
      <CRS>EPSG:4326</CRS>
      <CRS>EPSG:3857</CRS>
{extra_crs_xml}      <EX_GeographicBoundingBox>
        <westBoundLongitude>{w}</westBoundLongitude>
        <eastBoundLongitude>{e}</eastBoundLongitude>
        <southBoundLatitude>{s}</southBoundLatitude>
        <northBoundLatitude>{n}</northBoundLatitude>
      </EX_GeographicBoundingBox>
      <BoundingBox CRS="CRS:84" minx="{w}" miny="{s}" maxx="{e}" maxy="{n}"/>
      <BoundingBox CRS="EPSG:4326" minx="{s}" miny="{w}" maxx="{n}" maxy="{e}"/>
      <BoundingBox CRS="EPSG:3857" minx="{mw}" miny="{ms}" maxx="{me}" maxy="{mn}"/>
{extra_bbox_xml}{dims_xml}    </Layer>
"#
        ));
    }

    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<WMS_Capabilities version="1.3.0" xmlns="http://www.opengis.net/wms" xmlns:xlink="http://www.w3.org/1999/xlink">
  <Service>
    <Name>WMS</Name>
    <Title>{title_esc}</Title>
    <OnlineResource xlink:type="simple" xlink:href="{href_esc}"/>
    <MaxWidth>4096</MaxWidth>
    <MaxHeight>4096</MaxHeight>
  </Service>
  <Capability>
    <Request>
      <GetCapabilities>
        <Format>text/xml</Format>
        <Format>application/xml</Format>
        <DCPType><HTTP><Get><OnlineResource xlink:type="simple" xlink:href="{href_esc}"/></Get></HTTP></DCPType>
      </GetCapabilities>
      <GetMap>
        <Format>image/png</Format>
        <Format>image/jpeg</Format>
        <Format>image/webp</Format>
        <Format>image/tiff</Format>
        <DCPType><HTTP><Get><OnlineResource xlink:type="simple" xlink:href="{href_esc}"/></Get></HTTP></DCPType>
      </GetMap>
      <GetFeatureInfo>
        <Format>application/json</Format>
        <Format>application/geo+json</Format>
        <Format>text/plain</Format>
        <DCPType><HTTP><Get><OnlineResource xlink:type="simple" xlink:href="{href_esc}"/></Get></HTTP></DCPType>
      </GetFeatureInfo>
    </Request>
    <Exception>
      <Format>XML</Format>
      <Format>JSON</Format>
      <Format>BLANK</Format>
    </Exception>
{layers_xml}  </Capability>
</WMS_Capabilities>"#
    )
}

/// Build an OGC WMS 1.3.0 `WMS_Capabilities` XML document for a COG dataset
/// (preserved for backward compatibility with existing unit tests).
pub(super) fn build_wms_capabilities(
    host: &str,
    raw_query: &str,
    bounds: [f64; 4],
    native_epsg: Option<u16>,
) -> String {
    let extra_crs = native_epsg
        .filter(|&c| c != 4326 && c != 3857)
        .into_iter()
        .collect();
    let meta = WmsCapabilitiesMeta {
        service_title: "cogzilla COG WMS".to_string(),
        layers: vec![WmsLayerMeta {
            name: "cog".to_string(),
            title: "Cloud Optimized GeoTIFF".to_string(),
            bounds,
            extra_crs,
            dimensions: Vec::new(),
        }],
    };
    build_wms_capabilities_for(host, "cog", raw_query, &meta)
}

/// Parse an OGC WMS `FORMAT` parameter (`image/png`, `image/jpeg`, `image/webp`, `image/tiff`,
/// or short extensions) into `(OutputFormat, content_type)`.
pub(super) fn parse_wms_format(
    raw: Option<&str>,
    webp_quality: Option<f32>,
    jpeg_quality: u8,
) -> Result<(OutputFormat, &'static str), EngineError> {
    let norm = raw.map(|s| s.split(';').next().unwrap_or(s).trim().to_ascii_lowercase());
    let ext = match norm.as_deref() {
        None | Some("") | Some("image/png") | Some("png") => "png",
        Some("image/jpeg") | Some("image/jpg") | Some("jpeg") | Some("jpg") => "jpg",
        Some("image/webp") | Some("webp") => "webp",
        Some("image/tiff") | Some("image/geotiff") | Some("tif") | Some("tiff") => "tif",
        Some(other) => {
            return Err(EngineError::BadRequest(format!(
                "unsupported WMS FORMAT '{other}' (use image/png, image/jpeg, image/webp, or image/tiff)"
            )));
        }
    };
    parse_ext_format(ext, webp_quality, jpeg_quality)
}

pub(crate) fn finalize_wms_image(
    data: Bytes,
    fmt: OutputFormat,
    ct: &'static str,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    dst_epsg: u16,
    return_mask: bool,
    bgcolor: Option<[u8; 3]>,
) -> (Bytes, &'static str) {
    if let Some(bg) = bgcolor
        && matches!(data.len(), len if len == (out_w as usize) * (out_h as usize) * 4)
        && !matches!(fmt, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64)
    {
        let encoded = encode_rgba_output_with_bg(
            out_w as usize,
            out_h as usize,
            &data,
            fmt,
            false,
            true,
            Some(bg),
        );
        return (
            wrap_geotiff_fmt(encoded, ct, fmt, out_w, out_h, bbox, dst_epsg, false),
            ct,
        );
    }
    (
        wrap_geotiff_fmt(data, ct, fmt, out_w, out_h, bbox, dst_epsg, return_mask),
        ct,
    )
}

/// Format a `GetFeatureInfo` response (`application/json`, `application/geo+json`, or `text/plain`)
/// from a normalized point result (`{coordinates, values, band_names, band_descriptions}` or
/// `{coordinates, assets: [...]}`).
pub(crate) fn format_feature_info(
    layer: &str,
    lon: f64,
    lat: f64,
    col: u32,
    row: u32,
    info_fmt: WmsInfoFormat,
    feature_count: usize,
    point_opt: Option<Value>,
) -> (Bytes, &'static str) {
    let ct = info_fmt.content_type();
    let Some(mut pt) = point_opt else {
        let body = match info_fmt {
            WmsInfoFormat::Json => json!({
                "layer": layer,
                "coordinates": [lon, lat],
                "pixel": [col, row],
                "values": [],
                "band_names": [],
                "band_descriptions": [],
            })
            .to_string(),
            WmsInfoFormat::GeoJson => json!({
                "type": "FeatureCollection",
                "features": [],
            })
            .to_string(),
            WmsInfoFormat::TextPlain => format!(
                "GetFeatureInfo results:\nLayer '{layer}'\n  Coordinates: {lon}, {lat}\n  No features found.\n"
            ),
        };
        return (Bytes::from(body), ct);
    };

    // Multi-asset (mosaic / pgSTAC) results carry an `assets` array.
    if let Some(assets_arr) = pt.get_mut("assets").and_then(Value::as_array_mut) {
        if assets_arr.len() > feature_count {
            assets_arr.truncate(feature_count);
        }
        let assets = assets_arr.clone();
        let body = match info_fmt {
            WmsInfoFormat::Json => {
                let first_vals = assets
                    .first()
                    .and_then(|a| a.get("values"))
                    .cloned()
                    .unwrap_or_else(|| json!([]));
                let first_names = assets
                    .first()
                    .and_then(|a| a.get("band_names"))
                    .cloned()
                    .unwrap_or_else(|| json!([]));
                let first_descs = assets
                    .first()
                    .and_then(|a| a.get("band_descriptions"))
                    .cloned()
                    .unwrap_or_else(|| first_names.clone());
                json!({
                    "layer": layer,
                    "coordinates": [lon, lat],
                    "pixel": [col, row],
                    "values": first_vals,
                    "band_names": first_names,
                    "band_descriptions": first_descs,
                    "assets": assets,
                })
                .to_string()
            }
            WmsInfoFormat::GeoJson => {
                let features: Vec<Value> = assets
                    .into_iter()
                    .enumerate()
                    .map(|(idx, a)| {
                        let mut props = serde_json::Map::new();
                        props.insert("layer".into(), json!(layer));
                        if let Some(name) = a.get("name") {
                            props.insert("asset".into(), name.clone());
                        }
                        if let Some(vals) = a.get("values").and_then(Value::as_array) {
                            let bnames = a.get("band_names").and_then(Value::as_array);
                            for (bi, v) in vals.iter().enumerate() {
                                let key = bnames
                                    .and_then(|bn| bn.get(bi))
                                    .and_then(Value::as_str)
                                    .map(str::to_string)
                                    .unwrap_or_else(|| format!("b{}", bi + 1));
                                props.insert(key, v.clone());
                            }
                            props.insert("values".into(), Value::Array(vals.clone()));
                        }
                        if let Some(bn) = a.get("band_names") {
                            props.insert("band_names".into(), bn.clone());
                        }
                        if let Some(bd) = a.get("band_descriptions") {
                            props.insert("band_descriptions".into(), bd.clone());
                        }
                        json!({
                            "type": "Feature",
                            "id": idx,
                            "geometry": { "type": "Point", "coordinates": [lon, lat] },
                            "properties": Value::Object(props),
                        })
                    })
                    .collect();
                json!({
                    "type": "FeatureCollection",
                    "features": features,
                })
                .to_string()
            }
            WmsInfoFormat::TextPlain => {
                let mut out = format!(
                    "GetFeatureInfo results:\nLayer '{layer}'\n  Coordinates: {lon}, {lat}\n"
                );
                for (fi, a) in assets.iter().enumerate() {
                    let aname = a.get("name").and_then(Value::as_str).unwrap_or("feature");
                    out.push_str(&format!("  Feature {fi} ({aname}):\n"));
                    let vals = a.get("values").and_then(Value::as_array);
                    let bnames = a.get("band_names").and_then(Value::as_array);
                    if let Some(vs) = vals {
                        for (bi, v) in vs.iter().enumerate() {
                            let key = bnames
                                .and_then(|bn| bn.get(bi))
                                .and_then(Value::as_str)
                                .map(str::to_string)
                                .unwrap_or_else(|| format!("b{}", bi + 1));
                            out.push_str(&format!("    {key} = {v}\n"));
                        }
                    }
                }
                out
            }
        };
        return (Bytes::from(body), ct);
    }

    // Single-item point result (`{coordinates, values, band_names, band_descriptions}`).
    let values = pt.get("values").and_then(Value::as_array).cloned().unwrap_or_default();
    let band_names = pt
        .get("band_names")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| (1..=values.len()).map(|i| json!(format!("b{i}"))).collect());
    let band_descriptions = pt
        .get("band_descriptions")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| band_names.clone());

    let body = match info_fmt {
        WmsInfoFormat::Json => json!({
            "layer": layer,
            "coordinates": [lon, lat],
            "pixel": [col, row],
            "values": values,
            "band_names": band_names,
            "band_descriptions": band_descriptions,
        })
        .to_string(),
        WmsInfoFormat::GeoJson => {
            let mut props = serde_json::Map::new();
            props.insert("layer".into(), json!(layer));
            for (bi, v) in values.iter().enumerate() {
                let key = band_names
                    .get(bi)
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("b{}", bi + 1));
                props.insert(key, v.clone());
            }
            props.insert("values".into(), Value::Array(values));
            props.insert("band_names".into(), Value::Array(band_names));
            props.insert("band_descriptions".into(), Value::Array(band_descriptions));
            json!({
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "id": 0,
                    "geometry": { "type": "Point", "coordinates": [lon, lat] },
                    "properties": Value::Object(props),
                }],
            })
            .to_string()
        }
        WmsInfoFormat::TextPlain => {
            let mut out = format!(
                "GetFeatureInfo results:\nLayer '{layer}'\n  Coordinates: {lon}, {lat}\n"
            );
            for (bi, v) in values.iter().enumerate() {
                let key = band_names
                    .get(bi)
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("b{}", bi + 1));
                out.push_str(&format!("  {key} = {v}\n"));
            }
            out
        }
    };
    (Bytes::from(body), ct)
}

/// Unified HTTP wrapper for WMS handlers: converts `Err` to `ServiceExceptionReport` (respecting
/// `EXCEPTIONS=XML|JSON|BLANK`), and attaches `ETag` + `Geo` headers on `GetMap` `200 OK` responses.
pub(crate) fn finish_wms_response(
    engine: &TileEngine,
    params: Option<&WmsParams>,
    raw_query: &str,
    res: Result<(Bytes, &'static str), WmsError>,
    geo_meta: Option<([f64; 4], Option<u16>, bool)>,
    if_none_match: Option<&str>,
) -> Resp {
    match res {
        Ok((bytes, ct)) => {
            let mut resp = to_http_response(engine, Ok((bytes, ct)), if_none_match);
            if let Some((bbox, epsg, is_crs84)) = geo_meta {
                attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
            }
            resp
        }
        Err(err) => {
            let (is_130, exc_mode) = match params {
                Some(p) => (p.is_wms_130, p.exceptions),
                None => peek_wms_version_and_exceptions(raw_query),
            };
            wms_exception_response(is_130, exc_mode, &err)
        }
    }
}

/// Handle `GET /cog/wms`.
pub(super) async fn handle_cog_wms_resp(
    engine: &Arc<TileEngine>,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    if_none_match: Option<&str>,
) -> Resp {
    let params = match WmsParams::parse(raw_query) {
        Ok(p) => p,
        Err(e) => return finish_wms_response(engine, None, raw_query, Err(e), None, if_none_match),
    };
    let mut geo_meta = None;
    let res = handle_cog_wms_inner(engine, host, raw_query, pq, &params, &mut geo_meta).await;
    finish_wms_response(engine, Some(&params), raw_query, res, geo_meta, if_none_match)
}

async fn handle_cog_wms_inner(
    engine: &Arc<TileEngine>,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    params: &WmsParams,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), WmsError> {
    match params.request.as_str() {
        "getcapabilities" => {
            let cogs = open_query_urls(engine, &pq.urls, None).await?;
            let crs = engine.get_or_build_crs(&cogs[0])?;
            let full = cogs[0].index.full_res();
            let bounds = crs.wgs84_bounds(
                &full.pixel_to_crs,
                full.gcp_poly.as_deref(),
                full.width,
                full.height,
            );
            let native_epsg = cogs[0]
                .index
                .geo_keys
                .projected_cs_type
                .or(cogs[0].index.geo_keys.geographic_type)
                .filter(|&c| c != 32767);
            let xml = build_wms_capabilities(host, raw_query, bounds, native_epsg);
            Ok((Bytes::from(xml), "application/xml"))
        }
        "getmap" => {
            let (bbox, dst_crs, dst_epsg, is_crs84, out_w, out_h) = params.resolve_map_grid()?;
            let (fmt, ct) = parse_wms_format(
                params.format_raw.as_deref(),
                pq.webp_quality,
                pq.jpeg_quality,
            )
            .map_err(|e| WmsError::bad_request(WmsExceptionCode::InvalidFormat, e.to_string()))?;
            let bgcolor = params.effective_bgcolor(pq);
            let return_mask = params.transparent.unwrap_or(pq.return_mask);
            let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
            let full = cogs[0].index.full_res();
            let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(full) };
            let st = widest_sample_type(&cogs);
            let mut pq_wms = pq.clone();
            let mut bands = super::build_resolved_band_request_for_output(
                engine, &mut pq_wms, &cogs, None, db, st, fmt, ct,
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
            let render_fmt = if bgcolor.is_some()
                && !matches!(fmt, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64)
            {
                OutputFormat::RawRgba
            } else {
                fmt
            };
            let render_mask = if bgcolor.is_some() { true } else { return_mask };
            let data = render_crs_bbox(
                engine,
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
            )
            .await?;
            let (data, ct) = finalize_wms_image(
                data, fmt, ct, out_w, out_h, bbox, dst_epsg, return_mask, bgcolor,
            );
            *geo_meta = Some((bbox, Some(dst_epsg), is_crs84));
            Ok((data, ct))
        }
        "getfeatureinfo" => {
            let (bbox, dst_crs, _, _, out_w, out_h) = params.resolve_map_grid()?;
            let (col, row, info_fmt) = params.resolve_feature_info_pixel(out_w, out_h)?;
            let (lon, lat) = wms_pixel_to_lonlat(bbox, out_w, out_h, &dst_crs, col, row)?;
            let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
            let point_opt = match super::cog::sample_cog_point(engine, &cogs, pq, lon, lat).await {
                Ok(pt) => Some(pt),
                Err(EngineError::NotFound(_)) | Err(EngineError::NoContent) => None,
                Err(e) => return Err(e.into()),
            };
            Ok(format_feature_info(
                "cog",
                lon,
                lat,
                col,
                row,
                info_fmt,
                params.feature_count,
                point_opt,
            ))
        }
        other => Err(WmsError::bad_request(
            WmsExceptionCode::OperationNotSupported,
            format!("unsupported WMS REQUEST '{other}' (use GetCapabilities, GetMap, or GetFeatureInfo)"),
        )),
    }
}

/// Handle `GET /stac/wms` and `GET /collections/{c}/items/{i}/wms`.
pub(super) async fn handle_stac_wms(
    engine: &Arc<TileEngine>,
    stac_source: &StacSource,
    stac_prefix: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    if_none_match: Option<&str>,
) -> Resp {
    let params = match WmsParams::parse(raw_query) {
        Ok(p) => p,
        Err(e) => return finish_wms_response(engine, None, raw_query, Err(e), None, if_none_match),
    };
    let mut geo_meta = None;
    let res = handle_stac_wms_inner(
        engine,
        stac_source,
        stac_prefix,
        host,
        raw_query,
        pq,
        &params,
        &mut geo_meta,
    )
    .await;
    finish_wms_response(engine, Some(&params), raw_query, res, geo_meta, if_none_match)
}

#[allow(clippy::too_many_arguments)]
async fn handle_stac_wms_inner(
    engine: &Arc<TileEngine>,
    stac_source: &StacSource,
    stac_prefix: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    params: &WmsParams,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), WmsError> {
    let layer_name = if stac_prefix == "stac" { "stac" } else { stac_prefix };
    match params.request.as_str() {
        "getcapabilities" => {
            let item = stac_source.clone().load(engine).await?;
            let (bounds, extra_crs) = if let Ok((_, resolved, _)) =
                resolve_stac_poly(engine, &item, pq, None, None, false).await
            {
                let poly = resolved.as_polymorphic();
                let mut acc = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
                let mut crs_list = Vec::new();
                for asset in &poly {
                    if let Ok((_, _, _, _, b, _, nat_epsg, _)) = asset_crs_and_bounds(engine, asset) {
                        acc[0] = acc[0].min(b[0]);
                        acc[1] = acc[1].min(b[1]);
                        acc[2] = acc[2].max(b[2]);
                        acc[3] = acc[3].max(b[3]);
                        if let Some(c) = nat_epsg
                            && c != 4326
                            && c != 3857
                            && !crs_list.contains(&c)
                        {
                            crs_list.push(c);
                        }
                    }
                }
                let b = if acc.iter().all(|v| v.is_finite()) {
                    acc
                } else {
                    item.bbox.unwrap_or([-180.0, -90.0, 180.0, 90.0])
                };
                (b, crs_list)
            } else {
                (item.bbox.unwrap_or([-180.0, -90.0, 180.0, 90.0]), Vec::new())
            };
            let title = if item.id.is_empty() {
                "STAC Item".to_string()
            } else {
                item.id.clone()
            };
            let meta = WmsCapabilitiesMeta {
                service_title: "cogzilla STAC WMS".to_string(),
                layers: vec![WmsLayerMeta {
                    name: layer_name.to_string(),
                    title,
                    bounds,
                    extra_crs,
                    dimensions: Vec::new(),
                }],
            };
            let xml = build_wms_capabilities_for(host, stac_prefix, raw_query, &meta);
            Ok((Bytes::from(xml), "application/xml"))
        }
        "getmap" => {
            let (bbox, dst_crs, dst_epsg, is_crs84, out_w, out_h) = params.resolve_map_grid()?;
            let (fmt, ct) = parse_wms_format(
                params.format_raw.as_deref(),
                pq.webp_quality,
                pq.jpeg_quality,
            )
            .map_err(|e| WmsError::bad_request(WmsExceptionCode::InvalidFormat, e.to_string()))?;
            let bgcolor = params.effective_bgcolor(pq);
            let return_mask = params.transparent.unwrap_or(pq.return_mask);
            let item = stac_source.clone().load(engine).await?;
            let (names, resolved, rewritten_expr) =
                resolve_stac_poly(engine, &item, pq, pq.expr_raw.as_deref(), pq.nodata, true).await?;
            let mut pq_stac = pq.clone();
            let (assets, slot_bands) = expand_stac_asset_bidx(
                &mut pq_stac,
                &names,
                resolved.as_polymorphic(),
                rewritten_expr,
                true,
            )?;
            let first_cog = assets[0].as_cog().map(|c| c.as_ref());
            let db = if assets.len() > 1 { assets.len() as u16 } else { assets[0].band_count() };
            let st = widest_sample_type(&assets);
            let mut bands = build_resolved_band_request_for_assets(
                engine,
                &mut pq_stac,
                &assets,
                slot_bands.as_deref(),
                db,
                st,
                fmt,
                ct,
            )
            .await?;
            let fmt = geotiff_render_format(
                fmt,
                ct,
                &pq_stac,
                first_cog,
                &bands,
                st,
                slot_bands.is_none(),
            );
            if pq_stac.unscale {
                apply_unscale_cogs(&mut bands, &assets, slot_bands.as_deref());
            }
            let custom_lut = resolve_custom_lut_opt(&pq_stac, first_cog, &bands)?;
            let cf = pq_stac.parse_color_formula()?;
            let grid_asset = target_grid_asset(&assets, &bands);
            let resample = primary_resample(engine, &pq_stac, grid_asset, dst_epsg);
            let render_fmt = if bgcolor.is_some()
                && !matches!(fmt, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64)
            {
                OutputFormat::RawRgba
            } else {
                fmt
            };
            let render_mask = if bgcolor.is_some() { true } else { return_mask };
            let data = super::render_stac_raster_bbox_opt(
                engine,
                &assets,
                slot_bands.as_deref(),
                bbox,
                &dst_crs,
                false,
                out_w,
                out_h,
                None,
                &bands,
                resample,
                render_fmt,
                pq_stac.nodata,
                custom_lut.as_ref(),
                cf.as_ref(),
                render_mask,
                pq_stac.unscale,
            )
            .await?;
            let (data, ct) = finalize_wms_image(
                data, fmt, ct, out_w, out_h, bbox, dst_epsg, return_mask, bgcolor,
            );
            *geo_meta = Some((bbox, Some(dst_epsg), is_crs84));
            Ok((data, ct))
        }
        "getfeatureinfo" => {
            let (bbox, dst_crs, _, _, out_w, out_h) = params.resolve_map_grid()?;
            let (col, row, info_fmt) = params.resolve_feature_info_pixel(out_w, out_h)?;
            let (lon, lat) = wms_pixel_to_lonlat(bbox, out_w, out_h, &dst_crs, col, row)?;
            let point_opt = match sample_stac_point(
                engine,
                stac_source,
                stac_prefix,
                pq,
                lon,
                lat,
                lon,
                lat,
            )
            .await
            {
                Ok(pt) => Some(pt),
                Err(EngineError::NotFound(_)) | Err(EngineError::NoContent) => None,
                Err(e) => return Err(e.into()),
            };
            Ok(format_feature_info(
                layer_name,
                lon,
                lat,
                col,
                row,
                info_fmt,
                params.feature_count,
                point_opt,
            ))
        }
        other => Err(WmsError::bad_request(
            WmsExceptionCode::OperationNotSupported,
            format!("unsupported WMS REQUEST '{other}' (use GetCapabilities, GetMap, or GetFeatureInfo)"),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
async fn render_mosaic_wms_map(
    engine: &TileEngine,
    urls: &[String],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    dst_epsg: u16,
    is_crs84: bool,
    out_w: u32,
    out_h: u32,
    pq: &ParsedQuery,
    params: &WmsParams,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), WmsError> {
    let (fmt, ct) = parse_wms_format(
        params.format_raw.as_deref(),
        pq.webp_quality,
        pq.jpeg_quality,
    )
    .map_err(|e| WmsError::bad_request(WmsExceptionCode::InvalidFormat, e.to_string()))?;
    let bgcolor = params.effective_bgcolor(pq);
    let return_mask = params.transparent.unwrap_or(pq.return_mask);
    let mut pq_wms = pq.clone();
    let render_fmt = if bgcolor.is_some()
        && !matches!(fmt, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64)
    {
        pq_wms.return_mask = true;
        OutputFormat::RawRgba
    } else {
        pq_wms.return_mask = return_mask;
        fmt
    };
    let (data, _used) = render_mosaic_bbox_composite(
        engine,
        urls,
        bbox,
        dst_crs,
        out_w,
        out_h,
        None,
        &pq_wms,
        render_fmt,
        ct,
        dst_epsg,
    )
    .await?;
    let (data, ct) = finalize_wms_image(
        data, fmt, ct, out_w, out_h, bbox, dst_epsg, return_mask, bgcolor,
    );
    *geo_meta = Some((bbox, Some(dst_epsg), is_crs84));
    Ok((data, ct))
}

async fn sample_mosaic_wms_feature_info(
    engine: &TileEngine,
    layer_name: &str,
    urls: &[String],
    lon: f64,
    lat: f64,
    col: u32,
    row: u32,
    info_fmt: WmsInfoFormat,
    pq: &ParsedQuery,
    feature_count: usize,
) -> Result<(Bytes, &'static str), WmsError> {
    let point_opt = if urls.is_empty() {
        None
    } else {
        match super::mosaicjson::sample_mosaic_urls_point(
            engine,
            urls,
            lon,
            lat,
            pq,
            feature_count.min(16),
        )
        .await
        {
            Ok(assets) => Some(json!({ "coordinates": [lon, lat], "assets": assets })),
            Err(EngineError::NoContent) | Err(EngineError::NotFound(_)) => None,
            Err(e) => return Err(e.into()),
        }
    };
    Ok(format_feature_info(
        layer_name,
        lon,
        lat,
        col,
        row,
        info_fmt,
        feature_count,
        point_opt,
    ))
}

/// Handle `GET /mosaicjson/wms`.
pub(super) async fn handle_mosaicjson_wms_resp(
    engine: &TileEngine,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    if_none_match: Option<&str>,
) -> Resp {
    let params = match WmsParams::parse(raw_query) {
        Ok(p) => p,
        Err(e) => return finish_wms_response(engine, None, raw_query, Err(e), None, if_none_match),
    };
    let mut geo_meta = None;
    let res = handle_mosaicjson_wms_inner(engine, host, raw_query, pq, &params, &mut geo_meta).await;
    finish_wms_response(engine, Some(&params), raw_query, res, geo_meta, if_none_match)
}

async fn handle_mosaicjson_wms_inner(
    engine: &TileEngine,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    params: &WmsParams,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), WmsError> {
    let mj_url = pq
        .urls
        .first()
        .cloned()
        .ok_or_else(|| WmsError::bad_request(WmsExceptionCode::MissingParameterValue, "missing ?url="))?;
    let mj = load_mosaicjson(engine, &mj_url).await?;
    match params.request.as_str() {
        "getcapabilities" => {
            let title = mj
                .raw_json
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("MosaicJSON")
                .to_string();
            let meta = WmsCapabilitiesMeta {
                service_title: "cogzilla MosaicJSON WMS".to_string(),
                layers: vec![WmsLayerMeta {
                    name: "mosaicjson".to_string(),
                    title,
                    bounds: mj.bounds,
                    extra_crs: Vec::new(),
                    dimensions: Vec::new(),
                }],
            };
            let xml = build_wms_capabilities_for(host, "mosaicjson", raw_query, &meta);
            Ok((Bytes::from(xml), "application/xml"))
        }
        "getmap" => {
            let (bbox, dst_crs, dst_epsg, is_crs84, out_w, out_h) = params.resolve_map_grid()?;
            let wgs_bbox = bbox_to_wgs84(bbox, Some(&dst_crs))?;
            let urls = query_mosaicjson_wgs84_bbox(&mj, wgs_bbox);
            render_mosaic_wms_map(
                engine, &urls, bbox, &dst_crs, dst_epsg, is_crs84, out_w, out_h, pq, params, geo_meta,
            )
            .await
        }
        "getfeatureinfo" => {
            let (bbox, dst_crs, _, _, out_w, out_h) = params.resolve_map_grid()?;
            let (col, row, info_fmt) = params.resolve_feature_info_pixel(out_w, out_h)?;
            let (lon, lat) = wms_pixel_to_lonlat(bbox, out_w, out_h, &dst_crs, col, row)?;
            let (mx, my) = lonlat_deg_to_mercator(lon, lat);
            let urls = mj.query_bbox_3857(mx, my, mx, my);
            sample_mosaic_wms_feature_info(
                engine,
                "mosaicjson",
                &urls,
                lon,
                lat,
                col,
                row,
                info_fmt,
                pq,
                params.feature_count,
            )
            .await
        }
        other => Err(WmsError::bad_request(
            WmsExceptionCode::OperationNotSupported,
            format!("unsupported WMS REQUEST '{other}' (use GetCapabilities, GetMap, or GetFeatureInfo)"),
        )),
    }
}

/// Handle `GET /mosaic/{name}/wms`.
/// Validates WMS query parameters before catalog lookup so unparameterized OpenAPI checks
/// return `400` rather than `404`.
pub(super) async fn handle_catalog_wms_resp(
    engine: &TileEngine,
    cat_name: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    if_none_match: Option<&str>,
) -> Resp {
    let params = match WmsParams::parse(raw_query) {
        Ok(p) => p,
        Err(e) => return finish_wms_response(engine, None, raw_query, Err(e), None, if_none_match),
    };
    let mut geo_meta = None;
    let res =
        handle_catalog_wms_inner(engine, cat_name, host, raw_query, pq, &params, &mut geo_meta).await;
    finish_wms_response(engine, Some(&params), raw_query, res, geo_meta, if_none_match)
}

async fn handle_catalog_wms_inner(
    engine: &TileEngine,
    cat_name: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    params: &WmsParams,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), WmsError> {
    let catalog = engine.get_catalog(cat_name).ok_or_else(|| {
        WmsError::not_found(
            WmsExceptionCode::LayerNotDefined,
            format!("mosaic catalog '{cat_name}' not found"),
        )
    })?;
    match params.request.as_str() {
        "getcapabilities" => {
            let bounds = catalog.bounds_wgs84().unwrap_or([-180.0, -90.0, 180.0, 90.0]);
            let meta = WmsCapabilitiesMeta {
                service_title: format!("cogzilla Mosaic '{cat_name}' WMS"),
                layers: vec![WmsLayerMeta {
                    name: cat_name.to_string(),
                    title: cat_name.to_string(),
                    bounds,
                    extra_crs: Vec::new(),
                    dimensions: Vec::new(),
                }],
            };
            let prefix = format!("mosaic/{cat_name}");
            let xml = build_wms_capabilities_for(host, &prefix, raw_query, &meta);
            Ok((Bytes::from(xml), "application/xml"))
        }
        "getmap" => {
            let (bbox, dst_crs, dst_epsg, is_crs84, out_w, out_h) = params.resolve_map_grid()?;
            let wgs_bbox = bbox_to_wgs84(bbox, Some(&dst_crs))?;
            let b3857 = crate::catalog::wgs84_bbox_to_3857(wgs_bbox);
            let grid = cogzilla_raster::coverage::SampleGrid::for_image(out_w, out_h, true);
            let urls = catalog
                .query_bbox_3857_async(b3857[0], b3857[1], b3857[2], b3857[3], grid)
                .await?;
            render_mosaic_wms_map(
                engine, &urls, bbox, &dst_crs, dst_epsg, is_crs84, out_w, out_h, pq, params, geo_meta,
            )
            .await
        }
        "getfeatureinfo" => {
            let (bbox, dst_crs, _, _, out_w, out_h) = params.resolve_map_grid()?;
            let (col, row, info_fmt) = params.resolve_feature_info_pixel(out_w, out_h)?;
            let (lon, lat) = wms_pixel_to_lonlat(bbox, out_w, out_h, &dst_crs, col, row)?;
            let (mx, my) = lonlat_deg_to_mercator(lon, lat);
            let urls = catalog
                .query_bbox_3857_async(mx, my, mx, my, None)
                .await?;
            sample_mosaic_wms_feature_info(
                engine,
                cat_name,
                &urls,
                lon,
                lat,
                col,
                row,
                info_fmt,
                pq,
                params.feature_count,
            )
            .await
        }
        other => Err(WmsError::bad_request(
            WmsExceptionCode::OperationNotSupported,
            format!("unsupported WMS REQUEST '{other}' (use GetCapabilities, GetMap, or GetFeatureInfo)"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wms_130_axis_order_swaps_geographic_and_northing_easting_projected() {
        let p4326 = WmsParams::parse(
            "SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=EPSG:4326&BBOX=37.0,-123.0,38.0,-122.0&WIDTH=64&HEIGHT=64",
        ).unwrap();
        let (bb4326, _, epsg, is_crs84, _, _) = p4326.resolve_map_grid().unwrap();
        assert_eq!(epsg, 4326);
        assert!(!is_crs84);
        assert_eq!(bb4326, [-123.0, 37.0, -122.0, 38.0]);

        let p4269 = WmsParams::parse(
            "SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=EPSG:4269&BBOX=37.0,-123.0,38.0,-122.0&WIDTH=64&HEIGHT=64",
        ).unwrap();
        assert_eq!(p4269.resolve_map_grid().unwrap().0, [-123.0, 37.0, -122.0, 38.0]);

        let pcrs84 = WmsParams::parse(
            "SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=CRS:84&BBOX=-123.0,37.0,-122.0,38.0&WIDTH=64&HEIGHT=64",
        ).unwrap();
        let (bb_crs84, _, _, is_crs84_flag, _, _) = pcrs84.resolve_map_grid().unwrap();
        assert!(is_crs84_flag);
        assert_eq!(bb_crs84, [-123.0, 37.0, -122.0, 38.0]);

        let p111 = WmsParams::parse(
            "SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1&SRS=EPSG:4326&BBOX=-123.0,37.0,-122.0,38.0&WIDTH=64&HEIGHT=64",
        ).unwrap();
        assert_eq!(p111.resolve_map_grid().unwrap().0, [-123.0, 37.0, -122.0, 38.0]);

        // Projected Northing-Easting EPSG:3035 (LAEA Europe) & EPSG:2193 (NZTM2000) swap in 1.3.0
        let p3035_130 = WmsParams::parse(
            "SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=EPSG:3035&BBOX=2500000,4000000,2600000,4100000&WIDTH=64&HEIGHT=64",
        ).unwrap();
        assert_eq!(
            p3035_130.resolve_map_grid().unwrap().0,
            [4000000.0, 2500000.0, 4100000.0, 2600000.0]
        );
        let p3035_111 = WmsParams::parse(
            "SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1&SRS=EPSG:3035&BBOX=4000000,2500000,4100000,2600000&WIDTH=64&HEIGHT=64",
        ).unwrap();
        assert_eq!(
            p3035_111.resolve_map_grid().unwrap().0,
            [4000000.0, 2500000.0, 4100000.0, 2600000.0]
        );
        let p2193_130 = WmsParams::parse(
            "SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=EPSG:2193&BBOX=5400000,1700000,5500000,1800000&WIDTH=64&HEIGHT=64",
        ).unwrap();
        assert_eq!(
            p2193_130.resolve_map_grid().unwrap().0,
            [1700000.0, 5400000.0, 1800000.0, 5500000.0]
        );
    }

    #[test]
    fn wms_capabilities_includes_queryable_getfeatureinfo_and_extra_crs_bbox() {
        let meta = WmsCapabilitiesMeta {
            service_title: "cogzilla Test WMS".to_string(),
            layers: vec![WmsLayerMeta {
                name: "test".to_string(),
                title: "Test Layer".to_string(),
                bounds: [10.0, 48.0, 11.0, 49.0],
                extra_crs: vec![3035, 32632],
                dimensions: vec![WmsDimensionMeta {
                    name: "time".to_string(),
                    units: "ISO8601".to_string(),
                    unit_symbol: None,
                    default: Some("2024-01-01T00:00:00".to_string()),
                    nearest_value: true,
                    extent: "2024-01-01T00:00:00,2024-01-02T00:00:00".to_string(),
                }],
            }],
        };
        let xml = build_wms_capabilities_for(
            "https://example.com",
            "zarr",
            "url=a.zarr&REQUEST=GetCapabilities&I=0&J=0&TIME=2024-01-01",
            &meta,
        );
        assert!(xml.contains("<Layer queryable=\"1\">"));
        assert!(xml.contains("<GetFeatureInfo>"));
        assert!(xml.contains("<Format>application/geo+json</Format>"));
        assert!(xml.contains("<BoundingBox CRS=\"EPSG:3035\""));
        assert!(xml.contains("<BoundingBox CRS=\"EPSG:32632\""));
        assert!(xml.contains("<Dimension name=\"time\" units=\"ISO8601\" default=\"2024-01-01T00:00:00\" nearestValue=\"1\">"));
        assert!(xml.contains("https://example.com/zarr/wms?url=a.zarr&amp;"));
        assert!(!xml.contains("TIME="));
        assert!(!xml.contains("I=0"));
    }

    #[test]
    fn wms_getfeatureinfo_validates_ij_vs_xy_and_maps_pixel_centers() {
        let p130_xy = WmsParams::parse(
            "REQUEST=GetFeatureInfo&VERSION=1.3.0&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=10&HEIGHT=10&X=2&Y=3",
        ).unwrap();
        let err = p130_xy.resolve_feature_info_pixel(10, 10).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.code, WmsExceptionCode::InvalidPoint);

        let p130_oob = WmsParams::parse(
            "REQUEST=GetFeatureInfo&VERSION=1.3.0&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=10&HEIGHT=10&I=10&J=3",
        ).unwrap();
        assert_eq!(
            p130_oob.resolve_feature_info_pixel(10, 10).unwrap_err().code,
            WmsExceptionCode::InvalidPoint
        );

        let p111_ok = WmsParams::parse(
            "REQUEST=GetFeatureInfo&VERSION=1.1.1&SRS=EPSG:4326&BBOX=0,0,10,10&WIDTH=10&HEIGHT=10&X=2&Y=3&INFO_FORMAT=application/geo+json",
        ).unwrap();
        let (col, row, fmt) = p111_ok.resolve_feature_info_pixel(10, 10).unwrap();
        assert_eq!((col, row, fmt), (2, 3, WmsInfoFormat::GeoJson));
        let (lon, lat) = wms_pixel_to_lonlat(
            [0.0, 0.0, 10.0, 10.0],
            10,
            10,
            &cogzilla_proj::CrsModel::Geographic,
            col,
            row,
        ).unwrap();
        assert!((lon - 2.5).abs() < 1e-12);
        assert!((lat - 6.5).abs() < 1e-12);
    }

    #[test]
    fn wms_bgcolor_and_exceptions_xml_preserve_status_and_composite() {
        let mut rgba = vec![50u8, 50, 50, 255, 0, 0, 0, 0];
        crate::stats::composite_rgba_bgcolor(&mut rgba, [0x11, 0x22, 0x33]);
        assert_eq!(rgba, vec![50, 50, 50, 255, 0x11, 0x22, 0x33, 255]);

        let resp = wms_exception_response(
            true,
            WmsExceptions::Xml,
            &WmsError::bad_request(WmsExceptionCode::InvalidCrs, "bad crs"),
        );
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(resp.headers()["content-type"], "text/xml");

        let resp_111 = wms_exception_response(
            false,
            WmsExceptions::Xml,
            &WmsError::not_found(WmsExceptionCode::LayerNotDefined, "missing"),
        );
        assert_eq!(resp_111.status(), StatusCode::NOT_FOUND);
        assert_eq!(resp_111.headers()["content-type"], "application/vnd.ogc.se_xml");
    }
}
