use super::*;

/// A pgSTAC route's answer with the `Cache-Control` the tiles carry, as titiler-pgstac
/// puts one on what it serves: on what a `GET` found, never on an error, and not where
/// one is already set.
#[cfg(feature = "pgstac")]
pub(super) fn pgstac_cacheable(mut resp: Resp, method: &Method) -> Resp {
    if *method == Method::GET && resp.status().is_success() && !resp.headers().contains_key(CACHE_CONTROL) {
        resp.headers_mut().insert(CACHE_CONTROL, cache_control_header().clone());
    }
    resp
}

pub(super) fn cache_control_header() -> &'static HeaderValue {
    crate::config::Config::global().cache_control_header()
}

pub(super) fn etag_matches(if_none_match: &str, etag: &str) -> bool {
    let trimmed = if_none_match.trim();
    if trimmed == "*" {
        return true;
    }
    let target = etag.strip_prefix("W/").unwrap_or(etag);
    for part in trimmed.split(',') {
        let cand = part.trim().strip_prefix("W/").unwrap_or(part.trim());
        if cand == target {
            return true;
        }
    }
    false
}

pub(super) fn attach_geo_headers<B>(
    resp: &mut Response<B>,
    bbox: [f64; 4],
    epsg: Option<u16>,
    is_crs84: bool,
) {
    if resp.status() != StatusCode::OK {
        return;
    }
    if let Ok(hv) = HeaderValue::from_str(&format!(
        "{},{},{},{}",
        bbox[0], bbox[1], bbox[2], bbox[3]
    )) {
        resp.headers_mut()
            .insert(HeaderName::from_static("content-bbox"), hv);
    }
    let crs_hv = if is_crs84 {
        Some(HeaderValue::from_static(
            "<http://www.opengis.net/def/crs/OGC/0/CRS84>",
        ))
    } else if let Some(code) = epsg {
        match code {
            3857 => Some(HeaderValue::from_static(
                "<http://www.opengis.net/def/crs/EPSG/0/3857>",
            )),
            4326 => Some(HeaderValue::from_static(
                "<http://www.opengis.net/def/crs/EPSG/0/4326>",
            )),
            other => HeaderValue::from_str(&format!(
                "<http://www.opengis.net/def/crs/EPSG/0/{other}>"
            ))
            .ok(),
        }
    } else {
        None
    };
    if let Some(hv) = crs_hv {
        resp.headers_mut()
            .insert(HeaderName::from_static("content-crs"), hv);
    }
}

#[derive(Clone, Copy)]
pub(super) struct TileGeoOpts {
    buffer: f32,
    tile_size: u32,
    has_explicit_ts: bool,
}

impl TileGeoOpts {
    pub(super) fn from_pq(pq: &ParsedQuery) -> Self {
        let has_explicit_ts = pq
            .keys
            .iter()
            .any(|k| matches!(k.as_str(), "tile_size" | "tilesize" | "size" | "scale"));
        Self {
            buffer: pq.buffer,
            tile_size: pq.tile_size,
            has_explicit_ts,
        }
    }
}

pub(super) fn attach_tile_geo_headers<B>(
    resp: &mut Response<B>,
    tms: &str,
    z: u8,
    x: u32,
    y: u32,
    scale_opt: Option<u32>,
    pq: &ParsedQuery,
) {
    attach_tile_geo_headers_opts(resp, tms, z, x, y, scale_opt, TileGeoOpts::from_pq(pq));
}

pub(super) fn attach_tile_geo_headers_opts<B>(
    resp: &mut Response<B>,
    tms: &str,
    z: u8,
    x: u32,
    y: u32,
    scale_opt: Option<u32>,
    opts: TileGeoOpts,
) {
    if resp.status() != StatusCode::OK {
        return;
    }
    if tms == "WebMercatorQuad" {
        let ts = scale_opt
            .map(|sc| sc.saturating_mul(256))
            .unwrap_or(if opts.has_explicit_ts { opts.tile_size } else { 256 });
        let bbox = web_mercator_buffered_3857_bbox(z, x, y, opts.buffer, ts);
        attach_geo_headers(resp, bbox, Some(3857), false);
    } else if let Some(tms_def) = cogzilla_tms::lookup_tms(tms)
        && let Some(m) = tms_def.matrix(z)
    {
        let base_ts = m.tile_width.clamp(64, 4096);
        let ts = scale_opt
            .map(|sc| sc.saturating_mul(base_ts))
            .unwrap_or(if opts.has_explicit_ts { opts.tile_size } else { base_ts });
        if let Some(bbox) = tms_def.tile_bounds(z, x, y, opts.buffer, ts) {
            let is_crs84 = tms == "WorldCRS84Quad";
            attach_geo_headers(resp, bbox, Some(tms_def.epsg), is_crs84);
        }
    }
}

pub(super) fn to_http_response(
    engine: &TileEngine,
    res: Result<(Bytes, &'static str), EngineError>,
    if_none_match: Option<&str>,
) -> Resp {
    match res {
        Ok((bytes, content_type)) => {
            let is_binary_tile = content_type.starts_with("image/")
                || content_type == "application/octet-stream"
                || content_type == "application/x-binary";
            let etag = is_binary_tile.then(|| crate::tile_cache::compute_tile_etag(None, &bytes));
            binary_or_plain_response(engine, bytes, content_type, etag, if_none_match)
        }
        Err(EngineError::Shared(inner)) => error_to_http_response(&inner),
        Err(e) => error_to_http_response(&e),
    }
}

pub(super) fn to_http_response_cached(
    engine: &TileEngine,
    res: Result<crate::tile_cache::CachedTile, EngineError>,
    if_none_match: Option<&str>,
) -> Resp {
    match res {
        Ok(tile) => {
            binary_or_plain_response(engine, tile.bytes, tile.content_type, tile.etag, if_none_match)
        }
        Err(EngineError::Shared(inner)) => error_to_http_response(&inner),
        Err(e) => error_to_http_response(&e),
    }
}

pub(super) fn binary_or_plain_response(
    engine: &TileEngine,
    bytes: Bytes,
    content_type: &'static str,
    etag: Option<HeaderValue>,
    if_none_match: Option<&str>,
) -> Resp {
    if let Some(etag_hv) = etag {
        if let Some(inm) = if_none_match
            && let Ok(etag_str) = etag_hv.to_str()
                && etag_matches(inm, etag_str) {
                    engine
                        .stats
                        .http_304_not_modified
                        .fetch_add(1, Ordering::Relaxed);
                    let mut resp = Response::new(RespBody::empty());
                    *resp.status_mut() = StatusCode::NOT_MODIFIED;
                    resp.headers_mut().insert(ETAG, etag_hv);
                    resp.headers_mut()
                        .insert(CACHE_CONTROL, cache_control_header().clone());
                    resp.headers_mut()
                        .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
                    return resp;
                }
        let mut resp = plain_resp(StatusCode::OK, bytes, content_type);
        resp.headers_mut().insert(ETAG, etag_hv);
        resp.headers_mut()
            .insert(CACHE_CONTROL, cache_control_header().clone());
        resp
    } else {
        plain_resp(StatusCode::OK, bytes, content_type)
    }
}

pub(super) fn json_error_full_resp(status: StatusCode, msg: &str) -> Response<Full<Bytes>> {
    let body = serde_json::json!({ "detail": msg }).to_string();
    plain_full_resp(status, Bytes::from(body), "application/json")
}

pub(super) fn json_error_resp(status: StatusCode, msg: &str) -> Resp {
    json_error_full_resp(status, msg).map(RespBody::Full)
}

/// Semantic failure class shared across all five route families (`/cog`, `/stac`,
/// `/mosaicjson`, `/searches`, `/zarr`).
///
/// Server-wide HTTP status rule:
/// - Client / request / malformed-source fault -> `400 Bad Request` ([`Self::ClientFault`])
/// - Origin auth / access refusal -> `403 Forbidden` ([`Self::Forbidden`])
/// - Missing resource or out-of-footprint target -> `404 Not Found` ([`Self::NotFound`])
/// - Feature not implemented by this build (unsupported codec, predictor, sample format,
///   or GCP count) -> `501 Not Implemented` ([`Self::NotImplemented`])
/// - Origin / store / decode fault -> `502 Bad Gateway` ([`Self::UpstreamFault`])
/// - Origin timeout -> `504 Gateway Timeout` ([`Self::UpstreamTimeout`])
/// - Unexpected internal error -> `500 Internal Server Error` ([`Self::Internal`])
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HttpErrorClass {
    ClientFault,
    Forbidden,
    NotFound,
    NotImplemented,
    UpstreamFault,
    UpstreamTimeout,
    Internal,
}

impl HttpErrorClass {
    pub(crate) const fn status(self) -> StatusCode {
        match self {
            Self::ClientFault => StatusCode::BAD_REQUEST,
            Self::Forbidden => StatusCode::FORBIDDEN,
            Self::NotFound => StatusCode::NOT_FOUND,
            Self::NotImplemented => StatusCode::NOT_IMPLEMENTED,
            Self::UpstreamFault => StatusCode::BAD_GATEWAY,
            Self::UpstreamTimeout => StatusCode::GATEWAY_TIMEOUT,
            Self::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

pub(crate) fn classify_tiff_error(err: &cogzilla_tiff::TiffError) -> HttpErrorClass {
    match err {
        cogzilla_tiff::TiffError::UnsupportedCompression(_)
        | cogzilla_tiff::TiffError::UnsupportedPredictor(_)
        | cogzilla_tiff::TiffError::UnsupportedSampleFormat { .. }
        | cogzilla_tiff::TiffError::UnsupportedGcpGeoreferencing(_) => {
            HttpErrorClass::NotImplemented
        }
        _ => HttpErrorClass::ClientFault,
    }
}

pub(crate) fn classify_io_error(io_e: &cogzilla_io::IoError) -> HttpErrorClass {
    match io_e.root() {
        cogzilla_io::IoError::InvalidUri(_)
        | cogzilla_io::IoError::InvalidZone(_) => HttpErrorClass::ClientFault,
        cogzilla_io::IoError::Unsupported(_) => HttpErrorClass::NotImplemented,
        cogzilla_io::IoError::Tiff(e) => classify_tiff_error(e),
        cogzilla_io::IoError::Codec(cogzilla_codec::CodecError::Unsupported(_)) => {
            HttpErrorClass::NotImplemented
        }
        cogzilla_io::IoError::Codec(_) => HttpErrorClass::UpstreamFault,
        cogzilla_io::IoError::Forbidden(_)
        | cogzilla_io::IoError::HttpStatus {
            status: 401 | 403, ..
        } => HttpErrorClass::Forbidden,
        cogzilla_io::IoError::HttpStatus { status: 404, .. } => HttpErrorClass::NotFound,
        cogzilla_io::IoError::HttpStatus {
            status: 408 | 504, ..
        } => HttpErrorClass::UpstreamTimeout,
        cogzilla_io::IoError::HttpStatus { .. }
        | cogzilla_io::IoError::RangeNotSupported { .. }
        | cogzilla_io::IoError::SourceChanged { .. }
        | cogzilla_io::IoError::ResponseTooLarge { .. } => HttpErrorClass::UpstreamFault,
        cogzilla_io::IoError::Http(req_err) => {
            let mut src: Option<&(dyn std::error::Error + 'static)> =
                std::error::Error::source(req_err);
            while let Some(s) = src {
                if matches!(
                    s.downcast_ref::<cogzilla_io::IoError>(),
                    Some(cogzilla_io::IoError::Forbidden(_))
                ) {
                    return HttpErrorClass::Forbidden;
                }
                src = s.source();
            }
            if req_err.is_timeout() {
                HttpErrorClass::UpstreamTimeout
            } else {
                HttpErrorClass::UpstreamFault
            }
        }
        cogzilla_io::IoError::Fs(io_err) if io_err.kind() == std::io::ErrorKind::NotFound => {
            HttpErrorClass::NotFound
        }
        _ => HttpErrorClass::Internal,
    }
}

pub(super) fn error_to_full_http_response(err: &EngineError) -> Response<Full<Bytes>> {
    match err {
        EngineError::Shared(inner) => error_to_full_http_response(inner),
        EngineError::NoContent => Response::builder()
            .status(StatusCode::NO_CONTENT)
            .header("access-control-allow-origin", "*")
            .body(Full::new(Bytes::new()))
            .unwrap(),
        EngineError::MethodNotAllowed(allow) => method_not_allowed_opt(Some(allow)).map(|b| match b {
            RespBody::Full(f) => f,
            RespBody::Stream(_) => Full::new(Bytes::new()),
        }),
        EngineError::NotFound(msg) => json_error_full_resp(HttpErrorClass::NotFound.status(), msg),
        EngineError::NotImplemented(msg) => {
            json_error_full_resp(HttpErrorClass::NotImplemented.status(), msg)
        }
        EngineError::BadGateway(msg) => json_error_full_resp(HttpErrorClass::UpstreamFault.status(), msg),
        EngineError::BadRequest(msg) => json_error_full_resp(HttpErrorClass::ClientFault.status(), msg),
        EngineError::PayloadTooLarge(msg) => json_error_full_resp(StatusCode::PAYLOAD_TOO_LARGE, msg),
        EngineError::RequestTimeout(msg) => json_error_full_resp(StatusCode::REQUEST_TIMEOUT, msg),
        // The file is in a coordinate system this server cannot place. That is a
        // property of the requested source, not a server fault.
        EngineError::Proj(e) => json_error_full_resp(HttpErrorClass::ClientFault.status(), &e.to_string()),
        EngineError::Io(io_e) => {
            let class = classify_io_error(io_e);
            let status = class.status();
            match io_e.root() {
                cogzilla_io::IoError::HttpStatus {
                    status: code @ (401 | 403),
                    url,
                } => json_error_full_resp(
                    status,
                    &format!("origin refused access (HTTP {code}) fetching {url}"),
                ),
                e @ cogzilla_io::IoError::SourceChanged { .. } => {
                    let mut r = json_error_full_resp(status, &e.to_string());
                    r.headers_mut()
                        .insert("x-cogzilla-retry", HeaderValue::from_static("1"));
                    r
                }
                e @ cogzilla_io::IoError::Http(req_err) => {
                    let mut src: Option<&(dyn std::error::Error + 'static)> =
                        std::error::Error::source(req_err);
                    while let Some(s) = src {
                        if let Some(cogzilla_io::IoError::Forbidden(u)) =
                            s.downcast_ref::<cogzilla_io::IoError>()
                        {
                            return json_error_full_resp(
                                status,
                                &cogzilla_io::IoError::Forbidden(u.clone()).to_string(),
                            );
                        }
                        src = s.source();
                    }
                    if req_err.is_timeout() {
                        json_error_full_resp(status, &format!("upstream timeout: {e}"))
                    } else {
                        json_error_full_resp(status, &e.to_string())
                    }
                }
                e => {
                    if class == HttpErrorClass::Internal {
                        tracing::warn!(error = %e, "request failed with 500");
                    }
                    json_error_full_resp(status, &e.to_string())
                }
            }
        }
    }
}

/// Convert an [`EngineError`] into an HTTP JSON response using [`HttpErrorClass`].
pub(super) fn error_to_http_response(err: &EngineError) -> Resp {
    error_to_full_http_response(err).map(RespBody::Full)
}

