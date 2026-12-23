use crate::engine::TileEngine;
use crate::http::array_resolve::attach_x_assets;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{plain_full_resp, plain_resp, web_mercator_buffered_3857_bbox};
use crate::http::{Resp, RespBody};
use bytes::Bytes;
use cogzilla_tiler::TilerError;
use http_body_util::Full;
#[cfg(feature = "pgstac")]
use hyper::Method;
use hyper::header::{
    ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderName, HeaderValue,
};
use hyper::{Response, StatusCode};
#[cfg(feature = "pgstac")]
pub(super) fn pgstac_cacheable(mut resp: Resp, method: &Method) -> Resp {
    if *method == Method::GET
        && resp.status().is_success()
        && !resp.headers().contains_key(CACHE_CONTROL)
    {
        resp.headers_mut()
            .insert(CACHE_CONTROL, cache_control_header().clone());
    }
    resp
}

/// Build a FastAPI validation error. An explicit JSON null input differs from an absent input.
pub(super) fn fastapi_detail_resp(
    kind: &str,
    loc: &[&str],
    msg: &str,
    input: Option<serde_json::Value>,
    ctx: Option<serde_json::Value>,
) -> Resp {
    let mut entry = serde_json::json!({ "type": kind, "loc": loc, "msg": msg });
    if let Some(input) = input {
        entry["input"] = input;
    }
    if let Some(ctx) = ctx {
        entry["ctx"] = ctx;
    }
    let body = serde_json::json!({ "detail": [entry] });
    plain_resp(
        StatusCode::UNPROCESSABLE_ENTITY,
        body.to_string(),
        "application/json",
    )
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
    let mut in_quotes = false;
    let mut start = 0;
    for (idx, ch) in trimmed.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => {
                let p = trimmed[start..idx].trim();
                if p == "*" || p.strip_prefix("W/").unwrap_or(p) == target {
                    return true;
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let p = trimmed[start..].trim();
    p == "*" || p.strip_prefix("W/").unwrap_or(p) == target
}

pub(super) fn attach_geo_headers<B>(
    resp: &mut Response<B>,
    bbox: [f64; 4],
    epsg: Option<u16>,
    is_crs84: bool,
) {
    attach_geo_headers_formatted(resp, bbox, epsg, is_crs84, false);
}

pub(in crate::http) fn attach_geo_headers_formatted<B>(
    resp: &mut Response<B>,
    bbox: [f64; 4],
    epsg: Option<u16>,
    is_crs84: bool,
    use_python_float: bool,
) {
    if resp.status() != StatusCode::OK {
        return;
    }
    let bbox_str = if use_python_float {
        bbox.map(cogzilla_tiler::text::python_float).join(",")
    } else {
        format!("{},{},{},{}", bbox[0], bbox[1], bbox[2], bbox[3])
    };
    if let Ok(hv) = HeaderValue::from_str(&bbox_str) {
        resp.headers_mut()
            .insert(HeaderName::from_static("content-bbox"), hv);
    }
    let crs_hv = if is_crs84 {
        Some(HeaderValue::from_static(
            "<http://www.opengis.net/def/crs/OGC/0/CRS84>",
        ))
    } else {
        match epsg {
            Some(3857) => Some(HeaderValue::from_static(
                "<http://www.opengis.net/def/crs/EPSG/0/3857>",
            )),
            Some(4326) => Some(HeaderValue::from_static(
                "<http://www.opengis.net/def/crs/EPSG/0/4326>",
            )),
            Some(other) => {
                HeaderValue::from_str(&format!("<http://www.opengis.net/def/crs/EPSG/0/{other}>"))
                    .ok()
            }
            None => None,
        }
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
    pub(super) use_python_float: bool,
}

impl TileGeoOpts {
    pub(super) fn from_pq(pq: &ParsedQuery) -> Self {
        Self {
            buffer: pq.buffer,
            tile_size: pq.tile_size,
            has_explicit_ts: pq.has_explicit_tile_size(),
            use_python_float: false,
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
    let eff_ts = |base: u32| {
        scale_opt
            .map(|sc| sc.saturating_mul(base))
            .unwrap_or(if opts.has_explicit_ts {
                opts.tile_size
            } else {
                base
            })
    };
    if tms == "WebMercatorQuad" {
        let bbox = web_mercator_buffered_3857_bbox(z, x, y, opts.buffer, eff_ts(256));
        attach_geo_headers_formatted(resp, bbox, Some(3857), false, opts.use_python_float);
    } else if let Some(tms_def) = cogzilla_tiler::lookup_tms(tms)
        && let Some(m) = tms_def.matrix(z)
        && let Some(bbox) =
            m.buffered_tile_bounds(x, y, opts.buffer, eff_ts(m.tile_width.clamp(64, 4096)))
    {
        attach_geo_headers_formatted(
            resp,
            bbox,
            u16::try_from(tms_def.epsg).ok(),
            !opts.use_python_float && tms == "WorldCRS84Quad",
            opts.use_python_float,
        );
    }
}

pub(super) fn attach_geo_and_assets(
    resp: &mut Resp,
    geo_meta: Option<([f64; 4], Option<u16>, bool)>,
    x_assets: &[String],
) {
    if let Some((bbox, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(resp, bbox, epsg, is_crs84);
    }
    attach_x_assets(resp, x_assets);
}

/// Response metadata gathered by mosaic routes: geo headers, `X-Assets`, and assets skipped as
/// unreadable (`X-Failed-Assets`).
#[derive(Default)]
pub(super) struct MosaicResponseMeta {
    pub(super) geo_meta: Option<([f64; 4], Option<u16>, bool)>,
    pub(super) x_assets: Vec<String>,
    pub(super) failed_assets: Vec<String>,
}

/// Build a mosaic route response; a partial result (non-empty `failed_assets`) is always a `200`
/// with `X-Failed-Assets`, `Cache-Control: no-store`, and no `ETag`, never a `304`.
pub(super) fn finish_mosaic_response(
    engine: &TileEngine,
    res: Result<(Bytes, &'static str), TilerError>,
    if_none_match: Option<&str>,
    meta: MosaicResponseMeta,
) -> Resp {
    if !meta.failed_assets.is_empty()
        && let Ok((bytes, content_type)) = res
    {
        let mut resp = plain_resp(StatusCode::OK, bytes, content_type);
        crate::tile_cache::attach_failed_assets(&mut resp, &meta.failed_assets);
        attach_geo_and_assets(&mut resp, meta.geo_meta, &meta.x_assets);
        return resp;
    }
    let mut resp = to_http_response(engine, res, if_none_match);
    attach_geo_and_assets(&mut resp, meta.geo_meta, &meta.x_assets);
    resp
}

pub(super) fn json_full_ok(
    val: &impl serde::Serialize,
    content_type: &'static str,
) -> Response<Full<Bytes>> {
    let body = serde_json::to_vec(val).unwrap_or_default();
    let mut resp = plain_full_resp(StatusCode::OK, Bytes::from(body), content_type);
    super::finalize::append_vary_accept(resp.headers_mut());
    resp
}

pub(super) fn json_ok(val: &serde_json::Value, content_type: &'static str) -> Resp {
    json_full_ok(val, content_type).map(RespBody::Full)
}

#[inline]
pub(super) fn json_payload_ok(
    body: serde_json::Value,
) -> Result<(Bytes, &'static str), TilerError> {
    Ok((Bytes::from(body.to_string()), "application/json"))
}

pub(in crate::http) fn cached_binary_response(
    body: Bytes,
    content_type: &'static str,
    etag: Option<HeaderValue>,
    etag_key: Option<&str>,
    cache_control: HeaderValue,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag_hv = etag.unwrap_or_else(|| crate::tile_cache::compute_tile_etag(etag_key, &body));
    tagged_binary_response(body, content_type, etag_hv, cache_control, if_none_match)
}

pub(in crate::http) fn tagged_binary_response(
    body: Bytes,
    content_type: &'static str,
    etag: HeaderValue,
    cache_control: HeaderValue,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    if let Some(inm) = if_none_match
        && etag.to_str().is_ok_and(|s| etag_matches(inm, s))
    {
        let mut resp = Response::new(Full::new(Bytes::new()));
        *resp.status_mut() = StatusCode::NOT_MODIFIED;
        resp.headers_mut().insert(ETAG, etag);
        resp.headers_mut().insert(CACHE_CONTROL, cache_control);
        resp.headers_mut()
            .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
        if crate::http::router::is_compressible_content_type(content_type) {
            crate::http::finalize::append_vary_accept_encoding(resp.headers_mut());
        }
        return resp;
    }
    let mut resp = Response::new(Full::new(body));
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut().insert(ETAG, etag);
    resp.headers_mut().insert(CACHE_CONTROL, cache_control);
    resp.headers_mut()
        .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}

pub(super) fn to_http_response_tagged(
    res: Result<(Bytes, &'static str), TilerError>,
    if_none_match: Option<&str>,
) -> Resp {
    match res {
        Ok((bytes, content_type)) => {
            let etag = crate::tile_cache::compute_tile_etag(None, &bytes);
            tagged_binary_response(
                bytes,
                content_type,
                etag,
                cache_control_header().clone(),
                if_none_match,
            )
            .map(RespBody::Full)
        }
        Err(e) => error_to_http_response(&e),
    }
}

pub(super) fn to_http_response(
    _engine: &TileEngine,
    res: Result<(Bytes, &'static str), TilerError>,
    if_none_match: Option<&str>,
) -> Resp {
    match res {
        Ok((bytes, content_type)) => {
            let etag = crate::is_binary_content_type(content_type)
                .then(|| crate::tile_cache::compute_tile_etag(None, &bytes));
            binary_or_plain_response(bytes, content_type, etag, if_none_match)
        }
        Err(e) => error_to_http_response(&e),
    }
}

pub(super) fn to_http_response_cached(
    _engine: &TileEngine,
    res: Result<crate::tile_cache::CachedTile, TilerError>,
    if_none_match: Option<&str>,
) -> Resp {
    match res {
        Ok(tile) => {
            let has_failed = tile.has_failed_assets();
            let mut resp = if has_failed {
                plain_resp(StatusCode::OK, tile.bytes, tile.content_type)
            } else {
                binary_or_plain_response(tile.bytes, tile.content_type, tile.etag, if_none_match)
            };
            crate::tile_cache::attach_cached_headers(&mut resp, &tile.extra_headers, has_failed);
            resp
        }
        Err(e) => error_to_http_response(&e),
    }
}

fn binary_or_plain_response(
    bytes: Bytes,
    content_type: &'static str,
    etag: Option<HeaderValue>,
    if_none_match: Option<&str>,
) -> Resp {
    let Some(etag_hv) = etag else {
        if if_none_match.is_some_and(|inm| inm.trim() == "*") {
            let mut resp = Response::new(RespBody::empty());
            *resp.status_mut() = StatusCode::NOT_MODIFIED;
            resp.headers_mut()
                .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            if crate::http::router::is_compressible_content_type(content_type) {
                crate::http::finalize::append_vary_accept_encoding(resp.headers_mut());
            }
            return resp;
        }
        return plain_resp(StatusCode::OK, bytes, content_type);
    };
    tagged_binary_response(
        bytes,
        content_type,
        etag_hv,
        cache_control_header().clone(),
        if_none_match,
    )
    .map(RespBody::Full)
}

fn json_error_full_resp(status: StatusCode, msg: &str) -> Response<Full<Bytes>> {
    plain_full_resp(
        status,
        Bytes::from(serde_json::json!({ "detail": msg }).to_string()),
        "application/json",
    )
}

pub(super) fn json_error_resp(status: StatusCode, msg: &str) -> Resp {
    json_error_full_resp(status, msg).map(RespBody::Full)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HttpErrorClass {
    ClientClosed,
    ClientFault,
    PayloadTooLarge,
    Forbidden,
    NotFound,
    NotImplemented,
    UpstreamFault,
    UpstreamTimeout,
    Internal,
}

impl HttpErrorClass {
    pub(crate) fn from_kind(kind: cogzilla_tiler::ErrorKind) -> Self {
        use cogzilla_tiler::ErrorKind;
        match kind {
            ErrorKind::Cancelled => Self::ClientClosed,
            ErrorKind::InvalidInput | ErrorKind::Corrupt => Self::ClientFault,
            ErrorKind::NotFound | ErrorKind::OutOfBounds => Self::NotFound,
            ErrorKind::Forbidden => Self::Forbidden,
            ErrorKind::Unsupported => Self::NotImplemented,
            ErrorKind::LimitExceeded => Self::PayloadTooLarge,
            ErrorKind::Upstream => Self::UpstreamFault,
            ErrorKind::Timeout => Self::UpstreamTimeout,
            ErrorKind::Io | ErrorKind::Internal | _ => Self::Internal,
        }
    }

    pub(crate) const fn status(self) -> StatusCode {
        match self {
            Self::ClientClosed => match StatusCode::from_u16(499) {
                Ok(status) => status,
                Err(_) => unreachable!(),
            },
            Self::ClientFault => StatusCode::BAD_REQUEST,
            Self::PayloadTooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            Self::Forbidden => StatusCode::FORBIDDEN,
            Self::NotFound => StatusCode::NOT_FOUND,
            Self::NotImplemented => StatusCode::NOT_IMPLEMENTED,
            Self::UpstreamFault => StatusCode::BAD_GATEWAY,
            Self::UpstreamTimeout => StatusCode::GATEWAY_TIMEOUT,
            Self::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

pub(crate) fn classify_io_error(io_e: &cogzilla_tiler::IoError) -> HttpErrorClass {
    use cogzilla_tiler::CodecError;
    use cogzilla_tiler::IoError;
    match io_e.root() {
        // Invalid TIFF tile coordinates remain a client input error.
        IoError::Tiff(cogzilla_tiler::TiffError::TileOutOfRange { .. }) => {
            HttpErrorClass::ClientFault
        }
        IoError::Tiff(e) => HttpErrorClass::from_kind(e.kind()),
        IoError::Fs(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            HttpErrorClass::Internal
        }
        IoError::RangeNotSupported { .. } | IoError::ResponseTooLarge { .. } => {
            HttpErrorClass::UpstreamFault
        }
        IoError::Codec(e) if !matches!(e, CodecError::Unsupported(_)) => {
            HttpErrorClass::UpstreamFault
        }
        other => HttpErrorClass::from_kind(other.kind()),
    }
}

pub(super) fn log_working_mem_rejection(work_err: &cogzilla_tiler::WorkError) {
    match work_err {
        cogzilla_tiler::WorkError::TooLarge { needed, limit } => {
            tracing::warn!(
                reason = "too_large",
                needed_bytes = *needed,
                limit_bytes = *limit,
                "working-memory reservation rejected"
            );
        }
        cogzilla_tiler::WorkError::Busy {
            needed,
            available,
            limit,
        } => {
            tracing::warn!(
                reason = "busy",
                needed_bytes = *needed,
                available_bytes = *available,
                limit_bytes = *limit,
                live_bytes = limit.saturating_sub(*available),
                "working-memory reservation rejected"
            );
        }
        cogzilla_tiler::WorkError::Cancelled => {}
    }
}

/// Private typed response extension signaling that a `SourceChanged` error on an idempotent
/// `GET`/`HEAD` request may be replayed once by the HTTP router after bumping the tile-cache
/// epoch. Never serialized as an HTTP header.
#[derive(Clone, Copy, Debug)]
pub(super) struct RetryOnSourceChanged;

/// Private typed response extension marking a `404` for a request that lies off the data, as
/// opposed to a resource that does not exist. WMS answers it with a blank map.
#[derive(Clone, Copy, Debug)]
pub(super) struct OutOfCoverage;

pub(super) fn error_to_full_http_response(err: &TilerError) -> Response<Full<Bytes>> {
    match err {
        TilerError::Shared(inner) => error_to_full_http_response(inner),
        TilerError::Empty => {
            let mut resp = Response::new(Full::new(Bytes::new()));
            *resp.status_mut() = StatusCode::NO_CONTENT;
            resp.headers_mut()
                .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            resp
        }
        TilerError::OutOfBounds(msg) => {
            let mut resp = json_error_full_resp(HttpErrorClass::NotFound.status(), msg);
            resp.extensions_mut().insert(OutOfCoverage);
            resp
        }
        TilerError::NotFound(msg)
        | TilerError::NotImplemented(msg)
        | TilerError::Upstream(msg)
        | TilerError::BadRequest(msg)
        | TilerError::LimitExceeded(msg) => {
            json_error_full_resp(HttpErrorClass::from_kind(err.kind()).status(), msg)
        }
        TilerError::Zonal(_) | TilerError::Catalog(_) => json_error_full_resp(
            HttpErrorClass::from_kind(err.kind()).status(),
            &err.to_string(),
        ),
        TilerError::RequestTimeout(msg) => json_error_full_resp(StatusCode::REQUEST_TIMEOUT, msg),
        TilerError::Work(work_err) => {
            log_working_mem_rejection(work_err);
            match work_err {
                cogzilla_tiler::WorkError::Cancelled => json_error_full_resp(
                    HttpErrorClass::ClientClosed.status(),
                    &work_err.to_string(),
                ),
                cogzilla_tiler::WorkError::TooLarge { .. } => {
                    json_error_full_resp(StatusCode::PAYLOAD_TOO_LARGE, &work_err.to_string())
                }
                cogzilla_tiler::WorkError::Busy { .. } => {
                    let mut resp = json_error_full_resp(
                        StatusCode::SERVICE_UNAVAILABLE,
                        &work_err.to_string(),
                    );
                    resp.headers_mut()
                        .insert(hyper::header::RETRY_AFTER, HeaderValue::from_static("1"));
                    resp
                }
            }
        }
        TilerError::Proj(cogzilla_tiler::CrsError::GeoKey(key)) => json_error_full_resp(
            HttpErrorClass::ClientFault.status(),
            &format!(
                "unsupported CRS in GeoTIFF: {} (GeoKeys: projected={:?}, geographic={:?}, coord_trans={:?})",
                key.reason, key.projected, key.geographic, key.coord_trans
            ),
        ),
        TilerError::Proj(e) => {
            json_error_full_resp(HttpErrorClass::ClientFault.status(), &e.to_string())
        }
        TilerError::Tms(e @ cogzilla_tiler::TmsError::UnknownTileMatrixSet(_)) => {
            json_error_full_resp(HttpErrorClass::NotFound.status(), &e.to_string())
        }
        TilerError::Tms(e) => {
            json_error_full_resp(HttpErrorClass::ClientFault.status(), &e.to_string())
        }
        TilerError::Zarr(e) => {
            let mut resp = super::zarr::zarr_error_to_response(e);
            if err.kind() == cogzilla_tiler::ErrorKind::OutOfBounds {
                resp.extensions_mut().insert(OutOfCoverage);
            }
            resp
        }
        TilerError::Io(io_e) => {
            let class = classify_io_error(io_e);
            let status = class.status();
            match io_e.root() {
                cogzilla_tiler::IoError::HttpStatus {
                    status: code @ (401 | 403),
                    url,
                } => json_error_full_resp(
                    status,
                    &format!("origin refused access (HTTP {code}) fetching {url}"),
                ),
                e @ cogzilla_tiler::IoError::SourceChanged { .. } => {
                    let mut r = json_error_full_resp(status, &e.to_string());
                    r.extensions_mut().insert(RetryOnSourceChanged);
                    r
                }
                e @ cogzilla_tiler::IoError::Http(req_err) => {
                    if let Some(forb) = cogzilla_tiler::find_forbidden_source(req_err) {
                        json_error_full_resp(status, &forb.to_string())
                    } else if req_err.is_timeout() {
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
        other => {
            tracing::warn!(error = %other, "request failed with 500");
            json_error_full_resp(HttpErrorClass::Internal.status(), &other.to_string())
        }
    }
}

pub(super) fn error_to_http_response(err: &TilerError) -> Resp {
    error_to_full_http_response(err).map(RespBody::Full)
}

#[cfg(test)]
mod tests;
