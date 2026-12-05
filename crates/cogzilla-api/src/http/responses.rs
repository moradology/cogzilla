
use bytes::Bytes;
use crate::engine::{EngineError, TileEngine};
use crate::http::{Resp, RespBody};
use crate::http::array_resolve::attach_x_assets;
use crate::http::ogc::method_not_allowed_opt;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{plain_full_resp, plain_resp, web_mercator_buffered_3857_bbox};
use http_body_util::Full;
#[cfg(feature = "pgstac")]
use hyper::Method;
use hyper::{Response, StatusCode};
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderName, HeaderValue};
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
    trimmed.split(',').any(|part| {
        let p = part.trim();
        p.strip_prefix("W/").unwrap_or(p) == target
    })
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
    if let Ok(hv) = HeaderValue::from_str(&format!("{},{},{},{}", bbox[0], bbox[1], bbox[2], bbox[3])) {
        resp.headers_mut().insert(HeaderName::from_static("content-bbox"), hv);
    }
    let crs_hv = if is_crs84 {
        Some(HeaderValue::from_static("<http://www.opengis.net/def/crs/OGC/0/CRS84>"))
    } else {
        match epsg {
            Some(3857) => Some(HeaderValue::from_static("<http://www.opengis.net/def/crs/EPSG/0/3857>")),
            Some(4326) => Some(HeaderValue::from_static("<http://www.opengis.net/def/crs/EPSG/0/4326>")),
            Some(other) => HeaderValue::from_str(&format!("<http://www.opengis.net/def/crs/EPSG/0/{other}>")).ok(),
            None => None,
        }
    };
    if let Some(hv) = crs_hv {
        resp.headers_mut().insert(HeaderName::from_static("content-crs"), hv);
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
        Self { buffer: pq.buffer, tile_size: pq.tile_size, has_explicit_ts: pq.has_explicit_tile_size() }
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
        scale_opt.map(|sc| sc.saturating_mul(base)).unwrap_or(if opts.has_explicit_ts { opts.tile_size } else { base })
    };
    if tms == "WebMercatorQuad" {
        let bbox = web_mercator_buffered_3857_bbox(z, x, y, opts.buffer, eff_ts(256));
        attach_geo_headers(resp, bbox, Some(3857), false);
    } else if let Some(tms_def) = cogzilla_tiler::deps::tms::lookup_tms(tms)
        && let Some(m) = tms_def.matrix(z)
        && let Some(bbox) = tms_def.tile_bounds(z, x, y, opts.buffer, eff_ts(m.tile_width.clamp(64, 4096)))
    {
        attach_geo_headers(resp, bbox, Some(tms_def.epsg), tms == "WorldCRS84Quad");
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
    res: Result<(Bytes, &'static str), EngineError>,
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

pub(super) fn json_full_ok(val: &serde_json::Value, content_type: &'static str) -> Response<Full<Bytes>> {
    let body = serde_json::to_vec(val).unwrap_or_default();
    let mut resp = plain_full_resp(StatusCode::OK, Bytes::from(body), content_type);
    super::html::append_vary_accept(resp.headers_mut());
    resp
}

pub(super) fn json_ok(val: &serde_json::Value, content_type: &'static str) -> Resp {
    json_full_ok(val, content_type).map(RespBody::Full)
}

#[inline]
pub(super) fn json_payload_ok(body: serde_json::Value) -> Result<(Bytes, &'static str), EngineError> {
    Ok((Bytes::from(body.to_string()), "application/json"))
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
        resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
        if crate::http::router::is_compressible_content_type(content_type) {
            crate::http::router::append_vary_accept_encoding(resp.headers_mut());
        }
        return resp;
    }
    let mut resp = Response::new(Full::new(body));
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut().insert(ETAG, etag);
    resp.headers_mut().insert(CACHE_CONTROL, cache_control);
    resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}

pub(super) fn to_http_response(
    _engine: &TileEngine,
    res: Result<(Bytes, &'static str), EngineError>,
    if_none_match: Option<&str>,
) -> Resp {
    match res {
        Ok((bytes, content_type)) => {
            let etag = crate::is_binary_content_type(content_type)
                .then(|| crate::tile_cache::compute_tile_etag(None, &bytes));
            binary_or_plain_response(bytes, content_type, etag, if_none_match)
        }
        Err(EngineError::Shared(inner)) => error_to_http_response(&inner),
        Err(e) => error_to_http_response(&e),
    }
}

pub(super) fn to_http_response_cached(
    _engine: &TileEngine,
    res: Result<crate::tile_cache::CachedTile, EngineError>,
    if_none_match: Option<&str>,
) -> Resp {
    match res {
        Ok(tile) => {
            if tile.has_failed_assets() {
                let mut resp = plain_resp(StatusCode::OK, tile.bytes, tile.content_type);
                resp.headers_mut()
                    .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
                return resp;
            }
            binary_or_plain_response(tile.bytes, tile.content_type, tile.etag, if_none_match)
        }
        Err(EngineError::Shared(inner)) => error_to_http_response(&inner),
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
            resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            if crate::http::router::is_compressible_content_type(content_type) {
                crate::http::router::append_vary_accept_encoding(resp.headers_mut());
            }
            return resp;
        }
        return plain_resp(StatusCode::OK, bytes, content_type);
    };
    tagged_binary_response(bytes, content_type, etag_hv, cache_control_header().clone(), if_none_match)
        .map(RespBody::Full)
}

fn json_error_full_resp(status: StatusCode, msg: &str) -> Response<Full<Bytes>> {
    plain_full_resp(status, Bytes::from(serde_json::json!({ "detail": msg }).to_string()), "application/json")
}

pub(super) fn json_error_resp(status: StatusCode, msg: &str) -> Resp {
    json_error_full_resp(status, msg).map(RespBody::Full)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HttpErrorClass {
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
    pub(crate) const fn status(self) -> StatusCode {
        match self {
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

pub(crate) fn classify_tiff_error(err: &cogzilla_tiler::deps::tiff::TiffError) -> HttpErrorClass {
    use cogzilla_tiler::deps::tiff::TiffError;
    match err {
        TiffError::UnsupportedCompression(_)
        | TiffError::UnsupportedPredictor(_)
        | TiffError::UnsupportedSampleFormat { .. }
        | TiffError::UnsupportedGcpGeoreferencing(_) => HttpErrorClass::NotImplemented,
        TiffError::UnsupportedPhotometric { .. }
        | TiffError::UnsupportedPredictorForSampleType { .. } => HttpErrorClass::ClientFault,
        _ => HttpErrorClass::ClientFault,
    }
}

fn find_forbidden_source<'a>(err: &'a (dyn std::error::Error + 'static)) -> Option<&'a cogzilla_tiler::deps::io::IoError> {
    let mut src = err.source();
    while let Some(s) = src {
        if let Some(io_e @ cogzilla_tiler::deps::io::IoError::Forbidden(_)) = s.downcast_ref::<cogzilla_tiler::deps::io::IoError>() {
            return Some(io_e);
        }
        src = s.source();
    }
    None
}

pub(crate) fn classify_io_error(io_e: &cogzilla_tiler::deps::io::IoError) -> HttpErrorClass {
    use cogzilla_tiler::deps::io::IoError;
    match io_e.root() {
        IoError::InvalidUri(_) | IoError::InvalidZone(_) => HttpErrorClass::ClientFault,
        IoError::LimitExceeded { .. } => HttpErrorClass::PayloadTooLarge,
        IoError::Unsupported(_) | IoError::Codec(cogzilla_tiler::deps::codec::CodecError::Unsupported(_)) => {
            HttpErrorClass::NotImplemented
        }
        IoError::Tiff(e) => classify_tiff_error(e),
        IoError::Forbidden(_) | IoError::HttpStatus { status: 401 | 403, .. } => HttpErrorClass::Forbidden,
        IoError::HttpStatus { status: 404, .. } => HttpErrorClass::NotFound,
        IoError::UpstreamTimeout(_) | IoError::HttpStatus { status: 408 | 504, .. } => {
            HttpErrorClass::UpstreamTimeout
        }
        IoError::Codec(_)
        | IoError::Transport(_)
        | IoError::HttpStatus { .. }
        | IoError::RangeNotSupported { .. }
        | IoError::SourceChanged { .. }
        | IoError::ResponseTooLarge { .. } => HttpErrorClass::UpstreamFault,
        IoError::Http(req_err) => {
            if find_forbidden_source(req_err).is_some() {
                HttpErrorClass::Forbidden
            } else if req_err.is_timeout() {
                HttpErrorClass::UpstreamTimeout
            } else {
                HttpErrorClass::UpstreamFault
            }
        }
        IoError::Fs(io_err) if io_err.kind() == std::io::ErrorKind::NotFound => HttpErrorClass::NotFound,
        IoError::Fs(io_err) if io_err.kind() == std::io::ErrorKind::TimedOut => HttpErrorClass::UpstreamTimeout,
        _ => HttpErrorClass::Internal,
    }
}

pub(super) fn error_to_full_http_response(err: &EngineError) -> Response<Full<Bytes>> {
    match err {
        EngineError::Shared(inner) => error_to_full_http_response(inner),
        EngineError::NoContent => {
            let mut resp = Response::new(Full::new(Bytes::new()));
            *resp.status_mut() = StatusCode::NO_CONTENT;
            resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            resp
        }
        EngineError::MethodNotAllowed(allow) => method_not_allowed_opt(Some(allow)).map(|b| match b {
            RespBody::Full(f) => f,
            RespBody::Stream(_) => Full::new(Bytes::new()),
        }),
        EngineError::NotFound(msg) => json_error_full_resp(HttpErrorClass::NotFound.status(), msg),
        EngineError::NotImplemented(msg) => json_error_full_resp(HttpErrorClass::NotImplemented.status(), msg),
        EngineError::BadGateway(msg) => json_error_full_resp(HttpErrorClass::UpstreamFault.status(), msg),
        EngineError::BadRequest(msg) => json_error_full_resp(HttpErrorClass::ClientFault.status(), msg),
        EngineError::PayloadTooLarge(msg) => json_error_full_resp(StatusCode::PAYLOAD_TOO_LARGE, msg),
        EngineError::RequestTimeout(msg) => json_error_full_resp(StatusCode::REQUEST_TIMEOUT, msg),
        EngineError::Work(work_err) => match work_err {
            cogzilla_tiler::deps::raster::WorkError::TooLarge { .. } => {
                json_error_full_resp(StatusCode::PAYLOAD_TOO_LARGE, &work_err.to_string())
            }
            cogzilla_tiler::deps::raster::WorkError::Busy { .. } => {
                let mut resp = json_error_full_resp(
                    StatusCode::SERVICE_UNAVAILABLE,
                    &work_err.to_string(),
                );
                resp.headers_mut()
                    .insert(hyper::header::RETRY_AFTER, HeaderValue::from_static("1"));
                resp
            }
        },
        EngineError::Proj(e) => json_error_full_resp(HttpErrorClass::ClientFault.status(), &e.to_string()),
        EngineError::Tms(e @ cogzilla_tiler::deps::tms::TmsError::UnknownTileMatrixSet(_)) => {
            json_error_full_resp(HttpErrorClass::NotFound.status(), &e.to_string())
        }
        EngineError::Tms(e) => json_error_full_resp(HttpErrorClass::ClientFault.status(), &e.to_string()),
        EngineError::Zarr(e) => super::zarr::zarr_error_to_response(e),
        EngineError::Io(io_e) => {
            let class = classify_io_error(io_e);
            let status = class.status();
            match io_e.root() {
                cogzilla_tiler::deps::io::IoError::HttpStatus { status: code @ (401 | 403), url } => {
                    json_error_full_resp(status, &format!("origin refused access (HTTP {code}) fetching {url}"))
                }
                e @ cogzilla_tiler::deps::io::IoError::SourceChanged { .. } => {
                    let mut r = json_error_full_resp(status, &e.to_string());
                    r.headers_mut().insert("x-cogzilla-retry", HeaderValue::from_static("1"));
                    r
                }
                e @ cogzilla_tiler::deps::io::IoError::Http(req_err) => {
                    if let Some(forb) = find_forbidden_source(req_err) {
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

pub(super) fn error_to_http_response(err: &EngineError) -> Resp {
    error_to_full_http_response(err).map(RespBody::Full)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncached_npy_response_receives_etag_and_304() {
        let engine = TileEngine::new(1024 * 1024);
        let payload = Bytes::from_static(b"\x93NUMPY\x01\x00test");
        let resp = to_http_response(&engine, Ok((payload.clone(), "application/x-npy")), None);
        assert_eq!(resp.status(), StatusCode::OK);
        let etag = resp
            .headers()
            .get(ETAG)
            .expect("uncached NPY response must include an ETag")
            .to_str()
            .unwrap()
            .to_string();
        assert!(etag.starts_with("W/\"cgz-"));
        assert!(resp.headers().contains_key(CACHE_CONTROL));

        let resp_304 = to_http_response(&engine, Ok((payload, "application/x-npy")), Some(&etag));
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(resp_304.headers().get(ETAG).unwrap(), etag.as_str());
    }

    #[tokio::test]
    async fn uncached_mvt_response_receives_etag_and_304() {
        use http_body_util::BodyExt;

        let engine = TileEngine::new(1024 * 1024);
        let payload = Bytes::from_static(b"\x1a\x04test");
        let ct = "application/vnd.mapbox-vector-tile";

        let resp = to_http_response(&engine, Ok((payload.clone(), ct)), None);
        assert_eq!(resp.status(), StatusCode::OK);
        let etag = resp
            .headers()
            .get(ETAG)
            .expect("MVT response must include an ETag")
            .to_str()
            .unwrap()
            .to_string();
        assert!(etag.starts_with("W/\"cgz-"));
        assert!(resp.headers().contains_key(CACHE_CONTROL));

        let resp_304 = to_http_response(&engine, Ok((payload.clone(), ct)), Some(&etag));
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(resp_304.headers().get(ETAG).unwrap(), etag.as_str());
        assert!(resp_304.into_body().collect().await.unwrap().to_bytes().is_empty());

        let resp_star = to_http_response(&engine, Ok((payload, ct)), Some("*"));
        assert_eq!(resp_star.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(resp_star.headers().get(ETAG).unwrap(), etag.as_str());
        assert!(resp_star.into_body().collect().await.unwrap().to_bytes().is_empty());
    }

    #[tokio::test]
    async fn if_none_match_wildcard_returns_304_without_etag() {
        use http_body_util::BodyExt;

        let engine = TileEngine::new(1024 * 1024);
        let payload = Bytes::from_static(br#"{"type":"FeatureCollection","features":[]}"#);

        let resp_star = to_http_response(&engine, Ok((payload.clone(), "application/geo+json")), Some(" * "));
        assert_eq!(resp_star.status(), StatusCode::NOT_MODIFIED);
        assert!(resp_star.into_body().collect().await.unwrap().to_bytes().is_empty());

        let resp_miss = to_http_response(&engine, Ok((payload.clone(), "application/geo+json")), Some("\"other\""));
        assert_eq!(resp_miss.status(), StatusCode::OK);
        assert_eq!(resp_miss.into_body().collect().await.unwrap().to_bytes(), payload);
    }

    #[tokio::test]
    async fn cached_tile_with_failed_assets_sets_no_store_and_omits_etag() {
        use crate::tile_cache::{TileHeaders, attach_cached_headers};

        let engine = TileEngine::new(1024 * 1024);

        // Partial tile with failed assets must emit `Cache-Control: no-store` and no `ETag`.
        let mut partial_headers = TileHeaders::new();
        partial_headers.push_assets(&["ok.tif".to_string()]);
        partial_headers.push_failed_assets(&["bad.tif".to_string()]);
        let partial_tile = engine
            .tile_cache
            .get_or_render_with_headers("mosaic/partial".into(), || async move {
                Ok((Bytes::from_static(b"PARTIAL_PNG"), "image/png", partial_headers))
            })
            .await
            .unwrap();
        let extra = std::sync::Arc::clone(&partial_tile.extra_headers);
        let partial_failed = partial_tile.has_failed_assets();
        let mut resp = to_http_response_cached(&engine, Ok(partial_tile.clone()), None);
        attach_cached_headers(&mut resp, &extra, partial_failed);

        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CACHE_CONTROL).unwrap(), "no-store");
        assert!(resp.headers().get(ETAG).is_none());
        assert!(resp.headers().contains_key("x-failed-assets"));
        assert!(resp.headers().contains_key("x-assets"));

        // Even with `If-None-Match: *`, a partial tile must not return 304.
        let resp_inm = to_http_response_cached(&engine, Ok(partial_tile), Some("*"));
        assert_eq!(resp_inm.status(), StatusCode::OK);
        assert_eq!(resp_inm.headers().get(CACHE_CONTROL).unwrap(), "no-store");
        assert!(resp_inm.headers().get(ETAG).is_none());

        // Normal tile without failed assets still gets `ETag`, default `Cache-Control`, and 304.
        let mut ok_headers = TileHeaders::new();
        ok_headers.push_assets(&["ok.tif".to_string()]);
        let normal_tile = engine
            .tile_cache
            .get_or_render_with_headers("mosaic/complete".into(), || async move {
                Ok((Bytes::from_static(b"COMPLETE_PNG"), "image/png", ok_headers))
            })
            .await
            .unwrap();
        let ok_extra = std::sync::Arc::clone(&normal_tile.extra_headers);
        let ok_failed = normal_tile.has_failed_assets();
        let mut normal_resp = to_http_response_cached(&engine, Ok(normal_tile.clone()), None);
        attach_cached_headers(&mut normal_resp, &ok_extra, ok_failed);

        assert_eq!(normal_resp.status(), StatusCode::OK);
        assert_eq!(normal_resp.headers().get(CACHE_CONTROL).unwrap(), cache_control_header());
        let etag = normal_resp
            .headers()
            .get(ETAG)
            .expect("normal tile must include an ETag")
            .to_str()
            .unwrap()
            .to_string();
        assert!(!normal_resp.headers().contains_key("x-failed-assets"));
        assert!(normal_resp.headers().contains_key("x-assets"));

        let resp_304 = to_http_response_cached(&engine, Ok(normal_tile), Some(&etag));
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(resp_304.headers().get(CACHE_CONTROL).unwrap(), cache_control_header());
        assert_eq!(resp_304.headers().get(ETAG).unwrap(), etag.as_str());
    }

    #[test]
    fn work_error_maps_to_413_and_503_with_retry_after_1755() {
        use cogzilla_tiler::deps::raster::WorkError;
        let too_large = error_to_full_http_response(&EngineError::Work(WorkError::TooLarge {
            needed: 512,
            limit: 256,
        }));
        assert_eq!(too_large.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let busy = error_to_full_http_response(&EngineError::Work(WorkError::Busy {
            needed: 128,
            available: 64,
            limit: 256,
        }));
        assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            busy.headers().get(hyper::header::RETRY_AFTER).unwrap(),
            "1"
        );
    }

    #[test]
    fn tagged_binary_response_304_sets_vary_accept_encoding_for_compressible_types_only() {
        let etag = HeaderValue::from_static("\"abc123\"");
        let cc = HeaderValue::from_static("public, max-age=60");

        let resp_bin = tagged_binary_response(
            Bytes::from_static(b"raw-bytes"),
            "application/octet-stream",
            etag.clone(),
            cc.clone(),
            Some("\"abc123\""),
        );
        assert_eq!(resp_bin.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(
            resp_bin.headers().get(hyper::header::VARY).and_then(|v| v.to_str().ok()),
            Some("Accept-Encoding")
        );

        let resp_png = tagged_binary_response(
            Bytes::from_static(b"png-bytes"),
            "image/png",
            etag,
            cc,
            Some("\"abc123\""),
        );
        assert_eq!(resp_png.status(), StatusCode::NOT_MODIFIED);
        assert!(resp_png.headers().get(hyper::header::VARY).is_none());

        // Wildcard If-None-Match: * without ETag also emits Vary: Accept-Encoding only for compressible types.
        let resp_wild_json = binary_or_plain_response(
            Bytes::from_static(b"{}"),
            "application/json",
            None,
            Some("*"),
        );
        assert_eq!(resp_wild_json.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(
            resp_wild_json.headers().get(hyper::header::VARY).and_then(|v| v.to_str().ok()),
            Some("Accept-Encoding")
        );

        let resp_wild_png = binary_or_plain_response(
            Bytes::from_static(b"png-bytes"),
            "image/png",
            None,
            Some("*"),
        );
        assert_eq!(resp_wild_png.status(), StatusCode::NOT_MODIFIED);
        assert!(resp_wild_png.headers().get(hyper::header::VARY).is_none());
    }
}
