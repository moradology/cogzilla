//! Dedicated internal HTTP/2 (`h2c`) peer cache endpoint (`GET /_internal/cache`).
//!
//! Strictly cache-read-only, HMAC-SHA256 authenticated, `X-Cogzilla-Peer-Hop: 1` guarded,
//! and local-allowlist verified (`COGZILLA_ALLOWED_URL_PREFIXES`). Never mounted on the
//! public `:8080` socket and never initiates upstream S3/HTTP range requests or singleflight
//! acquisitions.

use std::convert::Infallible;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::{
    IoError, PEER_CACHE_PATH, PEER_HOP_HEADER, PEER_SIG_HEADER, PEER_TS_HEADER, PeerAuthError,
    parse_peer_cache_query,
};
use http_body_util::Full;
use hyper::header::{CACHE_CONTROL, CONTENT_TYPE};
use hyper::{Method, Request, Response, StatusCode};

use crate::engine::TileEngine;

fn empty_status(status: StatusCode) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header(CACHE_CONTROL, "no-store")
        .body(Full::new(Bytes::new()))
        .expect("valid status response")
}

/// Handle an inbound intra-cluster peer cache request on the dedicated internal listener.
pub async fn handle_peer_request(
    engine: Arc<TileEngine>,
    req: Request<hyper::body::Incoming>,
) -> Result<Response<Full<Bytes>>, Infallible> {
    if req.uri().path() != PEER_CACHE_PATH {
        return Ok(empty_status(StatusCode::NOT_FOUND));
    }
    if req.method() != Method::GET {
        return Ok(empty_status(StatusCode::METHOD_NOT_ALLOWED));
    }
    let Some(cluster) = engine.store.peer_cluster() else {
        return Ok(empty_status(StatusCode::NOT_FOUND));
    };
    let Some(key) = parse_peer_cache_query(req.uri().query().unwrap_or("")) else {
        return Ok(empty_status(StatusCode::BAD_REQUEST));
    };

    let hop = req
        .headers()
        .get(PEER_HOP_HEADER)
        .and_then(|v| v.to_str().ok());
    let ts = req
        .headers()
        .get(PEER_TS_HEADER)
        .and_then(|v| v.to_str().ok());
    let sig = req
        .headers()
        .get(PEER_SIG_HEADER)
        .and_then(|v| v.to_str().ok());

    match cluster.verify_request(hop, ts, sig, &key) {
        Ok(()) => {}
        Err(PeerAuthError::InvalidHop) => {
            return Ok(empty_status(StatusCode::BAD_REQUEST));
        }
        Err(
            PeerAuthError::InvalidTimestamp
            | PeerAuthError::ExpiredTimestamp
            | PeerAuthError::InvalidSignature,
        ) => {
            return Ok(empty_status(StatusCode::UNAUTHORIZED));
        }
    }

    match engine.store.get_cached_range_for_peer(&key).await {
        Ok(Some(bytes)) => {
            cluster.record_tx_bytes(bytes.len());
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, "application/octet-stream")
                .header(CACHE_CONTROL, "no-store")
                .body(Full::new(bytes))
                .expect("valid 200 peer response"))
        }
        Ok(None) => Ok(empty_status(StatusCode::NOT_FOUND)),
        Err(err) if matches!(err.root(), IoError::Forbidden(_)) => {
            tracing::warn!(
                uri = %cogzilla_io::redact_http_url(&key.uri),
                "peer cache request rejected by local COGZILLA_ALLOWED_URL_PREFIXES"
            );
            Ok(empty_status(StatusCode::FORBIDDEN))
        }
        Err(_) => Ok(empty_status(StatusCode::INTERNAL_SERVER_ERROR)),
    }
}
