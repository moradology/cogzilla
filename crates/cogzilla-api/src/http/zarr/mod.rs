//! `/zarr/*` HTTP adapter: shared Zarr caches, unified failure-to-HTTP-status mapping (#388),
//! Prometheus/JSON metrics, and thin route handlers delegating engine work to
//! `cogzilla_tiler::zarr`.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::ZarrError;
use cogzilla_tiler::zarr::ZarrCaches;
use http_body_util::Full;
use hyper::{Response, StatusCode};
use serde_json::{Value, json};

use super::finalize::append_vary_accept;

mod bridge;
mod metadata;
mod query;
mod render;
mod routes;
mod stats;
mod timeseries;
mod vector_field;

#[cfg(test)]
mod issue_3163_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_icechunk_crs;
#[cfg(test)]
mod tests_kerchunk;
#[cfg(test)]
mod tests_uneven_axes;
#[cfg(test)]
mod tests_vector;

pub(crate) use self::bridge::{build_zarr_asset_info_value, zarr_zoom_range};
pub(super) use self::routes::handle;

/// Store adapter bridging local filesystem paths, remote URIs, and Kerchunk/Icechunk virtual
/// stores into [`ZarrStore`] via [`cogzilla_tiler::zarr::ByteStoreZarrAdapter`] (#855).
pub(crate) type ServerZarrStore =
    cogzilla_tiler::zarr::ByteStoreZarrAdapter<Arc<cogzilla_tiler::CogStore>>;

/// Server-backed [`cogzilla_tiler::ZarrReader`] (`DatasetReader`) for `/zarr/*` routes (#869).
pub(super) type ServerZarrReader = cogzilla_tiler::ZarrReader<Arc<cogzilla_tiler::CogStore>>;

pub(crate) fn zarr_stats_json(caches: &ZarrCaches) -> Value {
    cogzilla_tiler::zarr::format_zarr_stats_json(&caches.stats())
}

pub(crate) use cogzilla_tiler::zarr::zarr_validators_hash;

/// Unified failure -> HTTP status table for every `/zarr/*` route (#388).
pub(crate) fn classify_zarr_error(err: &ZarrError) -> super::HttpErrorClass {
    use super::HttpErrorClass;
    match err {
        ZarrError::GroupNotFound { .. }
        | ZarrError::VariableNotFound { .. }
        | ZarrError::SelOutOfRange { .. }
        | ZarrError::UnsupportedCalendar { .. }
        | ZarrError::UnsupportedRank(_)
        | ZarrError::UnsupportedSampleType(_)
        | ZarrError::UnsupportedVersion(_)
        | ZarrError::IrregularGrid { .. }
        | ZarrError::UnsupportedCrs { .. } => HttpErrorClass::ClientFault,
        ZarrError::MissingChunk { .. } | ZarrError::Io { .. } | ZarrError::SourceChanged { .. } => {
            HttpErrorClass::UpstreamFault
        }
        ZarrError::Work(cogzilla_tiler::WorkError::Busy { .. }) => HttpErrorClass::Internal,
        _ => HttpErrorClass::from_kind(err.kind()),
    }
}

pub(super) fn zarr_error_status(err: &ZarrError) -> StatusCode {
    if matches!(err, ZarrError::Work(cogzilla_tiler::WorkError::Busy { .. })) {
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    classify_zarr_error(err).status()
}

use cogzilla_tiler::redact_urls_in_text;

/// Format a [`ZarrError`] into a safe HTTP JSON `detail` string, ensuring any external URL in
/// `key`, `chunk_key`, or embedded detail text has credentials and query strings stripped (#914).
fn redact_zarr_error_detail(err: &ZarrError) -> String {
    match err {
        ZarrError::NotFound { key } => format!(
            "store or key {:?} not found at origin",
            cogzilla_tiler::redact_http_url(key)
        ),
        ZarrError::OutOfBounds { detail } => redact_urls_in_text(detail),
        ZarrError::UpstreamRefused { key, status } => format!(
            "origin refused access to {:?} (HTTP {status})",
            cogzilla_tiler::redact_http_url(key)
        ),
        ZarrError::UpstreamTimeout { key, detail } => format!(
            "origin timed out reading {:?}: {}",
            cogzilla_tiler::redact_http_url(key),
            redact_urls_in_text(detail)
        ),
        ZarrError::UpstreamError { key, detail } => format!(
            "origin error or truncated response reading {:?}: {}",
            cogzilla_tiler::redact_http_url(key),
            redact_urls_in_text(detail)
        ),
        ZarrError::StoreFormat { key, message, .. } => format!(
            "store format error on key {:?}: {}",
            cogzilla_tiler::redact_http_url(key),
            redact_urls_in_text(message)
        ),
        ZarrError::Io { key, message } => format!(
            "store I/O error on key {:?}: {}",
            cogzilla_tiler::redact_http_url(key),
            redact_urls_in_text(message)
        ),
        ZarrError::Codec {
            codec,
            chunk_key,
            detail,
        } => format!(
            "codec {codec:?} failed on chunk {:?}: {}",
            cogzilla_tiler::redact_http_url(chunk_key),
            redact_urls_in_text(detail)
        ),
        ZarrError::UnsupportedCodec {
            codec,
            chunk_key,
            supported,
        } => format!(
            "unsupported codec {codec:?} on chunk {:?} (supported: {supported})",
            cogzilla_tiler::redact_http_url(chunk_key)
        ),
        ZarrError::ChunkTooLarge {
            chunk_key,
            bytes,
            cap,
        } => format!(
            "chunk {:?} decoded size {bytes} exceeds cap {cap} bytes",
            cogzilla_tiler::redact_http_url(chunk_key)
        ),
        ZarrError::MissingChunk { chunk_key } => format!(
            "chunk {:?} is missing and array has no fill value",
            cogzilla_tiler::redact_http_url(chunk_key)
        ),
        other => redact_urls_in_text(&other.to_string()),
    }
}

pub(super) fn record_zarr_cap_refusal(caches: &ZarrCaches, err: &ZarrError) {
    if matches!(
        err,
        ZarrError::CapExceeded { .. } | ZarrError::ChunkTooLarge { .. }
    ) {
        caches.record_cap_refusal();
    }
}

pub(super) fn zarr_error_to_response(err: &ZarrError) -> Response<Full<Bytes>> {
    // Answer as the store-adapted `IoError::SourceChanged` does, so the router replays it too.
    if let ZarrError::SourceChanged { key } = err {
        let io_err = cogzilla_tiler::zarr::zarr_err_to_tiler_err(ZarrError::SourceChanged {
            key: key.clone(),
        });
        let mut resp = super::responses::error_to_full_http_response(&io_err);
        append_vary_accept(resp.headers_mut());
        return resp;
    }
    if let ZarrError::Work(work_err) = err {
        super::responses::log_working_mem_rejection(work_err);
    }
    let detail = redact_zarr_error_detail(err);
    let body = serde_json::to_vec(&json!({ "detail": detail })).unwrap_or_default();
    let mut resp = crate::http::request_helpers::plain_full_resp(
        zarr_error_status(err),
        Bytes::from(body),
        "application/json",
    );
    if matches!(err, ZarrError::Work(cogzilla_tiler::WorkError::Busy { .. })) {
        resp.headers_mut().insert(
            hyper::header::RETRY_AFTER,
            hyper::header::HeaderValue::from_static("1"),
        );
    }
    append_vary_accept(resp.headers_mut());
    resp
}

#[cfg(test)]
mod tests_mod;

#[cfg(test)]
pub(in crate::http) mod test_fixtures;
