//! `/zarr/*` HTTP adapter: shared Zarr caches, unified failure-to-HTTP-status mapping (#388),
//! Prometheus/JSON metrics, and thin route handlers delegating engine work to
//! `cogzilla_tiler::zarr`.

use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use cogzilla_tiler::deps::zarr::ZarrError;
use http_body_util::Full;
use hyper::{Response, StatusCode};
use serde_json::{Value, json};

use super::html::append_vary_accept;

mod bridge;
mod metadata;
mod query;
mod render;
mod routes;
mod stats;
mod timeseries;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_icechunk_crs;
#[cfg(test)]
mod tests_kerchunk;

pub(crate) use self::bridge::{build_zarr_asset_info_value, open_zarr_asset, zarr_zoom_range};
pub(super) use self::routes::handle;

/// Store adapter bridging local filesystem paths, remote URIs, and Kerchunk/Icechunk virtual
/// stores into [`ZarrStore`] via [`cogzilla_tiler::zarr::ByteStoreZarrAdapter`] (#855).
pub type ServerZarrStore = cogzilla_tiler::zarr::ByteStoreZarrAdapter<Arc<cogzilla_tiler::deps::io::CogStore>>;

/// Server-backed [`cogzilla_tiler::ZarrReader`] (`DatasetReader`) for `/zarr/*` routes (#869).
pub(super) type ServerZarrReader = cogzilla_tiler::ZarrReader<Arc<cogzilla_tiler::deps::io::CogStore>>;

/// Shared per-process [`cogzilla_tiler::zarr::ZarrCaches`] backing `/zarr/*`, `/stac/*` Zarr
/// assets, `/metrics`, `/stats`, and `POST /admin/clear-cache`.
fn server_zarr_caches() -> &'static Arc<cogzilla_tiler::zarr::ZarrCaches> {
    static CACHES: OnceLock<Arc<cogzilla_tiler::zarr::ZarrCaches>> = OnceLock::new();
    CACHES.get_or_init(|| Arc::new(cogzilla_tiler::zarr::ZarrCaches::new()))
}

pub(crate) fn append_zarr_metrics(out: &mut String) {
    cogzilla_tiler::zarr::format_zarr_metrics_prometheus(&server_zarr_caches().stats(), out);
}

pub(crate) fn zarr_stats_json() -> Value {
    cogzilla_tiler::zarr::format_zarr_stats_json(&server_zarr_caches().stats())
}

pub(crate) fn clear_zarr_cache() {
    server_zarr_caches().clear();
}

pub(crate) async fn zarr_validators_hash(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    urls: &[String],
) -> Option<String> {
    cogzilla_tiler::zarr::zarr_validators_hash(io, server_zarr_caches(), urls).await
}

/// Unified failure -> HTTP status table for every `/zarr/*` route (#388).
pub(crate) fn classify_zarr_error(err: &ZarrError) -> super::HttpErrorClass {
    match err {
        ZarrError::NotAZarrStore { .. }
        | ZarrError::GroupNotFound { .. }
        | ZarrError::VariableNotFound { .. }
        | ZarrError::AmbiguousVariable { .. }
        | ZarrError::InvalidSel { .. }
        | ZarrError::SelOutOfRange { .. }
        | ZarrError::UnsupportedCalendar { .. }
        | ZarrError::UnsupportedRank(_)
        | ZarrError::UnsupportedSampleType(_)
        | ZarrError::UnsupportedVersion(_)
        | ZarrError::IrregularGrid { .. }
        | ZarrError::UnsupportedCrs { .. }
        | ZarrError::InvalidSelection { .. }
        | ZarrError::CapExceeded { .. }
        | ZarrError::ChunkTooLarge { .. }
        | ZarrError::MissingField { .. }
        | ZarrError::BadField { .. }
        | ZarrError::Json(_) => super::HttpErrorClass::ClientFault,
        ZarrError::NotFound { .. } => super::HttpErrorClass::NotFound,
        ZarrError::UpstreamRefused { .. } => super::HttpErrorClass::Forbidden,
        ZarrError::UpstreamTimeout { .. } => super::HttpErrorClass::UpstreamTimeout,
        ZarrError::UnsupportedCodec { .. } | ZarrError::UnsupportedOperation { .. } => {
            super::HttpErrorClass::NotImplemented
        }
        ZarrError::MissingChunk { .. }
        | ZarrError::Codec { .. }
        | ZarrError::UpstreamError { .. }
        | ZarrError::Io { .. } => super::HttpErrorClass::UpstreamFault,
        _ => super::HttpErrorClass::Internal,
    }
}

pub fn zarr_error_status(err: &ZarrError) -> StatusCode {
    classify_zarr_error(err).status()
}

/// Scrub `?query`, `#fragment`, and `user:pass@` credentials from any URL tokens embedded
/// inside free-form error text.
fn redact_urls_in_text(text: &str) -> String {
    if !text.contains("://") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(scheme_pos) = rest.find("://") {
        let prefix = &rest[..scheme_pos];
        let scheme_start = prefix
            .char_indices()
            .rfind(|&(_, c)| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
            .map_or(0, |(i, c)| i + c.len_utf8());
        out.push_str(&rest[..scheme_start]);
        let url_slice = &rest[scheme_start..];
        let url_end = url_slice
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | '>' | ','))
            .unwrap_or(url_slice.len());
        let token = &url_slice[..url_end];
        out.push_str(&cogzilla_tiler::deps::io::redact_http_url(token));
        rest = &url_slice[url_end..];
    }
    out.push_str(rest);
    out
}

/// Format a [`ZarrError`] into a safe HTTP JSON `detail` string, ensuring any external URL in
/// `key`, `chunk_key`, or embedded detail text has credentials and query strings stripped (#914).
fn redact_zarr_error_detail(err: &ZarrError) -> String {
    match err {
        ZarrError::NotFound { key } => format!(
            "store or key {:?} not found at origin",
            cogzilla_tiler::deps::io::redact_http_url(key)
        ),
        ZarrError::UpstreamRefused { key, status } => format!(
            "origin refused access to {:?} (HTTP {status})",
            cogzilla_tiler::deps::io::redact_http_url(key)
        ),
        ZarrError::UpstreamTimeout { key, detail } => format!(
            "origin timed out reading {:?}: {}",
            cogzilla_tiler::deps::io::redact_http_url(key),
            redact_urls_in_text(detail)
        ),
        ZarrError::UpstreamError { key, detail } => format!(
            "origin error or truncated response reading {:?}: {}",
            cogzilla_tiler::deps::io::redact_http_url(key),
            redact_urls_in_text(detail)
        ),
        ZarrError::Io { key, message } => format!(
            "store I/O error on key {:?}: {}",
            cogzilla_tiler::deps::io::redact_http_url(key),
            redact_urls_in_text(message)
        ),
        ZarrError::Codec {
            codec,
            chunk_key,
            detail,
        } => format!(
            "codec {codec:?} failed on chunk {:?}: {}",
            cogzilla_tiler::deps::io::redact_http_url(chunk_key),
            redact_urls_in_text(detail)
        ),
        ZarrError::UnsupportedCodec {
            codec,
            chunk_key,
            supported,
        } => format!(
            "unsupported codec {codec:?} on chunk {:?} (supported: {supported})",
            cogzilla_tiler::deps::io::redact_http_url(chunk_key)
        ),
        ZarrError::ChunkTooLarge {
            chunk_key,
            bytes,
            cap,
        } => format!(
            "chunk {:?} decoded size {bytes} exceeds cap {cap} bytes",
            cogzilla_tiler::deps::io::redact_http_url(chunk_key)
        ),
        ZarrError::MissingChunk { chunk_key } => format!(
            "chunk {:?} is missing and array has no fill value",
            cogzilla_tiler::deps::io::redact_http_url(chunk_key)
        ),
        other => redact_urls_in_text(&other.to_string()),
    }
}

pub fn zarr_error_to_response(err: &ZarrError) -> Response<Full<Bytes>> {
    if matches!(err, ZarrError::CapExceeded { .. } | ZarrError::ChunkTooLarge { .. }) {
        server_zarr_caches().record_cap_refusal();
    }
    let detail = redact_zarr_error_detail(err);
    let body = serde_json::to_vec(&json!({ "detail": detail })).unwrap_or_default();
    let mut resp = crate::http::request_helpers::plain_full_resp(zarr_error_status(err), Bytes::from(body), "application/json");
    append_vary_accept(resp.headers_mut());
    resp
}
