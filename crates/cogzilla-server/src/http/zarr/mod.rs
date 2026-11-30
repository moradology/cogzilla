//! `/zarr/*` HTTP adapter: shared Zarr caches, unified failure-to-HTTP-status mapping (#388),
//! Prometheus/JSON metrics, and thin route handlers delegating engine work to
//! `cogzilla_tiler::zarr`.

use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use cogzilla_zarr::{ZarrError, ZarrGeo};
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

pub(crate) use self::bridge::{
    build_zarr_asset_info_value, compute_zarr_asset_stats, compute_zarr_polygon_stats,
    open_zarr_asset, query_zarr_point_value, sample_zarr_footprint, sample_zarr_plane,
    zarr_asset_covers_bbox, zarr_zoom_range,
};
pub(super) use self::routes::handle;

/// Store adapter bridging local filesystem paths, remote URIs, and Kerchunk/Icechunk virtual
/// stores into [`ZarrStore`] via [`cogzilla_tiler::zarr::ByteStoreZarrAdapter`] (#855).
pub type ServerZarrStore = cogzilla_tiler::zarr::ByteStoreZarrAdapter<Arc<cogzilla_io::CogStore>>;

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

async fn resolve_geo_cached(
    url: Option<&str>,
    validator: &str,
    store: &ServerZarrStore,
    group: &cogzilla_zarr::GroupView<'_>,
    group_path: Option<&str>,
    variable: &str,
    meta: &cogzilla_zarr::ArrayMeta,
) -> Result<Arc<ZarrGeo>, ZarrError> {
    server_zarr_caches()
        .resolve_geo_cached(url, validator, store, group, group_path, variable, meta)
        .await
}

pub(crate) fn clear_zarr_cache() {
    server_zarr_caches().clear();
}

pub(crate) async fn zarr_validators_hash(
    io: &Arc<cogzilla_io::CogStore>,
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
    }
}

pub fn zarr_error_status(err: &ZarrError) -> StatusCode {
    classify_zarr_error(err).status()
}

pub fn zarr_error_to_response(err: &ZarrError) -> Response<Full<Bytes>> {
    if matches!(err, ZarrError::CapExceeded { .. } | ZarrError::ChunkTooLarge { .. }) {
        server_zarr_caches().record_cap_refusal();
    }
    let body = serde_json::to_vec(&json!({ "detail": err.to_string() })).unwrap_or_default();
    let mut resp = super::plain_full_resp(zarr_error_status(err), Bytes::from(body), "application/json");
    append_vary_accept(resp.headers_mut());
    resp
}

pub(super) fn zarr_err_to_engine_err(err: ZarrError) -> crate::engine::EngineError {
    use crate::engine::EngineError;
    if matches!(err, ZarrError::CapExceeded { .. } | ZarrError::ChunkTooLarge { .. }) {
        server_zarr_caches().record_cap_refusal();
    }
    match classify_zarr_error(&err) {
        super::HttpErrorClass::NotFound => EngineError::NotFound(err.to_string()),
        super::HttpErrorClass::Forbidden => {
            EngineError::Io(cogzilla_io::IoError::Forbidden(err.to_string()))
        }
        super::HttpErrorClass::NotImplemented => EngineError::NotImplemented(err.to_string()),
        super::HttpErrorClass::UpstreamFault => EngineError::BadGateway(err.to_string()),
        super::HttpErrorClass::UpstreamTimeout => EngineError::Io(cogzilla_io::IoError::HttpStatus {
            status: 504,
            url: err.to_string(),
        }),
        super::HttpErrorClass::ClientFault | super::HttpErrorClass::Internal => {
            EngineError::BadRequest(err.to_string())
        }
    }
}
