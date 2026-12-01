use std::sync::Arc;

use cogzilla_io::IoError;
use cogzilla_proj::ProjError;
use cogzilla_tms::TmsError;
#[cfg(feature = "zarr")]
use cogzilla_zarr::ZarrError;
use thiserror::Error;

/// Unified error type for `cogzilla-tiler` dataset reads, tile renders, and analytics.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TilerError {
    #[error("I/O error: {0}")]
    Io(#[from] IoError),
    #[error("projection error: {0}")]
    Proj(#[from] ProjError),
    #[error("TMS / GeoBox error: {0}")]
    Tms(#[from] TmsError),
    #[cfg(feature = "zarr")]
    #[error("Zarr error: {0}")]
    Zarr(#[from] ZarrError),
    #[error("invalid request: {0}")]
    BadRequest(String),
    #[error("payload too large: {0}")]
    PayloadTooLarge(String),
    #[error("request timeout: {0}")]
    RequestTimeout(String),
    #[error("dataset not found: {0}")]
    NotFound(String),
    #[error("not implemented: {0}")]
    NotImplemented(String),
    #[error("upstream error: {0}")]
    BadGateway(String),
    #[error("no content")]
    NoContent,
    #[error("method not allowed")]
    MethodNotAllowed(&'static str),
    #[error("{0}")]
    Shared(Arc<TilerError>),
}

#[cfg(feature = "mosaic")]
impl From<cogzilla_catalog::CatalogError> for TilerError {
    fn from(err: cogzilla_catalog::CatalogError) -> Self {
        match err {
            cogzilla_catalog::CatalogError::Io(e) => Self::Io(e),
            cogzilla_catalog::CatalogError::NotFound(msg) => Self::NotFound(msg),
            cogzilla_catalog::CatalogError::BadRequest(msg)
            | cogzilla_catalog::CatalogError::InvalidJson(msg)
            | cogzilla_catalog::CatalogError::InvalidCql2(msg) => Self::BadRequest(msg),
            cogzilla_catalog::CatalogError::Parquet(e) => Self::BadRequest(e.to_string()),
            cogzilla_catalog::CatalogError::Codec(e) => Self::BadRequest(e.to_string()),
            other => Self::BadRequest(other.to_string()),
        }
    }
}

impl From<cogzilla_zonal::ZonalError> for TilerError {
    fn from(err: cogzilla_zonal::ZonalError) -> Self {
        match err {
            cogzilla_zonal::ZonalError::Io(e) => Self::Io(e),
            cogzilla_zonal::ZonalError::AllocationLimitExceeded { .. } => {
                Self::PayloadTooLarge(err.to_string())
            }
            other => Self::BadRequest(other.to_string()),
        }
    }
}

impl From<cogzilla_kernel::pixel_selection::PixelSelectionError> for TilerError {
    fn from(err: cogzilla_kernel::pixel_selection::PixelSelectionError) -> Self {
        Self::BadRequest(err.0)
    }
}

impl TilerError {
    /// True when this error must never be swallowed by a per-asset fallback
    /// (e.g. an allowlist / SSRF refusal).
    pub fn is_fatal(&self) -> bool {
        match self {
            Self::Io(io) => io.is_fatal(),
            #[cfg(feature = "zarr")]
            Self::Zarr(ZarrError::UpstreamRefused { .. }) => true,
            Self::Shared(inner) => inner.is_fatal(),
            _ => false,
        }
    }
}

/// Map a fetch/I/O error on an asset referenced by a STAC item or MosaicJSON document to
/// `BadGateway` naming the asset (while preserving fatal allowlist rejections, unsupported
/// TIFF features, and invalid URIs / malformed TIFFs).
pub fn asset_fetch_error(asset_uri: &str, err: IoError) -> TilerError {
    if err.is_fatal() {
        return TilerError::Io(err);
    }
    match err.root() {
        IoError::InvalidUri(_) | IoError::Tiff(_) | IoError::SourceChanged { .. } => {
            TilerError::Io(err)
        }
        _ => {
            let safe = cogzilla_io::redact_http_url(asset_uri);
            TilerError::BadGateway(format!(
                "referenced asset '{safe}' could not be fetched: {err}"
            ))
        }
    }
}

/// Absorb non-fatal per-asset errors as `Ok(None)` while always propagating fatal errors
/// (such as [`IoError::Forbidden`] allowlist refusals).
pub fn tolerate_asset_failure<T>(result: Result<T, TilerError>) -> Result<Option<T>, TilerError> {
    match result {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.is_fatal() => Err(e),
        Err(_) => Ok(None),
    }
}
