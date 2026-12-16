use std::sync::Arc;

pub use cogzilla_io::ErrorKind;
use cogzilla_io::IoError;
use cogzilla_proj::CrsError;
use cogzilla_tms::TmsError;
#[cfg(feature = "zarr")]
use cogzilla_zarr::ZarrError;
use thiserror::Error;

/// Unified error type for `cogzilla-tiler` dataset reads, tile renders, and analytics.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TilerError {
    #[error("I/O error: {0}")]
    Io(IoError),
    #[error("projection error: {0}")]
    Proj(#[from] CrsError),
    #[error("TMS / GeoBox error: {0}")]
    Tms(#[from] TmsError),
    #[cfg(feature = "zarr")]
    #[error("Zarr error: {0}")]
    Zarr(ZarrError),
    #[error("invalid request: {0}")]
    BadRequest(String),
    #[error("internal error: {0}")]
    Internal(String),
    #[error("limit exceeded: {0}")]
    LimitExceeded(String),
    #[error("request timeout: {0}")]
    RequestTimeout(String),
    #[error("dataset not found: {0}")]
    NotFound(String),
    #[error("{0}")]
    OutOfBounds(String),
    #[error("not implemented: {0}")]
    NotImplemented(String),
    #[error("upstream error: {0}")]
    Upstream(String),
    #[error("no content")]
    Empty,
    #[cfg(feature = "polygon-stats")]
    #[error("{0}")]
    Zonal(cogzilla_zonal::ZonalError),
    #[cfg(any(feature = "mosaic", feature = "zones"))]
    #[error("{0}")]
    Catalog(cogzilla_catalog::CatalogError),
    #[error("{0}")]
    Work(#[from] cogzilla_rt::WorkError),
    #[error("{0}")]
    Shared(Arc<TilerError>),
}

impl From<IoError> for TilerError {
    fn from(err: IoError) -> Self {
        match err.root() {
            IoError::Work(w) => Self::Work(w.clone()),
            _ => Self::Io(err),
        }
    }
}

/// An unsupported GeoTIFF CRS is a projection error.
impl From<cogzilla_proj::GeoKeyError> for TilerError {
    fn from(err: cogzilla_proj::GeoKeyError) -> Self {
        Self::Proj(CrsError::from(err))
    }
}

#[cfg(feature = "zarr")]
impl From<ZarrError> for TilerError {
    fn from(err: ZarrError) -> Self {
        match err {
            ZarrError::Work(w) => Self::Work(w),
            other => Self::Zarr(other),
        }
    }
}

#[cfg(any(feature = "zones", feature = "mosaic"))]
impl From<cogzilla_catalog::CatalogError> for TilerError {
    fn from(err: cogzilla_catalog::CatalogError) -> Self {
        #[cfg(feature = "parquet")]
        if let cogzilla_catalog::CatalogError::Parquet(e) = &err
            && let Some(w) = cogzilla_io::parquet_bridge::work_error(e)
        {
            return Self::Work(w);
        }
        match err {
            cogzilla_catalog::CatalogError::Io(e) => e.into(),
            other => Self::Catalog(other),
        }
    }
}

#[cfg(feature = "polygon-stats")]
impl From<cogzilla_zonal::ZonalError> for TilerError {
    fn from(err: cogzilla_zonal::ZonalError) -> Self {
        Self::Zonal(err)
    }
}

impl From<cogzilla_kernel::pixel_selection::PixelSelectionError> for TilerError {
    fn from(err: cogzilla_kernel::pixel_selection::PixelSelectionError) -> Self {
        Self::BadRequest(err.0)
    }
}

impl TilerError {
    /// Construct a [`Self::BadRequest`] for an out-of-range 1-based band index.
    pub fn band_out_of_range(band: usize, band_count: usize) -> Self {
        Self::BadRequest(format!(
            "band {band} out of range (dataset has {band_count} bands)"
        ))
    }

    /// Construct a [`Self::NotFound`] for an unrecognized colormap identifier.
    pub fn unknown_colormap(name: &str) -> Self {
        Self::NotFound(format!("unknown colormap '{name}'"))
    }

    /// Construct a [`Self::NotFound`] for an unrecognized TileMatrixSet identifier.
    pub fn unknown_tms(id: &str) -> Self {
        Self::NotFound(format!("unknown TileMatrixSet '{id}'"))
    }

    /// Construct a [`Self::BadRequest`] for a malformed or invalid bounding box.
    pub fn invalid_bbox(detail: impl std::fmt::Display) -> Self {
        Self::BadRequest(format!("invalid bbox: {detail}"))
    }

    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Shared(inner) => inner.kind(),
            Self::Io(io) => io.kind(),
            Self::Proj(p) => cogzilla_proj::ProjErrorExt::error_kind(p),
            Self::Tms(t) => t.kind(),
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => z.kind(),
            Self::Internal(_) => ErrorKind::Internal,
            Self::BadRequest(_) => ErrorKind::InvalidInput,
            #[cfg(feature = "polygon-stats")]
            Self::Zonal(z) => cogzilla_zonal::ZonalErrorExt::error_kind(z),
            #[cfg(any(feature = "mosaic", feature = "zones"))]
            Self::Catalog(c) => c.kind(),
            Self::LimitExceeded(_) => ErrorKind::LimitExceeded,
            Self::RequestTimeout(_) => ErrorKind::Timeout,
            Self::NotFound(_) => ErrorKind::NotFound,
            Self::OutOfBounds(_) => ErrorKind::OutOfBounds,
            Self::NotImplemented(_) => ErrorKind::Unsupported,
            Self::Upstream(_) => ErrorKind::Upstream,
            Self::Empty => ErrorKind::OutOfBounds,
            Self::Work(w) => match w {
                cogzilla_rt::WorkError::Cancelled => ErrorKind::Cancelled,
                cogzilla_rt::WorkError::TooLarge { .. } | cogzilla_rt::WorkError::Busy { .. } => {
                    ErrorKind::LimitExceeded
                }
            },
        }
    }

    /// True when this error indicates a missing/outside-coverage dataset, tile, or point
    /// ([`Self::NotFound`] or [`Self::OutOfBounds`]), including through [`Self::Shared`].
    pub fn is_outside_coverage(&self) -> bool {
        match self {
            Self::Shared(inner) => inner.is_outside_coverage(),
            Self::NotFound(_) | Self::OutOfBounds(_) => true,
            _ => false,
        }
    }

    /// True when this error indicates an upstream object revision changed mid-read
    /// (`HTTP 412`, `ETag` / `Last-Modified` mismatch), including through [`Self::Shared`]
    /// and [`IoError::Shared`] wrappers.
    pub fn is_source_changed(&self) -> bool {
        match self {
            Self::Shared(inner) => inner.is_source_changed(),
            Self::Io(io) => matches!(io.root(), IoError::SourceChanged { .. }),
            #[cfg(any(feature = "mosaic", feature = "zones"))]
            Self::Catalog(cogzilla_catalog::CatalogError::Io(io)) => {
                matches!(io.root(), IoError::SourceChanged { .. })
            }
            #[cfg(feature = "zarr")]
            Self::Zarr(ZarrError::SourceChanged { .. }) => true,
            _ => false,
        }
    }

    /// True when this error must never be swallowed by a per-asset fallback
    /// (e.g. an allowlist / SSRF refusal, working-memory denial, or cancellation).
    pub fn is_fatal(&self) -> bool {
        match self {
            Self::Io(io) => io.is_fatal(),
            #[cfg(any(feature = "mosaic", feature = "zones"))]
            Self::Catalog(cogzilla_catalog::CatalogError::Io(io)) => io.is_fatal(),
            #[cfg(all(any(feature = "mosaic", feature = "zones"), feature = "parquet"))]
            Self::Catalog(cogzilla_catalog::CatalogError::Parquet(
                parqour::ParquetError::Memory(_) | parqour::ParquetError::Cancelled,
            )) => true,
            #[cfg(feature = "zarr")]
            Self::Zarr(
                ZarrError::Forbidden(_) | ZarrError::UpstreamRefused { .. } | ZarrError::Work(_),
            ) => true,
            Self::Work(_) => true,
            Self::Shared(inner) => inner.is_fatal(),
            _ => false,
        }
    }

    /// True when this error is a transient [`cogzilla_rt::WorkError::Busy`] admission denial.
    pub fn is_work_busy(&self) -> bool {
        match self {
            Self::Work(cogzilla_rt::WorkError::Busy { .. }) => true,
            Self::Shared(inner) => inner.is_work_busy(),
            #[cfg(all(any(feature = "mosaic", feature = "zones"), feature = "parquet"))]
            Self::Catalog(cogzilla_catalog::CatalogError::Parquet(
                parqour::ParquetError::Memory(m),
            )) if m.transient => true,
            #[cfg(feature = "zarr")]
            Self::Zarr(ZarrError::Work(cogzilla_rt::WorkError::Busy { .. })) => true,
            _ => false,
        }
    }
}

/// Map a fetch/I/O error on an asset referenced by a STAC item or MosaicJSON document to
/// `Upstream` naming the asset (while preserving fatal allowlist rejections, policy limits,
/// unsupported TIFF features, and invalid URIs / malformed TIFFs).
pub fn asset_fetch_error(asset_uri: &str, err: IoError) -> TilerError {
    if err.is_fatal() {
        return err.into();
    }
    match err.root() {
        IoError::InvalidUri(_)
        | IoError::Tiff(_)
        | IoError::SourceChanged { .. }
        | IoError::LimitExceeded { .. } => TilerError::Io(err),
        _ => {
            let safe = cogzilla_io::redact_http_url(asset_uri);
            TilerError::Upstream(format!(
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

#[cfg(test)]
mod tests;
