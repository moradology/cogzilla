use std::sync::Arc;

pub use cogzilla_io::ErrorKind;
use cogzilla_io::IoError;
use cogzilla_proj::ProjError;
use cogzilla_tms::TmsError;
#[cfg(feature = "zarr")]
use cogzilla_zarr::{ZarrError, ZarrErrorKind};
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
    Zarr(ZarrError),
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
    Work(#[from] cogzilla_raster::WorkError),
    #[error("{0}")]
    Shared(Arc<TilerError>),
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

fn classify_proj_error(err: &ProjError) -> ErrorKind {
    match err {
        ProjError::UnsupportedCrs { .. } => ErrorKind::Unsupported,
        ProjError::InvalidCrsString { .. } => ErrorKind::InvalidInput,
        _ => ErrorKind::InvalidInput,
    }
}

fn classify_tms_error(err: &TmsError) -> ErrorKind {
    match err {
        TmsError::UnknownTileMatrixSet(_) => ErrorKind::NotFound,
        TmsError::UnsupportedCrs { .. } => ErrorKind::Unsupported,
        TmsError::InvalidTileCoord { .. } => ErrorKind::OutOfBounds,
        TmsError::InvalidGeoBox(_)
        | TmsError::CrsMismatch { .. }
        | TmsError::InvalidCoord { .. } => ErrorKind::InvalidInput,
        TmsError::Proj(p) => classify_proj_error(p),
        _ => ErrorKind::InvalidInput,
    }
}

#[cfg(feature = "zarr")]
fn classify_zarr_error(err: &ZarrError) -> ErrorKind {
    match err.kind() {
        ZarrErrorKind::InvalidInput => ErrorKind::InvalidInput,
        ZarrErrorKind::NotFound => ErrorKind::NotFound,
        ZarrErrorKind::OutOfBounds => ErrorKind::OutOfBounds,
        ZarrErrorKind::Forbidden => ErrorKind::Forbidden,
        ZarrErrorKind::Unsupported => ErrorKind::Unsupported,
        ZarrErrorKind::LimitExceeded => ErrorKind::LimitExceeded,
        ZarrErrorKind::Upstream => ErrorKind::Upstream,
        ZarrErrorKind::Timeout => ErrorKind::Timeout,
        ZarrErrorKind::Corrupt => ErrorKind::Corrupt,
        ZarrErrorKind::Io => ErrorKind::Io,
        ZarrErrorKind::Internal | _ => ErrorKind::Internal,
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
            Self::Proj(p) => classify_proj_error(p),
            Self::Tms(t) => classify_tms_error(t),
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => classify_zarr_error(z),
            Self::BadRequest(_) => ErrorKind::InvalidInput,
            Self::PayloadTooLarge(_) => ErrorKind::LimitExceeded,
            Self::RequestTimeout(_) => ErrorKind::Timeout,
            Self::NotFound(_) => ErrorKind::NotFound,
            Self::NotImplemented(_) | Self::MethodNotAllowed(_) => ErrorKind::Unsupported,
            Self::BadGateway(_) => ErrorKind::Upstream,
            Self::NoContent => ErrorKind::OutOfBounds,
            Self::Work(w) => match w {
                cogzilla_raster::WorkError::TooLarge { .. }
                | cogzilla_raster::WorkError::Busy { .. } => ErrorKind::LimitExceeded,
            },
        }
    }

    /// True when this error indicates an upstream object revision changed mid-read
    /// (`HTTP 412`, `ETag` / `Last-Modified` mismatch), including through [`Self::Shared`]
    /// and [`IoError::Shared`] wrappers.
    pub fn is_source_changed(&self) -> bool {
        match self {
            Self::Shared(inner) => inner.is_source_changed(),
            Self::Io(io) => matches!(io.root(), IoError::SourceChanged { .. }),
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
            #[cfg(feature = "zarr")]
            Self::Zarr(ZarrError::Forbidden(_) | ZarrError::UpstreamRefused { .. }) => true,
            Self::Work(_) => true,
            Self::Shared(inner) => inner.is_fatal(),
            _ => false,
        }
    }

    /// True when this error is a transient [`cogzilla_raster::WorkError::Busy`] working-memory
    /// admission denial, including through [`Self::Shared`] and `ZarrError::Work` wrappers.
    pub fn is_work_busy(&self) -> bool {
        match self {
            Self::Work(cogzilla_raster::WorkError::Busy { .. }) => true,
            Self::Shared(inner) => inner.is_work_busy(),
            #[cfg(feature = "zarr")]
            Self::Zarr(ZarrError::Work(cogzilla_raster::WorkError::Busy { .. })) => true,
            _ => false,
        }
    }
}

/// Map a fetch/I/O error on an asset referenced by a STAC item or MosaicJSON document to
/// `BadGateway` naming the asset (while preserving fatal allowlist rejections, policy limits,
/// unsupported TIFF features, and invalid URIs / malformed TIFFs).
pub fn asset_fetch_error(asset_uri: &str, err: IoError) -> TilerError {
    if err.is_fatal() {
        return TilerError::Io(err);
    }
    match err.root() {
        IoError::InvalidUri(_)
        | IoError::Tiff(_)
        | IoError::SourceChanged { .. }
        | IoError::LimitExceeded { .. } => TilerError::Io(err),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiler_error_kind_classifies_every_variant() {
        assert_eq!(TilerError::BadRequest("bad".into()).kind(), ErrorKind::InvalidInput);
        assert_eq!(TilerError::PayloadTooLarge("big".into()).kind(), ErrorKind::LimitExceeded);
        assert_eq!(TilerError::RequestTimeout("slow".into()).kind(), ErrorKind::Timeout);
        assert_eq!(TilerError::NotFound("missing".into()).kind(), ErrorKind::NotFound);
        assert_eq!(TilerError::NotImplemented("todo".into()).kind(), ErrorKind::Unsupported);
        assert_eq!(TilerError::MethodNotAllowed("GET").kind(), ErrorKind::Unsupported);
        assert_eq!(TilerError::BadGateway("502".into()).kind(), ErrorKind::Upstream);
        assert_eq!(TilerError::NoContent.kind(), ErrorKind::OutOfBounds);

        // Shared wrapper
        assert_eq!(
            TilerError::Shared(Arc::new(TilerError::PayloadTooLarge("cap".into()))).kind(),
            ErrorKind::LimitExceeded
        );

        // Delegated IoError
        assert_eq!(
            TilerError::Io(IoError::LimitExceeded {
                what: "source blocks per operation",
                limit: 512,
                actual: 600,
            })
            .kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            TilerError::Io(IoError::Forbidden("https://evil".into())).kind(),
            ErrorKind::Forbidden
        );

        // ProjError
        assert_eq!(
            TilerError::Proj(ProjError::UnsupportedCrs {
                reason: "polar".into(),
                projected: Some(9999),
                geographic: None,
                coord_trans: None,
            })
            .kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            TilerError::Proj(ProjError::InvalidCrsString {
                input: "EPSG:nope".into(),
                reason: "bad".into(),
            })
            .kind(),
            ErrorKind::InvalidInput
        );

        // TmsError
        assert_eq!(
            TilerError::Tms(TmsError::UnknownTileMatrixSet("Foo".into())).kind(),
            ErrorKind::NotFound
        );
        assert_eq!(
            TilerError::Tms(TmsError::InvalidTileCoord {
                tms: "WebMercatorQuad".into(),
                z: 0,
                x: 99,
                y: 0,
            })
            .kind(),
            ErrorKind::OutOfBounds
        );
        assert_eq!(
            TilerError::Tms(TmsError::InvalidGeoBox("empty".into())).kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            TilerError::Tms(TmsError::CrsMismatch {
                expected: Some(3857),
                actual: 4326,
            })
            .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            TilerError::Tms(TmsError::InvalidCoord { lon: 999.0, lat: 0.0 }).kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            TilerError::Tms(TmsError::UnsupportedCrs {
                epsg: 9999,
                source: ProjError::UnsupportedCrs {
                    reason: "nope".into(),
                    projected: Some(9999),
                    geographic: None,
                    coord_trans: None,
                },
            })
            .kind(),
            ErrorKind::Unsupported
        );

        // ZarrError
        #[cfg(feature = "zarr")]
        {
            assert_eq!(
                TilerError::Zarr(ZarrError::NotFound { key: "k".into() }).kind(),
                ErrorKind::NotFound
            );
            assert_eq!(
                TilerError::Zarr(ZarrError::OutOfBounds { detail: "oob".into() }).kind(),
                ErrorKind::OutOfBounds
            );
            assert_eq!(
                TilerError::Zarr(ZarrError::Forbidden("s3://blocked".into())).kind(),
                ErrorKind::Forbidden
            );
            assert!(TilerError::Zarr(ZarrError::Forbidden("s3://blocked".into())).is_fatal());
            assert_eq!(
                TilerError::Zarr(ZarrError::UpstreamRefused { key: "k".into(), status: 403 }).kind(),
                ErrorKind::Forbidden
            );
            assert_eq!(
                TilerError::Zarr(ZarrError::UpstreamTimeout {
                    key: "k".into(),
                    detail: "5s".into(),
                })
                .kind(),
                ErrorKind::Timeout
            );
            assert_eq!(
                TilerError::Zarr(ZarrError::CapExceeded {
                    kind: "chunks",
                    computed: 100,
                    cap: 50,
                })
                .kind(),
                ErrorKind::LimitExceeded
            );
            assert_eq!(
                TilerError::Zarr(ZarrError::UnsupportedVersion(4)).kind(),
                ErrorKind::Unsupported
            );
            assert_eq!(
                TilerError::Zarr(ZarrError::InvalidSel { detail: "bad".into() }).kind(),
                ErrorKind::InvalidInput
            );
            assert_eq!(
                TilerError::Zarr(ZarrError::MissingField { field: "shape" }).kind(),
                ErrorKind::Corrupt
            );
            assert_eq!(
                TilerError::Zarr(ZarrError::UpstreamError {
                    key: "k".into(),
                    detail: "502".into(),
                })
                .kind(),
                ErrorKind::Upstream
            );
            assert_eq!(
                TilerError::Zarr(ZarrError::Io {
                    key: "k".into(),
                    message: "eof".into(),
                })
                .kind(),
                ErrorKind::Io
            );
            let too_large = TilerError::from(ZarrError::Work(
                cogzilla_raster::WorkError::TooLarge {
                    needed: 32,
                    limit: 16,
                },
            ));
            assert!(matches!(
                too_large,
                TilerError::Work(cogzilla_raster::WorkError::TooLarge { .. })
            ));
            let busy = TilerError::from(ZarrError::Work(cogzilla_raster::WorkError::Busy {
                needed: 32,
                available: 8,
                limit: 32,
            }));
            assert!(matches!(
                busy,
                TilerError::Work(cogzilla_raster::WorkError::Busy { .. })
            ));
        }
    }

    #[test]
    fn asset_fetch_error_preserves_limit_exceeded() {
        let err = asset_fetch_error(
            "https://example.com/asset.tif",
            IoError::LimitExceeded {
                what: "source blocks per operation",
                limit: 512,
                actual: 513,
            },
        );
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
        assert!(matches!(err, TilerError::Io(IoError::LimitExceeded { .. })));
    }

    #[test]
    fn canonical_constructors_format_and_classify() {
        let band_err = TilerError::band_out_of_range(5, 3);
        assert_eq!(band_err.kind(), ErrorKind::InvalidInput);
        assert!(matches!(
            &band_err,
            TilerError::BadRequest(msg) if msg == "band 5 out of range (dataset has 3 bands)"
        ));

        let cmap_err = TilerError::unknown_colormap("nope");
        assert_eq!(cmap_err.kind(), ErrorKind::NotFound);
        assert!(matches!(
            &cmap_err,
            TilerError::NotFound(msg) if msg == "unknown colormap 'nope'"
        ));

        let tms_err = TilerError::unknown_tms("FakeQuad");
        assert_eq!(tms_err.kind(), ErrorKind::NotFound);
        assert!(matches!(
            &tms_err,
            TilerError::NotFound(msg) if msg == "unknown TileMatrixSet 'FakeQuad'"
        ));

        let bbox_err = TilerError::invalid_bbox("coordinates must be finite");
        assert_eq!(bbox_err.kind(), ErrorKind::InvalidInput);
        assert!(matches!(
            &bbox_err,
            TilerError::BadRequest(msg) if msg == "invalid bbox: coordinates must be finite"
        ));
    }
}
