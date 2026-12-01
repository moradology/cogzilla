//! Python exception hierarchy and conversion from Cogzilla engine errors (zero `unsafe`).
//!
//! All Cogzilla engine exceptions inherit from [`CogzillaError`]:
//!
//! - [`CogzillaError`] (`Exception`)
//! - [`OutOfBoundsError`] (`CogzillaError`)
//! - [`NotFoundError`] (`CogzillaError`)
//! - [`BadRequestError`] (`CogzillaError`)
//! - [`UnsupportedError`] (`CogzillaError`)
//! - [`IoError`] (`CogzillaError`)
//! - [`TimeoutError`] (`CogzillaError`)
//! - [`LimitError`] (`CogzillaError`)

use cogzilla_tiler::{
    CatalogError, IoError as EngineIoError, ProjError, TilerError, TmsError, ZarrError, ZonalError,
};
use pyo3::PyErr;
use pyo3::create_exception;
use pyo3::exceptions::PyException;

create_exception!(
    cogzilla,
    CogzillaError,
    PyException,
    "Base exception for all Cogzilla errors."
);

create_exception!(
    cogzilla,
    OutOfBoundsError,
    CogzillaError,
    "Raised when a queried point, tile, or bounding box falls outside dataset bounds."
);

create_exception!(
    cogzilla,
    NotFoundError,
    CogzillaError,
    "Raised when a dataset, asset, variable, or catalog entry cannot be found."
);

create_exception!(
    cogzilla,
    BadRequestError,
    CogzillaError,
    "Raised when an invalid argument, CRS, resampling mode, colormap, or filter is supplied."
);

create_exception!(
    cogzilla,
    UnsupportedError,
    CogzillaError,
    "Raised when a requested operation, format, or feature is not supported."
);

create_exception!(
    cogzilla,
    IoError,
    CogzillaError,
    "Raised on filesystem, network, or remote object storage I/O failures."
);

create_exception!(
    cogzilla,
    TimeoutError,
    CogzillaError,
    "Raised when an I/O or tiling operation times out."
);

create_exception!(
    cogzilla,
    LimitError,
    CogzillaError,
    "Raised when a request exceeds a configured size, memory, or response limit."
);

/// Returns `true` when a `NotFound` message describes a spatial coordinate, tile, or
/// bounding box falling outside dataset bounds rather than a missing file or asset.
fn is_out_of_bounds_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("outside")
        || lower.contains("out of bounds")
        || lower.contains("out of range")
}

fn tiler_err_ref(err: &TilerError) -> PyErr {
    match err {
        TilerError::Shared(inner) => tiler_err_ref(inner),
        TilerError::NotFound(msg) => {
            if is_out_of_bounds_message(msg) {
                OutOfBoundsError::new_err(msg.clone())
            } else {
                NotFoundError::new_err(msg.clone())
            }
        }
        TilerError::BadRequest(msg) => BadRequestError::new_err(msg.clone()),
        TilerError::Proj(e) => BadRequestError::new_err(e.to_string()),
        TilerError::Tms(e) => BadRequestError::new_err(e.to_string()),
        TilerError::NotImplemented(msg) => UnsupportedError::new_err(msg.clone()),
        TilerError::PayloadTooLarge(msg) => LimitError::new_err(msg.clone()),
        TilerError::RequestTimeout(msg) => TimeoutError::new_err(msg.clone()),
        TilerError::BadGateway(msg) => IoError::new_err(msg.clone()),
        TilerError::Io(io) => io_err_ref(io),
        TilerError::Zarr(z) => zarr_err_ref(z),
        other => CogzillaError::new_err(other.to_string()),
    }
}

fn zarr_err_ref(err: &ZarrError) -> PyErr {
    match err {
        ZarrError::NotFound { key } => {
            if is_out_of_bounds_message(key) {
                OutOfBoundsError::new_err(err.to_string())
            } else {
                NotFoundError::new_err(err.to_string())
            }
        }
        ZarrError::SelOutOfRange { .. } => OutOfBoundsError::new_err(err.to_string()),
        ZarrError::GroupNotFound { .. }
        | ZarrError::VariableNotFound { .. }
        | ZarrError::MissingChunk { .. } => NotFoundError::new_err(err.to_string()),
        ZarrError::InvalidSel { .. }
        | ZarrError::InvalidSelection { .. }
        | ZarrError::AmbiguousVariable { .. } => BadRequestError::new_err(err.to_string()),
        ZarrError::UnsupportedVersion(_)
        | ZarrError::UnsupportedSampleType(_)
        | ZarrError::UnsupportedRank(_)
        | ZarrError::UnsupportedCodec { .. }
        | ZarrError::UnsupportedCrs { .. }
        | ZarrError::UnsupportedCalendar { .. }
        | ZarrError::UnsupportedOperation { .. } => UnsupportedError::new_err(err.to_string()),
        ZarrError::ChunkTooLarge { .. } | ZarrError::CapExceeded { .. } => {
            LimitError::new_err(err.to_string())
        }
        ZarrError::UpstreamTimeout { .. } => TimeoutError::new_err(err.to_string()),
        ZarrError::Io { .. }
        | ZarrError::UpstreamRefused { .. }
        | ZarrError::UpstreamError { .. } => IoError::new_err(err.to_string()),
        other => CogzillaError::new_err(other.to_string()),
    }
}

pub fn tiler_err(err: TilerError) -> PyErr {
    tiler_err_ref(&err)
}

fn io_err_ref(err: &EngineIoError) -> PyErr {
    match err.root() {
        EngineIoError::InvalidUri(msg) | EngineIoError::InvalidZone(msg) => {
            BadRequestError::new_err(msg.clone())
        }
        EngineIoError::Unsupported(msg) => UnsupportedError::new_err(msg.clone()),
        EngineIoError::ResponseTooLarge { .. } => LimitError::new_err(err.to_string()),
        EngineIoError::Fs(io_e) if io_e.kind() == std::io::ErrorKind::NotFound => {
            NotFoundError::new_err(err.to_string())
        }
        EngineIoError::Fs(io_e) if io_e.kind() == std::io::ErrorKind::TimedOut => {
            TimeoutError::new_err(err.to_string())
        }
        EngineIoError::HttpStatus { status: 404, .. } => NotFoundError::new_err(err.to_string()),
        EngineIoError::HttpStatus {
            status: 408 | 504, ..
        } => TimeoutError::new_err(err.to_string()),
        other => IoError::new_err(other.to_string()),
    }
}

pub fn io_err(err: EngineIoError) -> PyErr {
    io_err_ref(&err)
}

pub fn tms_err(err: TmsError) -> PyErr {
    BadRequestError::new_err(err.to_string())
}

pub fn proj_err(err: ProjError) -> PyErr {
    BadRequestError::new_err(err.to_string())
}

pub fn zonal_err(err: ZonalError) -> PyErr {
    match err {
        ZonalError::BadRequest(msg) => BadRequestError::new_err(msg),
        ZonalError::SingularTransform
        | ZonalError::InvalidGeometry(_)
        | ZonalError::InvalidClassId { .. } => BadRequestError::new_err(err.to_string()),
        ZonalError::UnsupportedGeometry { .. } => UnsupportedError::new_err(err.to_string()),
        ZonalError::AllocationLimitExceeded { .. } => LimitError::new_err(err.to_string()),
        ZonalError::Io(io) => io_err(io),
        other => CogzillaError::new_err(other.to_string()),
    }
}

pub fn catalog_err(err: CatalogError) -> PyErr {
    match err {
        CatalogError::NotFound(msg) => NotFoundError::new_err(msg),
        CatalogError::BadRequest(msg)
        | CatalogError::InvalidJson(msg)
        | CatalogError::InvalidCql2(msg) => BadRequestError::new_err(msg),
        CatalogError::Io(io) => io_err(io),
        other => CogzillaError::new_err(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use pyo3::Python;

    use super::*;

    #[test]
    fn exception_hierarchy_and_tiler_error_mapping() {
        Python::initialize();
        Python::attach(|py| {
            // Outside-bounds NotFound -> OutOfBoundsError (CogzillaError), NOT FileNotFoundError
            let oob = tiler_err(TilerError::NotFound(
                "point (100.0, 50.0) is outside dataset bounds".to_string(),
            ));
            assert!(oob.is_instance_of::<OutOfBoundsError>(py));
            assert!(oob.is_instance_of::<CogzillaError>(py));
            assert!(!oob.is_instance_of::<pyo3::exceptions::PyFileNotFoundError>(py));

            // Out-of-bounds phrase variant -> OutOfBoundsError
            let oob2 = tiler_err(TilerError::NotFound("tile is out of bounds".to_string()));
            assert!(oob2.is_instance_of::<OutOfBoundsError>(py));

            // Regular NotFound -> NotFoundError (CogzillaError)
            let nf = tiler_err(TilerError::NotFound("asset 'red' missing".to_string()));
            assert!(nf.is_instance_of::<NotFoundError>(py));
            assert!(nf.is_instance_of::<CogzillaError>(py));
            assert!(!nf.is_instance_of::<OutOfBoundsError>(py));

            // BadRequest -> BadRequestError (CogzillaError)
            let br = tiler_err(TilerError::BadRequest("bad band".to_string()));
            assert!(br.is_instance_of::<BadRequestError>(py));
            assert!(br.is_instance_of::<CogzillaError>(py));

            // NotImplemented -> UnsupportedError (CogzillaError)
            let unsup = tiler_err(TilerError::NotImplemented("unsupported codec".to_string()));
            assert!(unsup.is_instance_of::<UnsupportedError>(py));
            assert!(unsup.is_instance_of::<CogzillaError>(py));

            // PayloadTooLarge -> LimitError (CogzillaError)
            let lim = tiler_err(TilerError::PayloadTooLarge("too big".to_string()));
            assert!(lim.is_instance_of::<LimitError>(py));
            assert!(lim.is_instance_of::<CogzillaError>(py));

            // RequestTimeout -> TimeoutError (CogzillaError)
            let to = tiler_err(TilerError::RequestTimeout("timed out".to_string()));
            assert!(to.is_instance_of::<TimeoutError>(py));
            assert!(to.is_instance_of::<CogzillaError>(py));

            // Shared wrapper unwraps to the inner exception type
            let shared_oob = tiler_err(TilerError::Shared(Arc::new(TilerError::NotFound(
                "tile is outside COG bounds".to_string(),
            ))));
            assert!(shared_oob.is_instance_of::<OutOfBoundsError>(py));

            // IoError mapping: 404 -> NotFoundError, 504 -> TimeoutError, ResponseTooLarge -> LimitError,
            // InvalidUri -> BadRequestError, Transport -> IoError (CogzillaError)
            let io_404 = io_err(EngineIoError::HttpStatus {
                status: 404,
                url: "https://example.com/a.tif".to_string(),
            });
            assert!(io_404.is_instance_of::<NotFoundError>(py));
            assert!(io_404.is_instance_of::<CogzillaError>(py));

            let io_504 = io_err(EngineIoError::HttpStatus {
                status: 504,
                url: "https://example.com/a.tif".to_string(),
            });
            assert!(io_504.is_instance_of::<TimeoutError>(py));

            let io_limit = io_err(EngineIoError::ResponseTooLarge {
                limit: 1024,
                actual: Some(2048),
            });
            assert!(io_limit.is_instance_of::<LimitError>(py));

            let io_uri = io_err(EngineIoError::InvalidUri("bad://uri".to_string()));
            assert!(io_uri.is_instance_of::<BadRequestError>(py));

            let io_trans = io_err(EngineIoError::Transport("connection reset".to_string()));
            assert!(io_trans.is_instance_of::<IoError>(py));
            assert!(io_trans.is_instance_of::<CogzillaError>(py));

            // ZarrError mapping: OOB NotFound -> OutOfBoundsError, missing key -> NotFoundError
            let zarr_oob = tiler_err(TilerError::Zarr(ZarrError::NotFound {
                key: "point (90, 45) outside Zarr dataset bounds".to_string(),
            }));
            assert!(zarr_oob.is_instance_of::<OutOfBoundsError>(py));
            assert!(zarr_oob.is_instance_of::<CogzillaError>(py));

            let zarr_nf = tiler_err(TilerError::Zarr(ZarrError::NotFound {
                key: "missing/chunk/0.0".to_string(),
            }));
            assert!(zarr_nf.is_instance_of::<NotFoundError>(py));
            assert!(!zarr_nf.is_instance_of::<OutOfBoundsError>(py));
        });
    }
}
