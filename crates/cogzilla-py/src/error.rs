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
    CatalogError, ErrorKind, IoError as EngineIoError, TilerError, TmsError, ZarrError,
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

fn kind_to_py_err(kind: ErrorKind, msg: String, fallback_is_io: bool) -> PyErr {
    match kind {
        ErrorKind::OutOfBounds => OutOfBoundsError::new_err(msg),
        ErrorKind::NotFound => NotFoundError::new_err(msg),
        ErrorKind::InvalidInput => BadRequestError::new_err(msg),
        ErrorKind::Unsupported => UnsupportedError::new_err(msg),
        ErrorKind::LimitExceeded => LimitError::new_err(msg),
        ErrorKind::Timeout => TimeoutError::new_err(msg),
        ErrorKind::Forbidden | ErrorKind::Upstream | ErrorKind::Io => IoError::new_err(msg),
        _ if fallback_is_io => IoError::new_err(msg),
        _ => CogzillaError::new_err(msg),
    }
}

fn tiler_err_ref(err: &TilerError) -> PyErr {
    match err {
        TilerError::Shared(inner) => tiler_err_ref(inner),
        TilerError::Proj(e) => BadRequestError::new_err(e.to_string()),
        TilerError::Tms(e) => BadRequestError::new_err(e.to_string()),
        TilerError::Empty => CogzillaError::new_err(err.to_string()),
        TilerError::Io(io) => io_err_ref(io),
        TilerError::Zarr(z) => zarr_err_ref(z),
        TilerError::NotFound(msg)
        | TilerError::Catalog(CatalogError::NotFound(msg))
            if is_out_of_bounds_message(msg) =>
        {
            OutOfBoundsError::new_err(msg.clone())
        }
        TilerError::Catalog(CatalogError::NotFound(msg)) => NotFoundError::new_err(msg.clone()),
        TilerError::Catalog(
            CatalogError::BadRequest(msg)
            | CatalogError::InvalidJson(msg)
            | CatalogError::InvalidCql2(msg),
        ) => BadRequestError::new_err(msg.clone()),
        TilerError::NotFound(msg)
        | TilerError::BadRequest(msg)
        | TilerError::NotImplemented(msg)
        | TilerError::LimitExceeded(msg)
        | TilerError::RequestTimeout(msg)
        | TilerError::Upstream(msg) => kind_to_py_err(err.kind(), msg.clone(), false),
        other => kind_to_py_err(other.kind(), other.to_string(), false),
    }
}

fn zarr_err_ref(err: &ZarrError) -> PyErr {
    match err {
        ZarrError::NotFound { key } if is_out_of_bounds_message(key) => {
            OutOfBoundsError::new_err(err.to_string())
        }
        ZarrError::NotAZarrStore { .. } | ZarrError::IrregularGrid { .. } => {
            CogzillaError::new_err(err.to_string())
        }
        _ => kind_to_py_err(err.kind(), err.to_string(), false),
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
        EngineIoError::UpstreamTimeout(_) | EngineIoError::RangeNotSupported { .. } => {
            IoError::new_err(err.to_string())
        }
        _ => kind_to_py_err(err.kind(), err.to_string(), true),
    }
}

pub fn io_err(err: EngineIoError) -> PyErr {
    io_err_ref(&err)
}

pub fn tms_err(err: TmsError) -> PyErr {
    BadRequestError::new_err(err.to_string())
}

pub fn catalog_err(err: CatalogError) -> PyErr {
    tiler_err(TilerError::from(err))
}

#[cfg(test)]
mod tests;
