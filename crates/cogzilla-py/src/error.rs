//! Conversion from Cogzilla engine errors to Python exceptions (zero `unsafe`).

use cogzilla_catalog::CatalogError;
use cogzilla_io::IoError;
use cogzilla_proj::ProjError;
use cogzilla_tiler::TilerError;
use cogzilla_tms::TmsError;
use cogzilla_zonal::ZonalError;
use pyo3::exceptions::{PyFileNotFoundError, PyIOError, PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::PyErr;

pub fn tiler_err(err: TilerError) -> PyErr {
    match err {
        TilerError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
        TilerError::BadRequest(msg) => PyValueError::new_err(msg),
        TilerError::NotImplemented(msg) => PyNotImplementedError::new_err(msg),
        TilerError::Io(io) => io_err(io),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

pub fn io_err(err: IoError) -> PyErr {
    match err {
        IoError::InvalidUri(msg) => PyValueError::new_err(msg),
        other => PyIOError::new_err(other.to_string()),
    }
}

pub fn tms_err(err: TmsError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

pub fn proj_err(err: ProjError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

pub fn zonal_err(err: ZonalError) -> PyErr {
    match err {
        ZonalError::BadRequest(msg) => PyValueError::new_err(msg),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

pub fn catalog_err(err: CatalogError) -> PyErr {
    match err {
        CatalogError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
        CatalogError::BadRequest(msg)
        | CatalogError::InvalidJson(msg)
        | CatalogError::InvalidCql2(msg) => PyValueError::new_err(msg),
        CatalogError::Io(io) => io_err(io),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}
