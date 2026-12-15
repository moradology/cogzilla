//! Python exception hierarchy and conversion from Cogzilla engine errors (zero `unsafe`).
//!
//! All Cogzilla engine exceptions inherit from [`CogzillaError`]:
//!
//! - [`CogzillaError`] (`Exception`)
//! - [`OutOfBoundsError`] (`CogzillaError`)
//! - [`NotFoundError`] (`CogzillaError`)
//! - [`BadRequestError`] (`CogzillaError`, `ValueError`)
//! - [`UnsupportedError`] (`CogzillaError`)
//! - [`IoError`] (`CogzillaError`)
//! - [`TimeoutError`] (`CogzillaError`)
//! - [`LimitError`] (`CogzillaError`)

use cogzilla_tiler::{
    CatalogError, ErrorKind, IoError as EngineIoError, TilerError, TmsError, ZarrError,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyType};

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

/// PyO3 0.30's create_exception! supports only one base. Use Python's
/// type(name, bases, namespace) and share the class across module and error creation.
pub struct BadRequestError;

impl BadRequestError {
    pub fn class<'py>(py: Python<'py>) -> PyResult<&'py Bound<'py, PyType>> {
        static CLASS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
        CLASS
            .get_or_try_init(py, || -> PyResult<Py<PyType>> {
                let namespace = PyDict::new(py);
                namespace.set_item("__module__", "cogzilla")?;
                namespace.set_item(
                    "__doc__",
                    "Raised when an invalid request, CRS, colormap, or filter is supplied.",
                )?;
                let bases = (
                    py.get_type::<CogzillaError>(),
                    py.get_type::<PyValueError>(),
                );
                Ok(py
                    .get_type::<PyType>()
                    .call1(("BadRequestError", bases, namespace))?
                    .extract()?)
            })
            .map(|cls| cls.bind(py))
    }

    pub fn new_err(message: impl Into<String>) -> PyErr {
        Python::attach(|py| match Self::class(py) {
            Ok(cls) => PyErr::from_type(cls.clone(), (message.into(),)),
            Err(err) => err,
        })
    }
}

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

/// The tiler also forwards missing Zarr paths as plain NotFound messages. Only
/// interpret bounds phrases in diagnostics with a spatial subject.
fn is_out_of_bounds_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    let Some((subject, detail)) = lower.split_once(' ') else {
        return false;
    };
    matches!(
        subject,
        "point"
            | "tile"
            | "bbox"
            | "zoom"
            | "longitude"
            | "latitude"
            | "observer"
            | "profile"
            | "query"
            | "request"
            | "requested"
            | "bounds"
    ) && (detail
        .split_ascii_whitespace()
        .any(|word| word == "outside")
        || detail.contains("out of bounds")
        || detail.contains("out of range"))
}

/// The Zarr point and tile readers still encode these diagnostics in the key
/// field. Match their complete forms so a directory name can never trigger them.
fn is_zarr_bounds_diagnostic(key: &str) -> bool {
    if let Some(lon) = key
        .strip_prefix("longitude ")
        .and_then(|s| s.strip_suffix(" out of range"))
    {
        return lon.parse::<f64>().is_ok();
    }
    let Some(subject) = key.strip_suffix(" outside Zarr dataset bounds") else {
        return false;
    };
    if let Some(tile) = subject.strip_prefix("tile ") {
        let mut parts = tile.split('/');
        return parts.next().is_some_and(|tms| !tms.is_empty())
            && parts.next().is_some_and(|z| z.parse::<u8>().is_ok())
            && parts.next().is_some_and(|x| x.parse::<u32>().is_ok())
            && parts.next().is_some_and(|y| y.parse::<u32>().is_ok())
            && parts.next().is_none();
    }
    subject == "requested bbox/tile lies"
        || subject
            .strip_prefix("point (")
            .and_then(|s| s.strip_suffix(')'))
            .and_then(|s| s.split_once(", "))
            .is_some_and(|(x, y)| x.parse::<f64>().is_ok() && y.parse::<f64>().is_ok())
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
        TilerError::NotFound(msg) | TilerError::Catalog(CatalogError::NotFound(msg))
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
        ZarrError::NotFound { key } if is_zarr_bounds_diagnostic(key) => {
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
