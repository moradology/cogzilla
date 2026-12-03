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
    CatalogError, IoError as EngineIoError, TilerError, TmsError, ZarrError,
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
        TilerError::Work(w) => match w {
            cogzilla_tiler::deps::raster::WorkError::TooLarge { .. }
            | cogzilla_tiler::deps::raster::WorkError::Busy { .. } => {
                LimitError::new_err(w.to_string())
            }
        },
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
        ZarrError::OutOfBounds { .. } | ZarrError::SelOutOfRange { .. } => {
            OutOfBoundsError::new_err(err.to_string())
        }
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
        | ZarrError::UnsupportedCodecId { .. }
        | ZarrError::UnsupportedCrs { .. }
        | ZarrError::UnsupportedCalendar { .. }
        | ZarrError::UnsupportedOperation { .. } => UnsupportedError::new_err(err.to_string()),
        ZarrError::ChunkTooLarge { .. } | ZarrError::CapExceeded { .. } => {
            LimitError::new_err(err.to_string())
        }
        ZarrError::UpstreamTimeout { .. } => TimeoutError::new_err(err.to_string()),
        ZarrError::Io { .. }
        | ZarrError::Forbidden(_)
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
        EngineIoError::ResponseTooLarge { .. } | EngineIoError::LimitExceeded { .. } => {
            LimitError::new_err(err.to_string())
        }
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

    #[test]
    fn io_error_all_variants_and_nested_shared_unwrap() {
        Python::initialize();
        Python::attach(|py| {
            // LimitExceeded -> LimitError (and CogzillaError), preserving message details
            let limit_err = io_err(EngineIoError::LimitExceeded {
                what: "source blocks per operation",
                limit: 512,
                actual: 600,
            });
            assert!(limit_err.is_instance_of::<LimitError>(py));
            assert!(limit_err.is_instance_of::<CogzillaError>(py));
            assert!(limit_err.to_string().contains("512"));
            assert!(limit_err.to_string().contains("600"));

            // Nested Shared(Shared(LimitExceeded)) unwraps via .root() -> LimitError
            let nested_limit = io_err(EngineIoError::Shared(Arc::new(EngineIoError::Shared(
                Arc::new(EngineIoError::LimitExceeded {
                    what: "decoded tile bytes",
                    limit: 1024 * 1024,
                    actual: 2 * 1024 * 1024,
                }),
            ))));
            assert!(nested_limit.is_instance_of::<LimitError>(py));

            // InvalidZone -> BadRequestError
            let bad_zone = io_err(EngineIoError::InvalidZone("empty zone geometry".to_string()));
            assert!(bad_zone.is_instance_of::<BadRequestError>(py));
            assert!(bad_zone.is_instance_of::<CogzillaError>(py));

            // Unsupported -> UnsupportedError
            let unsup = io_err(EngineIoError::Unsupported("ftp scheme".to_string()));
            assert!(unsup.is_instance_of::<UnsupportedError>(py));
            assert!(unsup.is_instance_of::<CogzillaError>(py));

            // Fs(NotFound) -> NotFoundError; Fs(TimedOut) -> TimeoutError; Fs(PermissionDenied) -> IoError
            let fs_nf = io_err(EngineIoError::Fs(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "no such file",
            )));
            assert!(fs_nf.is_instance_of::<NotFoundError>(py));
            assert!(!fs_nf.is_instance_of::<OutOfBoundsError>(py));

            let fs_to = io_err(EngineIoError::Fs(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "read timed out",
            )));
            assert!(fs_to.is_instance_of::<TimeoutError>(py));

            let fs_perm = io_err(EngineIoError::Fs(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "access denied",
            )));
            assert!(fs_perm.is_instance_of::<IoError>(py));
            assert!(!fs_perm.is_instance_of::<NotFoundError>(py));
            assert!(!fs_perm.is_instance_of::<TimeoutError>(py));

            // HttpStatus 408 -> TimeoutError; 401/403/500 -> IoError
            let http_408 = io_err(EngineIoError::HttpStatus {
                status: 408,
                url: "https://example.com/a.tif".to_string(),
            });
            assert!(http_408.is_instance_of::<TimeoutError>(py));

            for status in [401u16, 403, 500, 502] {
                let http_other = io_err(EngineIoError::HttpStatus {
                    status,
                    url: "https://example.com/a.tif".to_string(),
                });
                assert!(
                    http_other.is_instance_of::<IoError>(py),
                    "HTTP {status} should map to IoError"
                );
            }

            // Forbidden, UpstreamTimeout, RangeNotSupported, SourceChanged -> IoError
            for err in [
                EngineIoError::Forbidden("https://blocked.internal/a.tif".to_string()),
                EngineIoError::UpstreamTimeout("slow origin".to_string()),
                EngineIoError::RangeNotSupported {
                    url: "https://example.com/a.tif".to_string(),
                },
                EngineIoError::SourceChanged {
                    url: "https://example.com/a.tif".to_string(),
                },
            ] {
                let py_err = io_err(err);
                assert!(py_err.is_instance_of::<IoError>(py));
                assert!(py_err.is_instance_of::<CogzillaError>(py));
            }
        });
    }

    #[test]
    fn zarr_error_all_variants_mapping() {
        Python::initialize();
        Python::attach(|py| {
            // Forbidden & UpstreamRefused & UpstreamError & Io -> IoError (CogzillaError)
            for err in [
                ZarrError::Forbidden("s3://blocked-bucket/store.zarr".to_string()),
                ZarrError::UpstreamRefused {
                    key: "temp/0.0".to_string(),
                    status: 403,
                },
                ZarrError::UpstreamError {
                    key: "temp/0.0".to_string(),
                    detail: "502 bad gateway".to_string(),
                },
                ZarrError::Io {
                    key: "temp/0.0".to_string(),
                    message: "unexpected eof".to_string(),
                },
            ] {
                let py_err = tiler_err(TilerError::Zarr(err));
                assert!(py_err.is_instance_of::<IoError>(py));
                assert!(py_err.is_instance_of::<CogzillaError>(py));
            }

            // OutOfBounds, SelOutOfRange, and OOB-phrased NotFound -> OutOfBoundsError
            for err in [
                ZarrError::OutOfBounds {
                    detail: "bbox outside array".to_string(),
                },
                ZarrError::SelOutOfRange {
                    dim: "time".to_string(),
                    requested: "2099-01-01".to_string(),
                    min: "2020-01-01".to_string(),
                    max: "2024-01-01".to_string(),
                },
                ZarrError::NotFound {
                    key: "index OUT OF RANGE for time".to_string(),
                },
            ] {
                let py_err = tiler_err(TilerError::Zarr(err));
                assert!(py_err.is_instance_of::<OutOfBoundsError>(py));
                assert!(py_err.is_instance_of::<CogzillaError>(py));
            }

            // GroupNotFound, VariableNotFound, MissingChunk -> NotFoundError
            for err in [
                ZarrError::GroupNotFound {
                    path: "/subgroup".to_string(),
                },
                ZarrError::VariableNotFound {
                    requested: "sst".to_string(),
                    available: vec!["temp".to_string()],
                },
                ZarrError::MissingChunk {
                    chunk_key: "temp/0.0.0".to_string(),
                },
            ] {
                let py_err = tiler_err(TilerError::Zarr(err));
                assert!(py_err.is_instance_of::<NotFoundError>(py));
                assert!(!py_err.is_instance_of::<OutOfBoundsError>(py));
            }

            // InvalidSel, InvalidSelection, AmbiguousVariable -> BadRequestError
            for err in [
                ZarrError::InvalidSel {
                    detail: "malformed sel".to_string(),
                },
                ZarrError::InvalidSelection {
                    detail: "empty band list".to_string(),
                },
                ZarrError::AmbiguousVariable {
                    available: vec!["a".to_string(), "b".to_string()],
                },
            ] {
                let py_err = tiler_err(TilerError::Zarr(err));
                assert!(py_err.is_instance_of::<BadRequestError>(py));
            }

            // Unsupported* -> UnsupportedError
            for err in [
                ZarrError::UnsupportedVersion(4),
                ZarrError::UnsupportedSampleType("|S8".to_string()),
                ZarrError::UnsupportedRank(1),
                ZarrError::UnsupportedCodec {
                    codec: "custom".to_string(),
                    chunk_key: "0.0".to_string(),
                    supported: "gzip, zstd",
                },
                ZarrError::UnsupportedCrs {
                    crs: "EPSG:9999".to_string(),
                    detail: "unknown".to_string(),
                },
                ZarrError::UnsupportedCalendar {
                    calendar: "360_day".to_string(),
                    detail: "unsupported".to_string(),
                },
                ZarrError::UnsupportedOperation {
                    detail: "write".to_string(),
                },
            ] {
                let py_err = tiler_err(TilerError::Zarr(err));
                assert!(py_err.is_instance_of::<UnsupportedError>(py));
            }

            // ChunkTooLarge, CapExceeded -> LimitError
            for err in [
                ZarrError::ChunkTooLarge {
                    chunk_key: "0.0".to_string(),
                    bytes: 128_000_000,
                    cap: 64_000_000,
                },
                ZarrError::CapExceeded {
                    kind: "chunks",
                    computed: 1000,
                    cap: 256,
                },
            ] {
                let py_err = tiler_err(TilerError::Zarr(err));
                assert!(py_err.is_instance_of::<LimitError>(py));
            }

            // UpstreamTimeout -> TimeoutError
            let zarr_to = tiler_err(TilerError::Zarr(ZarrError::UpstreamTimeout {
                key: "temp/0.0".to_string(),
                detail: "timed out after 5s".to_string(),
            }));
            assert!(zarr_to.is_instance_of::<TimeoutError>(py));

            // Structural/metadata fallback variants -> base CogzillaError (not narrower subclasses)
            for err in [
                ZarrError::MissingField { field: "shape" },
                ZarrError::BadField {
                    field: "chunks",
                    detail: "expected array".to_string(),
                },
                ZarrError::NotAZarrStore {
                    searched: ".zmetadata, zarr.json",
                },
                ZarrError::Codec {
                    codec: "gzip".to_string(),
                    chunk_key: "0.0".to_string(),
                    detail: "corrupt stream".to_string(),
                },
                ZarrError::IrregularGrid {
                    dim: "x".to_string(),
                    index: 2,
                    detail: "non-uniform spacing".to_string(),
                },
            ] {
                let py_err = tiler_err(TilerError::Zarr(err));
                assert!(py_err.is_instance_of::<CogzillaError>(py));
                assert!(!py_err.is_instance_of::<IoError>(py));
                assert!(!py_err.is_instance_of::<BadRequestError>(py));
                assert!(!py_err.is_instance_of::<NotFoundError>(py));
                assert!(!py_err.is_instance_of::<UnsupportedError>(py));
                assert!(!py_err.is_instance_of::<LimitError>(py));
                assert!(!py_err.is_instance_of::<TimeoutError>(py));
                assert!(!py_err.is_instance_of::<OutOfBoundsError>(py));
            }
        });
    }

    #[test]
    fn tiler_error_kind_aligns_with_python_exception_mapping() {
        use cogzilla_tiler::{ErrorKind, ProjError};

        Python::initialize();
        Python::attach(|py| {
            // (TilerError, expected ErrorKind, expected Python exception checker)
            type Checker = fn(Python<'_>, &PyErr) -> bool;
            let is_bad_req: Checker = |py, e| e.is_instance_of::<BadRequestError>(py);
            let is_not_found: Checker = |py, e| e.is_instance_of::<NotFoundError>(py);
            let is_oob: Checker = |py, e| e.is_instance_of::<OutOfBoundsError>(py);
            let is_unsup: Checker = |py, e| e.is_instance_of::<UnsupportedError>(py);
            let is_limit: Checker = |py, e| e.is_instance_of::<LimitError>(py);
            let is_timeout: Checker = |py, e| e.is_instance_of::<TimeoutError>(py);
            let is_io: Checker = |py, e| e.is_instance_of::<IoError>(py);
            let is_base_only: Checker = |py, e| {
                e.is_instance_of::<CogzillaError>(py)
                    && !e.is_instance_of::<BadRequestError>(py)
                    && !e.is_instance_of::<NotFoundError>(py)
                    && !e.is_instance_of::<OutOfBoundsError>(py)
                    && !e.is_instance_of::<UnsupportedError>(py)
                    && !e.is_instance_of::<LimitError>(py)
                    && !e.is_instance_of::<TimeoutError>(py)
                    && !e.is_instance_of::<IoError>(py)
            };

            let cases: Vec<(&str, TilerError, ErrorKind, Checker)> = vec![
                (
                    "BadRequest",
                    TilerError::BadRequest("invalid band".into()),
                    ErrorKind::InvalidInput,
                    is_bad_req,
                ),
                (
                    "Proj::InvalidCrsString",
                    TilerError::Proj(ProjError::InvalidCrsString {
                        input: "EPSG:abc".into(),
                        reason: "bad".into(),
                    }),
                    ErrorKind::InvalidInput,
                    is_bad_req,
                ),
                (
                    "Proj::UnsupportedCrs",
                    TilerError::Proj(ProjError::UnsupportedCrs {
                        reason: "unsupported".into(),
                        projected: Some(9999),
                        geographic: None,
                        coord_trans: None,
                    }),
                    ErrorKind::Unsupported,
                    is_bad_req,
                ),
                (
                    "Tms::InvalidGeoBox",
                    TilerError::Tms(TmsError::InvalidGeoBox("zero width".into())),
                    ErrorKind::InvalidInput,
                    is_bad_req,
                ),
                (
                    "Tms::UnknownTileMatrixSet",
                    TilerError::Tms(TmsError::UnknownTileMatrixSet("NoSuchTms".into())),
                    ErrorKind::NotFound,
                    is_bad_req,
                ),
                (
                    "NotFound regular",
                    TilerError::NotFound("dataset missing".into()),
                    ErrorKind::NotFound,
                    is_not_found,
                ),
                (
                    "NotFound out-of-range phrase",
                    TilerError::NotFound("zoom level OUT OF RANGE".into()),
                    ErrorKind::NotFound,
                    is_oob,
                ),
                (
                    "NotImplemented",
                    TilerError::NotImplemented("feature disabled".into()),
                    ErrorKind::Unsupported,
                    is_unsup,
                ),
                (
                    "PayloadTooLarge",
                    TilerError::PayloadTooLarge("tile too big".into()),
                    ErrorKind::LimitExceeded,
                    is_limit,
                ),
                (
                    "RequestTimeout",
                    TilerError::RequestTimeout("deadline exceeded".into()),
                    ErrorKind::Timeout,
                    is_timeout,
                ),
                (
                    "BadGateway",
                    TilerError::BadGateway("upstream 502".into()),
                    ErrorKind::Upstream,
                    is_io,
                ),
                (
                    "NoContent",
                    TilerError::NoContent,
                    ErrorKind::OutOfBounds,
                    is_base_only,
                ),
                (
                    "MethodNotAllowed",
                    TilerError::MethodNotAllowed("GET"),
                    ErrorKind::Unsupported,
                    is_base_only,
                ),
                (
                    "Io::LimitExceeded",
                    TilerError::Io(EngineIoError::LimitExceeded {
                        what: "source blocks",
                        limit: 512,
                        actual: 700,
                    }),
                    ErrorKind::LimitExceeded,
                    is_limit,
                ),
                (
                    "Io::Forbidden",
                    TilerError::Io(EngineIoError::Forbidden("https://denied".into())),
                    ErrorKind::Forbidden,
                    is_io,
                ),
                (
                    "Zarr::Forbidden",
                    TilerError::Zarr(ZarrError::Forbidden("s3://denied".into())),
                    ErrorKind::Forbidden,
                    is_io,
                ),
                (
                    "Zarr::CapExceeded",
                    TilerError::Zarr(ZarrError::CapExceeded {
                        kind: "chunks",
                        computed: 100,
                        cap: 50,
                    }),
                    ErrorKind::LimitExceeded,
                    is_limit,
                ),
                (
                    "Zarr::OutOfBounds",
                    TilerError::Zarr(ZarrError::OutOfBounds {
                        detail: "outside".into(),
                    }),
                    ErrorKind::OutOfBounds,
                    is_oob,
                ),
                (
                    "Shared(Io::LimitExceeded)",
                    TilerError::Shared(Arc::new(TilerError::Io(EngineIoError::LimitExceeded {
                        what: "bytes",
                        limit: 100,
                        actual: 200,
                    }))),
                    ErrorKind::LimitExceeded,
                    is_limit,
                ),
                (
                    "Work::TooLarge",
                    TilerError::Work(cogzilla_tiler::deps::raster::WorkError::TooLarge {
                        needed: 512,
                        limit: 256,
                    }),
                    ErrorKind::LimitExceeded,
                    is_limit,
                ),
                (
                    "Work::Busy",
                    TilerError::Work(cogzilla_tiler::deps::raster::WorkError::Busy {
                        needed: 128,
                        available: 64,
                        limit: 256,
                    }),
                    ErrorKind::LimitExceeded,
                    is_limit,
                ),
            ];

            for (label, err, expected_kind, check) in cases {
                assert_eq!(err.kind(), expected_kind, "{label}: unexpected ErrorKind");
                let py_err = tiler_err(err);
                assert!(
                    py_err.is_instance_of::<CogzillaError>(py),
                    "{label}: must inherit from CogzillaError"
                );
                assert!(check(py, &py_err), "{label}: unexpected Python exception type: {py_err}");
            }
        });
    }

    #[test]
    fn tms_and_catalog_error_mapping() {
        Python::initialize();
        Python::attach(|py| {
            // All TmsError variants map to BadRequestError (CogzillaError)
            for err in [
                TmsError::UnknownTileMatrixSet("Unknown".into()),
                TmsError::InvalidTileCoord {
                    tms: "WebMercatorQuad".into(),
                    z: 0,
                    x: 2,
                    y: 0,
                },
                TmsError::InvalidGeoBox("degenerate bbox".into()),
                TmsError::CrsMismatch {
                    expected: Some(3857),
                    actual: 4326,
                },
                TmsError::InvalidCoord {
                    lon: 200.0,
                    lat: 0.0,
                },
            ] {
                let py_err = tms_err(err);
                assert!(py_err.is_instance_of::<BadRequestError>(py));
                assert!(py_err.is_instance_of::<CogzillaError>(py));
            }

            // CatalogError variants
            let cat_nf = catalog_err(CatalogError::NotFound("no scenes".into()));
            assert!(cat_nf.is_instance_of::<NotFoundError>(py));

            for err in [
                CatalogError::BadRequest("bad query".into()),
                CatalogError::InvalidJson("unexpected eof".into()),
                CatalogError::InvalidCql2("bad cql2".into()),
            ] {
                let py_err = catalog_err(err);
                assert!(py_err.is_instance_of::<BadRequestError>(py));
            }

            // CatalogError::Io delegates through io_err
            let cat_limit = catalog_err(CatalogError::Io(EngineIoError::LimitExceeded {
                what: "catalog bytes",
                limit: 1024,
                actual: 2048,
            }));
            assert!(cat_limit.is_instance_of::<LimitError>(py));

            let cat_404 = catalog_err(CatalogError::Io(EngineIoError::HttpStatus {
                status: 404,
                url: "https://example.com/cat.json".into(),
            }));
            assert!(cat_404.is_instance_of::<NotFoundError>(py));

            let cat_forbid = catalog_err(CatalogError::Io(EngineIoError::Forbidden(
                "https://blocked/cat.json".into(),
            )));
            assert!(cat_forbid.is_instance_of::<IoError>(py));
        });
    }
}
