use std::sync::Arc;

use pyo3::Python;
use pyo3::types::PyTypeMethods;

use super::*;

#[test]
fn exception_hierarchy_and_tiler_error_mapping() {
    Python::initialize();
    Python::attach(|py| {
        // Structured OutOfBounds -> OutOfBoundsError (CogzillaError), NOT FileNotFoundError
        let oob = tiler_err(TilerError::OutOfBounds(
            "point (100.0, 50.0) is outside dataset bounds".to_string(),
        ));
        assert!(oob.is_instance_of::<OutOfBoundsError>(py));
        assert!(oob.is_instance_of::<CogzillaError>(py));
        assert!(!oob.is_instance_of::<pyo3::exceptions::PyFileNotFoundError>(py));

        // Structured OutOfBounds -> OutOfBoundsError regardless of message wording
        let oob2 = tiler_err(TilerError::OutOfBounds("tile is out of bounds".to_string()));
        assert!(oob2.is_instance_of::<OutOfBoundsError>(py));

        // Regular NotFound -> NotFoundError (CogzillaError)
        let nf = tiler_err(TilerError::NotFound("asset 'red' missing".to_string()));
        assert!(nf.is_instance_of::<NotFoundError>(py));
        assert!(nf.is_instance_of::<CogzillaError>(py));
        assert!(!nf.is_instance_of::<OutOfBoundsError>(py));

        let cls = py.get_type::<BadRequestError>();
        assert!(!cls.is_subclass_of::<CogzillaError>().unwrap());
        assert!(cls.is_subclass_of::<PyValueError>().unwrap());
        let invalid = crate::readers::parse_resample("bogus").unwrap_err();
        assert!(invalid.is_instance(py, &cls));
        assert!(invalid.is_instance_of::<PyValueError>(py));

        // BadRequest -> BadRequestError (ValueError)
        let br = tiler_err(TilerError::BadRequest("bad band".to_string()));
        assert!(br.is_instance(py, &cls));
        assert!(br.is_instance_of::<PyValueError>(py));

        // NotImplemented -> UnsupportedError (CogzillaError)
        let unsup = tiler_err(TilerError::NotImplemented("unsupported codec".to_string()));
        assert!(unsup.is_instance_of::<UnsupportedError>(py));
        assert!(unsup.is_instance_of::<CogzillaError>(py));

        // PayloadTooLarge -> LimitError (CogzillaError)
        let lim = tiler_err(TilerError::LimitExceeded("too big".to_string()));
        assert!(lim.is_instance_of::<LimitError>(py));
        assert!(lim.is_instance_of::<CogzillaError>(py));

        // RequestTimeout -> TimeoutError (CogzillaError)
        let to = tiler_err(TilerError::RequestTimeout("timed out".to_string()));
        assert!(to.is_instance_of::<TimeoutError>(py));
        assert!(to.is_instance_of::<CogzillaError>(py));

        // Shared wrapper unwraps to the inner exception type
        let shared_oob = tiler_err(TilerError::Shared(Arc::new(TilerError::OutOfBounds(
            "tile is outside COG bounds".to_string(),
        ))));
        assert!(shared_oob.is_instance_of::<OutOfBoundsError>(py));

        // IoError mapping: 404 -> NotFoundError, 504 -> TimeoutError, ResponseTooLarge -> LimitError,
        // InvalidUri -> BadRequestError, Transport -> IoError (CogzillaError)
        let io_404 = io_err(EngineIoError::HttpStatus {
            status: 404,
            url: "https://example.com/outside/a.tif".to_string(),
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

        for detail in [
            "point (90, 45) outside Zarr dataset bounds",
            "tile WebMercatorQuad/2/3/0 outside Zarr dataset bounds",
            "requested bbox/tile lies outside Zarr dataset bounds",
            "longitude 200 out of range",
        ] {
            let zarr_oob = tiler_err(TilerError::Zarr(ZarrError::OutOfBounds {
                detail: detail.into(),
            }));
            assert!(zarr_oob.is_instance_of::<OutOfBoundsError>(py));
            let tiler_oob = tiler_err(TilerError::OutOfBounds(detail.into()));
            assert!(tiler_oob.is_instance_of::<OutOfBoundsError>(py));
        }

        // Even spatial-looking store keys name missing assets.
        for key in [
            "/data/outside/zarr.json",
            "out of bounds/.zarray",
            "index OUT OF RANGE for time",
            "missing/chunk/0.0",
            "s3://bucket/point (90, 45) outside Zarr dataset bounds",
            "outside_temperature",
        ] {
            let plain = tiler_err(TilerError::NotFound(key.into()));
            assert!(plain.is_instance_of::<NotFoundError>(py));
            let err = tiler_err(TilerError::Shared(Arc::new(TilerError::Zarr(
                ZarrError::NotFound { key: key.into() },
            ))));
            assert!(err.is_instance_of::<NotFoundError>(py));
            assert!(err.is_instance_of::<CogzillaError>(py));
            assert!(!err.is_instance_of::<OutOfBoundsError>(py));
            assert!(err.to_string().contains(key));
        }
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
        let bad_zone = io_err(EngineIoError::InvalidZone(
            "empty zone geometry".to_string(),
        ));
        assert!(bad_zone.is_instance_of::<BadRequestError>(py));
        assert!(bad_zone.is_instance_of::<PyValueError>(py));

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

        // OutOfBounds and SelOutOfRange -> OutOfBoundsError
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
                requested: "outside_temperature".to_string(),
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
    use cogzilla_tiler::{CrsError, ErrorKind};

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
                TilerError::Proj(CrsError::Invalid {
                    input: "EPSG:abc".into(),
                    reason: "bad".into(),
                }),
                ErrorKind::InvalidInput,
                is_bad_req,
            ),
            (
                "Proj::UnsupportedCrs",
                TilerError::Proj(CrsError::Unsupported {
                    reason: "unsupported".into(),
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
                "NotFound out-of-range phrase no longer sniffed",
                TilerError::NotFound("zoom level OUT OF RANGE".into()),
                ErrorKind::NotFound,
                is_not_found,
            ),
            (
                "OutOfBounds structured",
                TilerError::OutOfBounds("zoom level OUT OF RANGE".into()),
                ErrorKind::OutOfBounds,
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
                TilerError::LimitExceeded("tile too big".into()),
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
                TilerError::Upstream("upstream 502".into()),
                ErrorKind::Upstream,
                is_io,
            ),
            (
                "NoContent",
                TilerError::Empty,
                ErrorKind::OutOfBounds,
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
                "Zarr::NotFound",
                TilerError::Zarr(ZarrError::NotFound {
                    key: "/data/outside/zarr.json".into(),
                }),
                ErrorKind::NotFound,
                is_not_found,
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
                TilerError::Work(cogzilla_tiler::WorkError::TooLarge {
                    needed: 512,
                    limit: 256,
                }),
                ErrorKind::LimitExceeded,
                is_limit,
            ),
            (
                "Work::Busy",
                TilerError::Work(cogzilla_tiler::WorkError::Busy {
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
                py_err.is_instance_of::<CogzillaError>(py) || is_bad_req(py, &py_err),
                "{label}: must inherit from CogzillaError or BadRequestError"
            );
            assert!(
                check(py, &py_err),
                "{label}: unexpected Python exception type: {py_err}"
            );
        }
    });
}

#[test]
fn tms_and_catalog_error_mapping() {
    Python::initialize();
    Python::attach(|py| {
        // All TmsError variants map to BadRequestError (ValueError)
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
            assert!(py_err.is_instance_of::<PyValueError>(py));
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
