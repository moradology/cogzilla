use super::*;

#[test]
fn tms_error_kind_classifies_every_variant() {
    assert_eq!(
        TmsError::UnknownTileMatrixSet("NoSuchGrid".into()).kind(),
        ErrorKind::NotFound
    );
    assert_eq!(
        TmsError::UnsupportedCrs {
            epsg: 9999,
            source: CrsError::Unsupported {
                reason: "unsupported".into()
            },
        }
        .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        TmsError::InvalidTileCoord {
            tms: "WebMercatorQuad".into(),
            z: 0,
            x: 1,
            y: 0,
        }
        .kind(),
        ErrorKind::OutOfBounds
    );
    assert_eq!(
        TmsError::InvalidGeoBox("width must be > 0".into()).kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        TmsError::CrsMismatch {
            expected: Some(3857),
            actual: 4326,
        }
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        TmsError::InvalidCoord {
            lon: f64::NAN,
            lat: 0.0,
        }
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        TmsError::Proj(CrsError::Unsupported {
            reason: "polar".into()
        })
        .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        TmsError::Proj(CrsError::Invalid {
            input: "EPSG:nope".into(),
            reason: "not numeric".into()
        })
        .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn crs_mismatch_formats_known_and_unknown_codes() {
    for (expected, label) in [(Some(3857), "EPSG:3857"), (None, "unknown CRS")] {
        let error = TmsError::CrsMismatch {
            expected,
            actual: 4326,
        };
        assert_eq!(
            error.to_string(),
            format!("CRS mismatch: GeoBox CRS ({label}) is incompatible with EPSG:4326")
        );
    }
}
