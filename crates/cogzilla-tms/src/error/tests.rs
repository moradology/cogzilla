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
            source: ProjError::UnsupportedCrs {
                reason: "unsupported".into(),
                projected: Some(9999),
                geographic: None,
                coord_trans: None,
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
        TmsError::Proj(ProjError::UnsupportedCrs {
            reason: "polar".into(),
            projected: Some(3031),
            geographic: None,
            coord_trans: None,
        })
        .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        TmsError::Proj(ProjError::InvalidCrsString {
            input: "EPSG:nope".into(),
            reason: "not numeric".into(),
        })
        .kind(),
        ErrorKind::InvalidInput
    );
}
