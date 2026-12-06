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
