use super::*;

#[test]
fn projected_contour_bounds_follow_original_perimeter() {
    let src = CrsModel::from_epsg(3413).unwrap();
    let dst = CrsModel::from_epsg(3995).unwrap();
    let bbox = [100000., -1000000., 110000., -500000.];
    let (_, bounds) =
        resolve_contour_wgs_and_dst_bbox([0.; 4], Some(bbox), Some((&src, 3413)), &dst, 3995)
            .unwrap();
    assert!((bounds[1] + 787244.).abs() < 1.);
    assert!((bounds[3] + 425537.).abs() < 1.);
}

fn default_spec() -> ContourExtractSpec {
    ContourExtractSpec::from_opts(Some(10.0), None, None).unwrap()
}

#[test]
fn vector_tile_plan_rejects_buffer_larger_than_tile_size() {
    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let coord = TileCoord::new(8, 41, 90);

    // Issue #911: tile_size=1&buffer=256 previously asked for an 8209x8209 sample grid.
    for fmt in [VectorTileFormat::Mvt, VectorTileFormat::GeoJson] {
        let err = build_vector_tile_plan(
            tms,
            "WebMercatorQuad",
            coord,
            1,
            Some("contours"),
            default_spec(),
            ResampleMode::Bilinear,
            true,
            256.0,
            fmt,
        )
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "expected BadRequest for tile_size=1&buffer=256 ({fmt:?}), got {err:?}"
        );

        let err2 = build_vector_tile_plan(
            tms,
            "WebMercatorQuad",
            coord,
            64,
            Some("contours"),
            default_spec(),
            ResampleMode::Bilinear,
            true,
            65.0,
            fmt,
        )
        .unwrap_err();
        assert!(
            matches!(err2, TilerError::BadRequest(_)),
            "expected BadRequest for buffer > tile_size ({fmt:?}), got {err2:?}"
        );
    }

    // Also reject tile_size=0 and non-finite / negative buffers.
    assert!(matches!(
        build_vector_tile_plan(
            tms,
            "WebMercatorQuad",
            coord,
            0,
            Some("contours"),
            default_spec(),
            ResampleMode::Bilinear,
            false,
            0.0,
            VectorTileFormat::Mvt,
        ),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        build_vector_tile_plan(
            tms,
            "WebMercatorQuad",
            coord,
            256,
            Some("contours"),
            default_spec(),
            ResampleMode::Bilinear,
            true,
            -1.0,
            VectorTileFormat::Mvt,
        ),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        build_vector_tile_plan(
            tms,
            "WebMercatorQuad",
            coord,
            256,
            Some("contours"),
            default_spec(),
            ResampleMode::Bilinear,
            true,
            f32::NAN,
            VectorTileFormat::Mvt,
        ),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn vector_tile_plan_allows_valid_buffers_within_sample_cap() {
    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let coord = TileCoord::new(8, 41, 90);

    for (ts, buf) in [
        (256, 0.0),
        (256, 4.0),
        (256, 16.0),
        (256, 256.0),
        (512, 16.0),
    ] {
        let plan = build_vector_tile_plan(
            tms,
            "WebMercatorQuad",
            coord,
            ts,
            Some("contours"),
            default_spec(),
            ResampleMode::Bilinear,
            true,
            buf,
            VectorTileFormat::Mvt,
        )
        .unwrap();
        let cells = u64::from(plan.sample_w) * u64::from(plan.sample_h);
        assert!(
            cells <= MAX_VECTOR_TILE_SAMPLE_CELLS,
            "ts={ts}, buf={buf}: {cells} > {MAX_VECTOR_TILE_SAMPLE_CELLS}"
        );
    }
}
