//! External consumer acceptance tests for issue #1228:
//! `GeoBox::window`, CRS identity preservation across constructors and grid ops,
//! conflicting EPSG tag rejection, and antimeridian bounds unwrapping.

#[test]
fn crop_preserves_the_full_affine_and_crs() {
    use cogzilla_raster::{Affine2D, PixelWindow, Size};
    use cogzilla_tms::{CrsModel, GeoBox};

    let parent = GeoBox::new(
        CrsModel::from_epsg(32610).unwrap(),
        Affine2D {
            a: 10.,
            b: 3.,
            c: 1000.,
            d: -2.,
            e: 8.,
            f: 2000.,
        },
        10,
        8,
    )
    .unwrap();
    let window = PixelWindow::new(3..8, 2..6).unwrap();
    let child = parent.window(window).unwrap();

    assert_eq!(child.size(), Size::new(5, 4));
    assert_eq!(child.epsg(), Some(32610));
    assert_eq!(child.pixel_center(0, 0), (1042.5, 2013.0));
    assert_eq!(child.pixel_center(0, 0), parent.pixel_center(3, 2));
    assert_eq!(child.pixel_center(1, 0), parent.pixel_center(4, 2));
    assert_eq!(child.pixel_center(0, 1), parent.pixel_center(3, 3));
    assert!(
        parent
            .window(PixelWindow::new(3..11, 2..6).unwrap())
            .is_err()
    );
}

#[test]
fn tile_and_bbox_grids_keep_their_crs() {
    use cogzilla_raster::{Bounds, Size};
    use cogzilla_tms::{CrsModel, GeoBox, TmsDef, TmsError};

    let tms = TmsDef::by_id("WebMercatorQuad").unwrap();
    let tile = tms.tile_at_lonlat(-122.4194, 37.7749, 4).unwrap();
    let grid = tms.geobox(tile).unwrap();
    assert_eq!(grid.size(), Size::square(256));
    assert_eq!(grid.epsg(), Some(3857));

    let model = CrsModel::from_epsg(3035).unwrap();
    let bounds = Bounds::try_new(2_500_000., 1_500_000., 2_500_005., 1_500_004.).unwrap();
    let grid = GeoBox::from_bounds(bounds, model, Size::new(5, 4)).unwrap();
    assert_eq!(grid.epsg(), Some(3035));
    assert_eq!(grid.pixel_center(0, 0), (2_500_000.5, 1_500_003.5));
    assert_eq!(
        grid.pad_pixels(1).unwrap().crop_halo(1).unwrap().epsg(),
        Some(3035)
    );
    assert!(matches!(
        grid.try_with_epsg(4326),
        Err(TmsError::CrsMismatch { .. })
    ));

    let wrapped = Bounds::new(170., -10., -170., 10.);
    let grid = GeoBox::from_bounds(wrapped, CrsModel::Geographic, Size::square(20)).unwrap();
    assert_eq!(grid.pixel_center(19, 0), (189.5, 9.5));
}
