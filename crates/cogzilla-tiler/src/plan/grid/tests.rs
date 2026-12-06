use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_tms::GeoBox;

use super::ValidatedGrid;

#[test]
fn validated_grid_rejects_degenerate_and_classifies_orientations() {
    let aff = |a, b, c, d, e, f| Affine2D { a, b, c, d, e, f };

    let zero = GeoBox {
        crs: CrsModel::Geographic,
        affine: aff(1.0, 0.0, 0.0, 0.0, -1.0, 10.0),
        width: 0,
        height: 10,
        epsg: Some(4326),
    };
    assert!(ValidatedGrid::try_new(&zero).is_err());

    let singular = GeoBox {
        crs: CrsModel::Geographic,
        affine: aff(0.0, 0.0, 0.0, 0.0, -1.0, 10.0),
        width: 10,
        height: 10,
        epsg: Some(4326),
    };
    assert!(ValidatedGrid::try_new(&singular).is_err());

    let non_finite = GeoBox {
        crs: CrsModel::Geographic,
        affine: aff(f64::NAN, 0.0, 0.0, 0.0, -1.0, 10.0),
        width: 10,
        height: 10,
        epsg: Some(4326),
    };
    assert!(ValidatedGrid::try_new(&non_finite).is_err());

    let north_up = GeoBox::new(
        CrsModel::Geographic,
        aff(0.5, 0.0, 10.0, 0.0, -0.5, 20.0),
        4,
        4,
    )
    .unwrap();
    let g = ValidatedGrid::try_new(&north_up).unwrap();
    assert!(g.is_north_up());
    assert!(g.general_affine().is_none());
    let nu = g.north_up().unwrap();
    assert_eq!(nu.bbox(), [10.0, 18.0, 12.0, 20.0]);
    assert_eq!(g.pixel_center(0.0, 0.0), (10.25, 19.75));

    let south_up = GeoBox::new(
        CrsModel::Geographic,
        aff(0.5, 0.0, 10.0, 0.0, 0.5, 18.0),
        4,
        4,
    )
    .unwrap();
    let gs = ValidatedGrid::try_new(&south_up).unwrap();
    assert!(!gs.is_north_up());
    assert!(gs.is_axis_aligned());
    assert_eq!(gs.require_axis_aligned("test").unwrap(), [10.0, 18.0, 12.0, 20.0]);
    assert!(gs.north_up().is_none());
    assert!(gs.require_north_up("test").is_err());
    assert_eq!(gs.general_affine(), Some(south_up.affine));
    assert_eq!(gs.pixel_center(0.0, 0.0), (10.25, 18.25));

    let rotated = GeoBox::new(
        CrsModel::Geographic,
        aff(0.0, 0.5, 10.0, -0.5, 0.0, 20.0),
        4,
        4,
    )
    .unwrap();
    let gr = ValidatedGrid::try_new(&rotated).unwrap();
    assert!(!gr.is_north_up());
    assert!(!gr.is_axis_aligned());
    assert!(gr.require_axis_aligned("test").is_err());
    assert!(gr.north_up().is_none());
    assert_eq!(gr.pixel_center(0.0, 0.0), (10.25, 19.75));
}
