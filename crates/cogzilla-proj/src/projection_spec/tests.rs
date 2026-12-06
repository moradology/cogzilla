use super::*;

#[test]
fn canonical_mercator_promotion_vs_build_base() {
    let sphere_spec = ProjectionSpec {
        method: ProjectionMethod::Mercator1sp {
            lon0_deg: 0.0,
            k0: 1.0,
        },
        ellipsoid: Ellipsoid::sphere(Ellipsoid::WGS84.a),
        metres_per_unit: 1.0,
        false_easting: 0.0,
        false_northing: 0.0,
    };
    assert!(matches!(sphere_spec.build_base(), CrsModel::Mercator(_)));
    assert!(matches!(sphere_spec.build(None), CrsModel::Epsg3857));

    let ellip_spec = ProjectionSpec {
        method: ProjectionMethod::Mercator2sp {
            lat_ts_deg: 0.0,
            lon0_deg: 0.0,
        },
        ellipsoid: Ellipsoid::WGS84,
        metres_per_unit: 1.0,
        false_easting: 0.0,
        false_northing: 0.0,
    };
    assert!(matches!(ellip_spec.build_base(), CrsModel::Mercator(_)));
    assert!(matches!(ellip_spec.build(None), CrsModel::WorldMercator));

    // Non-metre unit or datum shift must NOT promote to Epsg3857/WorldMercator.
    let km_spec = ProjectionSpec {
        metres_per_unit: 1000.0,
        ..ellip_spec
    };
    assert!(matches!(km_spec.build(None), CrsModel::Mercator(m) if (m.unit - 1000.0).abs() < 1e-9));
    let shifted = ellip_spec.build(Some(HelmertTransform::NAD27_TO_WGS84));
    assert!(matches!(
        shifted,
        CrsModel::DatumShifted { inner, .. } if matches!(*inner, CrsModel::Mercator(_))
    ));
}

#[test]
fn nonzero_offsets_preserved_in_km_and_geos_radians() {
    let tm_km = ProjectionSpec {
        method: ProjectionMethod::TransverseMercator {
            lat0_deg: 0.0,
            lon0_deg: -123.0,
            k0: 0.9996,
        },
        ellipsoid: Ellipsoid::WGS84,
        metres_per_unit: 1000.0,
        false_easting: 500.0,
        false_northing: 0.0,
    }
    .build(None);
    let (x, y) = tm_km.from_lonlat_deg(-123.0, 0.0);
    assert!((x - 500.0).abs() < 1e-9);
    assert!(y.abs() < 1e-9);

    let h = 35_786_023.0;
    let geos_rad = ProjectionSpec {
        method: ProjectionMethod::Geostationary {
            height_m: h,
            lon0_deg: -75.0,
            sweep: SweepAxis::X,
        },
        ellipsoid: Ellipsoid::WGS84,
        metres_per_unit: h,
        false_easting: 0.01,
        false_northing: -0.02,
    }
    .build(None);
    let (gx, gy) = geos_rad.from_lonlat_deg(-75.0, 0.0);
    assert!((gx - 0.01).abs() < 1e-9);
    assert!((gy - (-0.02)).abs() < 1e-9);
}
