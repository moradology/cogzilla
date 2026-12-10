use super::*;

#[test]
fn equator_and_standard_zones() {
    assert_eq!(auto_utm_epsg(0.0, 0.0).unwrap(), 32631);
    assert_eq!(auto_utm_epsg(-1e-15, 0.0).unwrap(), 32630);
    assert_eq!(auto_utm_epsg(0.0, -0.001).unwrap(), 32731);
    assert_eq!(auto_utm_epsg(-122.4194, 37.7749).unwrap(), 32610); // San Francisco
    assert_eq!(auto_utm_epsg(151.2093, -33.8688).unwrap(), 32756); // Sydney
}

#[test]
fn antimeridian_and_wrapped_longitudes() {
    assert_eq!(auto_utm_epsg(-180.0, 10.0).unwrap(), 32601);
    assert_eq!(auto_utm_epsg(-180.0, -10.0).unwrap(), 32701);
    assert_eq!(auto_utm_epsg(180.0, 10.0).unwrap(), 32660);
    assert_eq!(auto_utm_epsg(180.0, -10.0).unwrap(), 32760);
    assert_eq!(auto_utm_epsg(360.0, 10.0).unwrap(), 32631);
    assert_eq!(auto_utm_epsg(-360.0, -10.0).unwrap(), 32731);
}

#[test]
fn norway_and_svalbard_exceptions() {
    // Bergen, Norway (normally zone 31 by 6° bands, shifted to 32N)
    assert_eq!(auto_utm_epsg(5.3221, 60.3913).unwrap(), 32632);
    // Just west of 3°E stays in zone 31N
    assert_eq!(auto_utm_epsg(2.9, 60.3913).unwrap(), 32631);

    // Svalbard: Longyearbyen (15.63°E, 78.22°N) -> 32633
    assert_eq!(auto_utm_epsg(15.63, 78.22).unwrap(), 32633);
    assert_eq!(auto_utm_epsg(8.5, 78.0).unwrap(), 32631);
    assert_eq!(auto_utm_epsg(25.0, 78.0).unwrap(), 32635);
    assert_eq!(auto_utm_epsg(36.0, 78.0).unwrap(), 32637);
    assert_eq!(auto_utm_epsg(15.0, 84.0).unwrap(), 32661);
}

#[test]
fn polar_ups_fallbacks() {
    assert_eq!(auto_utm_epsg(0.0, 85.0).unwrap(), 32661);
    assert_eq!(auto_utm_epsg(15.63, 84.01).unwrap(), 32661);
    assert_eq!(auto_utm_epsg(0.0, 90.0).unwrap(), 32661);

    assert_eq!(auto_utm_epsg(0.0, -81.0).unwrap(), 32761);
    assert_eq!(auto_utm_epsg(0.0, -80.01).unwrap(), 32761);
    assert_eq!(auto_utm_epsg(0.0, -90.0).unwrap(), 32761);
    // Exact boundary lat = -80.0 is still UTM South
    assert_eq!(auto_utm_epsg(0.0, -80.0).unwrap(), 32731);
}

#[test]
fn rejects_invalid_coordinates() {
    assert!(matches!(
        auto_utm_epsg(f64::NAN, 0.0),
        Err(TmsError::InvalidCoord { .. })
    ));
    assert!(matches!(
        auto_utm_epsg(0.0, f64::NAN),
        Err(TmsError::InvalidCoord { .. })
    ));
    assert!(matches!(
        auto_utm_epsg(f64::INFINITY, 0.0),
        Err(TmsError::InvalidCoord { .. })
    ));
    assert!(matches!(
        auto_utm_epsg(0.0, 90.1),
        Err(TmsError::InvalidCoord { .. })
    ));
    assert!(matches!(
        auto_utm_epsg(0.0, -90.1),
        Err(TmsError::InvalidCoord { .. })
    ));
    assert!(matches!(
        auto_utm_epsg(720.1, 0.0),
        Err(TmsError::InvalidCoord { .. })
    ));
    assert!(matches!(
        auto_utm_epsg(-720.1, 0.0),
        Err(TmsError::InvalidCoord { .. })
    ));
}

#[test]
fn all_60_zones_and_exact_norway_svalbard_boundaries() {
    // Every standard UTM zone 1..=60 in both hemispheres
    for zone in 1u32..=60 {
        let lon = (zone as f64) * 6.0 - 183.0;
        assert_eq!(auto_utm_epsg(lon, 10.0).unwrap(), 32600 + zone);
        assert_eq!(auto_utm_epsg(lon, -10.0).unwrap(), 32700 + zone);
    }

    // Exact Southern Norway boundaries: lat in [56, 64), lon in [3, 12) -> 32632
    assert_eq!(auto_utm_epsg(3.0, 56.0).unwrap(), 32632);
    assert_eq!(auto_utm_epsg(11.999, 63.999).unwrap(), 32632);
    assert_eq!(auto_utm_epsg(3.0, 55.999).unwrap(), 32631); // south of Norway band
    assert_eq!(auto_utm_epsg(3.0, 64.0).unwrap(), 32631); // north of Norway band (exclusive)
    assert_eq!(auto_utm_epsg(12.0, 60.0).unwrap(), 32633); // east of Norway band (exclusive)

    // Exact Svalbard boundaries: lat in [72, 84), widened zones 31X, 33X, 35X, 37X
    assert_eq!(auto_utm_epsg(7.0, 71.999).unwrap(), 32632); // south of Svalbard band
    assert_eq!(auto_utm_epsg(0.0, 72.0).unwrap(), 32631);
    assert_eq!(auto_utm_epsg(8.999, 72.0).unwrap(), 32631);
    assert_eq!(auto_utm_epsg(9.0, 72.0).unwrap(), 32633);
    assert_eq!(auto_utm_epsg(20.999, 80.0).unwrap(), 32633);
    assert_eq!(auto_utm_epsg(21.0, 80.0).unwrap(), 32635);
    assert_eq!(auto_utm_epsg(32.999, 80.0).unwrap(), 32635);
    assert_eq!(auto_utm_epsg(33.0, 80.0).unwrap(), 32637);
    assert_eq!(auto_utm_epsg(41.999, 83.999).unwrap(), 32637);
    assert_eq!(auto_utm_epsg(42.0, 78.0).unwrap(), 32638); // east of Svalbard exceptions
    assert_eq!(auto_utm_epsg(-0.001, 78.0).unwrap(), 32630); // west of Svalbard exceptions

    // Multi-turn wrapped longitudes up to ±720°
    assert_eq!(auto_utm_epsg(720.0, 10.0).unwrap(), 32631);
    assert_eq!(auto_utm_epsg(-720.0, -10.0).unwrap(), 32731);
    assert_eq!(auto_utm_epsg(540.0, 10.0).unwrap(), 32660);
}
