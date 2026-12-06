use super::*;

#[test]
fn cf_datum_and_ellipsoid_name_classifiers() {
    assert!(is_wgs84_like_datum_name(""));
    assert!(is_wgs84_like_datum_name("unknown"));
    assert!(is_wgs84_like_datum_name("unnamed"));
    assert!(is_wgs84_like_datum_name("WGS_1984"));
    assert!(is_wgs84_like_datum_name("North American Datum 1983"));
    assert!(is_wgs84_like_datum_name("ETRS89"));
    assert!(is_wgs84_like_datum_name("GDA2020"));
    assert!(is_wgs84_like_datum_name("PZ-90"));
    assert!(is_wgs84_like_datum_name("MAGNA-SIRGAS"));
    // CF-only aliases do not force WKT authority validation to treat them as Wgs84Like.
    assert!(is_wgs84_like_datum_name("GRS80"));
    assert_eq!(classify_datum_name("GRS80"), None);
    assert!(!is_wgs84_like_datum_name("North American Datum 1927"));
    assert!(!is_wgs84_like_datum_name("OSGB_1936"));
    assert!(!is_wgs84_like_datum_name("European Datum 1950"));
    assert!(!is_wgs84_like_datum_name("Unknown Historical Datum"));

    assert!(is_wgs84_like_ellipsoid_name(""));
    assert!(is_wgs84_like_ellipsoid_name("WGS 84"));
    assert!(is_wgs84_like_ellipsoid_name("GRS_1980"));
    assert!(is_wgs84_like_ellipsoid_name("GRS 80"));
    assert!(is_wgs84_like_ellipsoid_name("Normal Sphere"));
    assert!(!is_wgs84_like_ellipsoid_name("unknown"));
    assert!(!is_wgs84_like_ellipsoid_name("Clarke 1866"));
    assert!(!is_wgs84_like_ellipsoid_name("Bessel 1841"));
}

#[test]
fn cf_datum_gate_handles_sphere_endpoint_and_zero_towgs84() {
    let base = CfDatumDeclaration {
        horizontal_datum_name: None,
        reference_ellipsoid_name: None,
        has_numeric_ellipsoid: true,
        towgs84: None,
    };
    // CF sphere gate uses half-open `6.35e6..6.40e6`.
    assert!(resolve_cf_datum(Ellipsoid::sphere(6_371_229.0), base).unwrap().is_none());
    assert!(resolve_cf_datum(Ellipsoid::sphere(6_400_000.0), base).is_err());

    let sphere = resolve_cf_datum(
        Ellipsoid::sphere(6_371_000.0),
        CfDatumDeclaration { towgs84: Some(&[0.0; 3]), ..base },
    )
    .unwrap()
    .unwrap();
    let (lon, lat) = sphere.datum_to_wgs84_deg(0.0, 45.0);
    assert_eq!(lon, 0.0);
    assert!((lat - 45.192_315_024).abs() < 1e-9);

    // Zero towgs84 on a historical ellipsoid still produces a Helmert transform (ellipsoid shift).
    let clarke66 = Ellipsoid::new(6_378_206.4, 294.978_698_213_898_2);
    let shift = resolve_cf_datum(
        clarke66,
        CfDatumDeclaration {
            horizontal_datum_name: Some("NAD27"),
            reference_ellipsoid_name: Some("Clarke 1866"),
            towgs84: Some(&[0.0; 7]),
            ..base
        },
    )
    .unwrap();
    assert!(shift.is_some());

    // Zero towgs84 on WGS84 elides the shift.
    let elided = resolve_cf_datum(
        Ellipsoid::WGS84,
        CfDatumDeclaration {
            horizontal_datum_name: Some("WGS 84"),
            towgs84: Some(&[0.0; 3]),
            ..base
        },
    )
    .unwrap();
    assert!(elided.is_none());
}
