use super::*;

#[test]
fn const_eccentricity_matches_spherical_and_flattened_mercator() {
    const SPHERE: Ellipsoid = Ellipsoid::from_a_inv_f(6_378_137.0, f64::INFINITY);
    assert_eq!(SPHERE.e, 0.0);
    let y = Mercator::new_1sp(SPHERE, 0.0, 1.0, 0.0, 0.0).forward_y(45.0_f64.to_radians());
    assert!((y - 5_621_521.486).abs() < 0.001);
    let flat = Ellipsoid::from_a_inv_f(6_378_137.0, 2.0);
    assert!((flat.e - flat.e2.sqrt()).abs() < f64::EPSILON);
}

#[test]
fn hotine_b_obtuse_azimuth_maps_centre_to_origin() {
    for lat0_deg in [40.0, -40.0] {
        let hom = HotineObliqueMercator::new(HotineObliqueMercatorParams {
            ellip: Ellipsoid::WGS84, lat0_deg, lonc_deg: 10.0, alpha_deg: 120.0,
            gamma_deg: 120.0, k0: 1.0, false_easting: 0.0, false_northing: 0.0, no_uoff: false,
        });
        let (x, y) = hom.forward(10.0_f64.to_radians(), lat0_deg.to_radians());
        assert!(x.hypot(y) < 1e-7, "({x}, {y})");
    }
}

#[test]
fn polar_stereographic_true_scale_at_pole() {
    for sign in [-1.0, 1.0] {
        let ps = PolarStereographic::new(Ellipsoid::WGS84, sign * 90.0, 0.0, 0.0, 0.0);
        let (x, y) = ps.forward(0.0, sign * 80.0_f64.to_radians());
        assert_eq!(x, 0.0);
        assert!((y + sign * 1_119_669.152).abs() < 0.001);
    }
}

#[test]
fn southern_lambert_conic_apex_inverts_to_pole() {
    let lcc = LambertConformalConic::new_2sp(Ellipsoid::WGS84, -18.0, -36.0, 0.0, 134.0, 0.0, 0.0);
    let pole = -std::f64::consts::FRAC_PI_2;
    let (x, y) = lcc.forward(134.0_f64.to_radians(), pole);
    assert!((y + 15_381_412.627).abs() < 0.001);
    assert_eq!(lcc.inverse(x, y), (lcc.lon0, pole));
}

#[test]
fn polar_laea_rejects_antipode_at_every_longitude() {
    for (code, lat) in [(6931, -90.0), (6932, 90.0)] {
        let dst = crate::CrsModel::from_epsg(code).unwrap();
        for lon in [0.0, 90.0] {
            assert!(crate::CrsModel::Geographic.transform_point(&dst, lon, lat).is_none());
            assert!(crate::CrsModel::Geographic.transform_point(&dst, lon, lat * 0.999).is_some());
        }
    }
}

#[test]
fn albers_inverse_returns_nan_inside_polar_hole() {
    // EPSG:3338 (NAD83 / Alaska Albers): lat1=55, lat2=65, lat0=50, lon0=-154
    let aea = AlbersEqualArea::new(Ellipsoid::GRS80, 55.0, 65.0, 50.0, -154.0, 0.0, 0.0);
    // Point well inside the polar hole (rho < rho_pole ~ 965 km)
    let (lon, lat) = aea.inverse(0.0, 3_935_540.0);
    assert!(lon.is_nan() && lat.is_nan(), "expected (NaN, NaN) inside Albers polar hole, got ({lon}, {lat})");
    // Valid point in Alaska round-trips accurately
    let (e, n) = aea.forward((-150.0_f64).to_radians(), 61.0_f64.to_radians());
    let (lon2, lat2) = aea.inverse(e, n);
    assert!((lon2.to_degrees() + 150.0).abs() < 1e-7);
    assert!((lat2.to_degrees() - 61.0).abs() < 1e-7);
}

#[test]
fn opposite_poles_and_conic_wedge_return_nan() {
    // North Polar Stereographic (EPSG:3413) at South Pole must be NaN (not ~2e23 m)
    let nps = PolarStereographic::new(Ellipsoid::WGS84, 70.0, -45.0, 0.0, 0.0);
    let (x, y) = nps.forward(0.0, -std::f64::consts::FRAC_PI_2);
    assert!(x.is_nan() && y.is_nan(), "North Polar Stereo at -90 must be NaN, got ({x}, {y})");

    // South Polar Stereographic (EPSG:3031) at North Pole must be NaN
    let sps = PolarStereographic::new(Ellipsoid::WGS84, -71.0, 0.0, 0.0, 0.0);
    let (x, y) = sps.forward(0.0, std::f64::consts::FRAC_PI_2);
    assert!(x.is_nan() && y.is_nan(), "South Polar Stereo at +90 must be NaN, got ({x}, {y})");

    // Canadian NAD83 LCC (EPSG:3978): South Pole forward must be NaN, and unmapped cone wedge
    // inverse at (500_000, 15_000_000) must be NaN (not ghost Eurasia)
    let lcc = LambertConformalConic::new_2sp(
        Ellipsoid::GRS80,
        49.0,
        77.0,
        49.0,
        -95.0,
        0.0,
        0.0,
    );
    let (fx, fy) = lcc.forward(0.0, -std::f64::consts::FRAC_PI_2);
    assert!(fx.is_nan() && fy.is_nan(), "LCC at -90 must be NaN, got ({fx}, {fy})");
    let (ilo, ila) = lcc.inverse(500_000.0, 15_000_000.0);
    assert!(ilo.is_nan() && ila.is_nan(), "LCC unmapped cone wedge must be NaN, got ({ilo}, {ila})");

    // Albers Equal Area (EPSG:5070): unmapped cone wedge north of apex must be NaN
    let aea = AlbersEqualArea::new(Ellipsoid::GRS80, 29.5, 45.5, 23.0, -96.0, 0.0, 0.0);
    let (alo, ala) = aea.inverse(500_000.0, 10_000_000.0);
    assert!(alo.is_nan() && ala.is_nan(), "Albers unmapped cone wedge must be NaN, got ({alo}, {ala})");

    // Audit #70 #1: Sinusoidal out-of-lobe polar coordinates (x != 0 at y = +y_pole) must be NaN
    let sinu = Sinusoidal::new(Ellipsoid::sphere(6_371_007.181), 0.0, 0.0, 0.0);
    let y_pole = 6_371_007.181 * std::f64::consts::FRAC_PI_2;
    let (slo, sla) = sinu.inverse(-1_111_950.0, y_pole);
    assert!(slo.is_nan() && sla.is_nan(), "Sinusoidal off-lobe pole must be NaN, got ({slo}, {sla})");
    let (plo, pla) = sinu.inverse(0.0, y_pole);
    assert!(plo.abs() < 1e-12 && (pla - std::f64::consts::FRAC_PI_2).abs() < 1e-12);

    // Audit #70 #6: Southern Hemisphere LCC at South Pole must land on cone apex (rho == 0)
    let s_lcc = LambertConformalConic::new_2sp(
        Ellipsoid::WGS84,
        -5.0,
        -7.0,
        -6.0,
        0.0,
        0.0,
        0.0,
    );
    let (sx, sy) = s_lcc.forward(0.5, -std::f64::consts::FRAC_PI_2);
    assert!(sx.abs() < 1e-6, "Southern LCC South Pole X must be 0, got {sx}");
    assert!((sy - s_lcc.rho0).abs() < 1e-6, "Southern LCC South Pole Y must equal rho0, got {sy} vs {}", s_lcc.rho0);
}

#[test]
fn oblique_stereographic_matches_epsg_gn7_2_amersfoort() {
    // EPSG Guidance Note 7-2 §1.3.13 worked example (EPSG:28992 Amersfoort / RD New):
    // lat = 53° N, lon = 6° E (on Bessel 1841) => E = 196105.283 m, N = 557057.739 m.
    let rd = ObliqueStereographic::new(
        Ellipsoid::BESSEL_1841,
        52.156_160_555_555_55,
        5.387_638_888_888_89,
        0.999_907_9,
        155_000.0,
        463_000.0,
    );
    let (e, n) = rd.forward(6.0_f64.to_radians(), 53.0_f64.to_radians());
    assert!((e - 196_105.283).abs() < 1e-2, "RD New easting {e}");
    assert!((n - 557_057.739).abs() < 1e-2, "RD New northing {n}");
    let (lon, lat) = rd.inverse(e, n);
    assert!((lon.to_degrees() - 6.0).abs() < 1e-9);
    assert!((lat.to_degrees() - 53.0).abs() < 1e-9);
}

#[test]
fn swiss_oblique_mercator_matches_swisstopo_origin_and_roundtrips() {
    let lv95 = SwissObliqueMercator::new(
        Ellipsoid::BESSEL_1841,
        46.952_405_555_555_56,
        7.439_583_333_333_333,
        2_600_000.0,
        1_200_000.0,
    );
    // Bern origin maps to exact false easting/northing.
    let (e0, n0) = lv95.forward(
        7.439_583_333_333_333_f64.to_radians(),
        46.952_405_555_555_56_f64.to_radians(),
    );
    assert!((e0 - 2_600_000.0).abs() < 1e-3, "LV95 origin E={e0}");
    assert!((n0 - 1_200_000.0).abs() < 1e-3, "LV95 origin N={n0}");
    // Zurich (CH1903: 8.54°E, 47.37°N) round-trips to sub-nanometre.
    let (ez, nz) = lv95.forward(8.54_f64.to_radians(), 47.37_f64.to_radians());
    let (lon, lat) = lv95.inverse(ez, nz);
    assert!((lon.to_degrees() - 8.54).abs() < 1e-9);
    assert!((lat.to_degrees() - 47.37).abs() < 1e-9);
}

#[test]
fn osgb36_bng_and_helmert_roundtrip() {
    // Caister Water Tower (OS Guide to Coordinate Systems):
    // OSGB36: 52°39'27.2531"N, 1°43'04.5177"E => BNG E = 651409.903 m, N = 313177.270 m
    let bng_tm = TransverseMercator::new(
        Ellipsoid::AIRY_1830,
        -2.0,
        49.0,
        0.999_601_271_7,
        400_000.0,
        -100_000.0,
    );
    let lat_osgb: f64 = 52.0 + 39.0 / 60.0 + 27.2531 / 3600.0;
    let lon_osgb: f64 = 1.0 + 43.0 / 60.0 + 4.5177 / 3600.0;
    let (e, n) = bng_tm.forward(lon_osgb.to_radians(), lat_osgb.to_radians());
    assert!((e - 651_409.903).abs() < 1e-2, "BNG E={e}");
    assert!((n - 313_177.270).abs() < 1e-2, "BNG N={n}");

    // Full EPSG:27700 via Helmert from WGS84 (52.657977°N, 1.716038°E) lands within ~2 m.
    let (dlon, dlat) = HelmertTransform::OSGB36_TO_WGS84.wgs84_to_datum_deg(1.716_038, 52.657_977);
    let (ew, nw) = bng_tm.forward(dlon.to_radians(), dlat.to_radians());
    assert!((ew - 651_409.9).abs() < 5.0, "WGS84->BNG E={ew}");
    assert!((nw - 313_177.3).abs() < 5.0, "WGS84->BNG N={nw}");

    // Exact algebraic inverse on all 4 built-in Helmert transforms.
    for (h, lon, lat) in [
        (HelmertTransform::OSGB36_TO_WGS84, -0.1276, 51.5072),
        (HelmertTransform::AMERSFOORT_TO_WGS84, 4.9041, 52.3676),
        (HelmertTransform::CH1903_TO_WGS84, 7.4474, 46.9480),
        (HelmertTransform::NAD27_TO_WGS84, -122.4194, 37.7749),
    ] {
        let (dlon, dlat) = h.wgs84_to_datum_deg(lon, lat);
        let (lon2, lat2) = h.datum_to_wgs84_deg(dlon, dlat);
        // 2D-only (h=0) round-trip across different ellipsoids has ~1 mm height-projection residual.
        assert!((lon2 - lon).abs() < 1e-7, "Helmert lon round-trip: {lon} -> {lon2}");
        assert!((lat2 - lat).abs() < 1e-7, "Helmert lat round-trip: {lat} -> {lat2}");
    }
}

#[test]
fn equirectangular_and_mercator_roundtrip() {
    let eqc = Equirectangular::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (ex, ey) = eqc.forward((-122.4_f64).to_radians(), 37.8_f64.to_radians());
    let (elo, ela) = eqc.inverse(ex, ey);
    assert!((elo.to_degrees() + 122.4).abs() < 1e-10);
    assert!((ela.to_degrees() - 37.8).abs() < 1e-10);

    // EPSG:4087 at (25°E, 35°N) matches PROJ 9.8.1 ellipsoidal meridional arc (issue #1257).
    let (x35, y35) = eqc.forward(25.0_f64.to_radians(), 35.0_f64.to_radians());
    assert!((x35 - 2_782_987.269_832).abs() < 1e-3, "x35={x35}");
    assert!((y35 - 3_874_592.901_695).abs() < 1e-3, "y35={y35}");

    // Non-zero standard parallel + lat_0 + false origins on WGS84.
    let eqc_ts = Equirectangular::new(Ellipsoid::WGS84, 40.0, 10.0, 20.0, 500_000.0, 100_000.0);
    let (x_ts, y_ts) = eqc_ts.forward(30.0_f64.to_radians(), 45.0_f64.to_radians());
    assert!((x_ts - 1_353_938.569_586).abs() < 1e-3, "x_ts={x_ts}");
    assert!((y_ts - 3_979_089.544_743).abs() < 1e-3, "y_ts={y_ts}");
    let (lo_ts, la_ts) = eqc_ts.inverse(x_ts, y_ts);
    assert!((lo_ts.to_degrees() - 30.0).abs() < 1e-10);
    assert!((la_ts.to_degrees() - 45.0).abs() < 1e-10);

    // Spherical ellipsoid uses spherical equations.
    let eqc_sph = Equirectangular::new(Ellipsoid::sphere(6_371_000.0), 40.0, 0.0, 20.0, 0.0, 0.0);
    let (xs, ys) = eqc_sph.forward(25.0_f64.to_radians(), 35.0_f64.to_radians());
    assert!((xs - 425_901.278_295).abs() < 1e-3, "xs={xs}");
    assert!((ys - 3_891_822.432_560).abs() < 1e-3, "ys={ys}");
    let (los, las) = eqc_sph.inverse(xs, ys);
    assert!((los.to_degrees() - 25.0).abs() < 1e-10);
    assert!((las.to_degrees() - 35.0).abs() < 1e-10);

    // Out-of-domain and NaN inputs return (NaN, NaN).
    let (nan_lo, nan_la) = eqc.inverse(f64::NAN, 0.0);
    assert!(nan_lo.is_nan() && nan_la.is_nan());
    let (oob_lo, oob_la) = eqc.inverse(0.0, 20_000_000.0);
    assert!(oob_lo.is_nan() && oob_la.is_nan());

    let m2 = Mercator::new_2sp(Ellipsoid::WGS84, -41.0, 100.0, 0.0, 0.0);
    let (mx, my) = m2.forward(145.0_f64.to_radians(), (-37.8_f64).to_radians());
    let (mlo, mla) = m2.inverse(mx, my);
    assert!((mlo.to_degrees() - 145.0).abs() < 1e-10);
    assert!((mla.to_degrees() + 37.8).abs() < 1e-10);
}

#[test]
fn wgs84_meters_per_degree_matches_geodetic_radii() {
    let (lon0, lat0) = Ellipsoid::WGS84.meters_per_degree(0.0);
    assert!((lon0 - 111_319.490_793).abs() < 1e-3, "lon0={lon0}");
    assert!((lat0 - 110_574.275_822).abs() < 1e-3, "lat0={lat0}");

    let (lon45, lat45) = Ellipsoid::WGS84.meters_per_degree(45.0);
    assert!((lon45 - 78_846.835_094).abs() < 1e-3, "lon45={lon45}");
    assert!((lat45 - 111_131.777_414).abs() < 1e-3, "lat45={lat45}");

    // Pole clamp keeps longitudinal scale strictly positive and finite.
    let (lon90, lat90) = Ellipsoid::WGS84.meters_per_degree(90.0);
    assert!(lon90.is_finite() && lon90 > 100.0);
    assert!(lat90.is_finite() && lat90 > 111_000.0);
}

#[test]
fn geostationary_sweep_difference_and_horizon_nan() {
    let gx = Geostationary::new(Ellipsoid::GRS80, 35_786_023.0, -75.0, SweepAxis::X, 0.0, 0.0);
    let gy = Geostationary::new(Ellipsoid::GRS80, 35_786_023.0, -75.0, SweepAxis::Y, 0.0, 0.0);
    let (xx, xy) = gx.forward((-55.0_f64).to_radians(), 30.0_f64.to_radians());
    let (yx, yy) = gy.forward((-55.0_f64).to_radians(), 30.0_f64.to_radians());
    assert!((xx - yx).abs() > 6000.0 && (xy - yy).abs() > 3500.0);

    // Far hemisphere & poles must return (NaN, NaN).
    let (fx, fy) = gx.forward(105.0_f64.to_radians(), 0.0);
    assert!(fx.is_nan() && fy.is_nan());
    let (px, py) = gx.forward((-75.0_f64).to_radians(), std::f64::consts::FRAC_PI_2);
    assert!(px.is_nan() && py.is_nan());

    // Deep-space & anti-nadir rays must return (NaN, NaN).
    let (sx, sy) = gx.inverse(6_000_000.0, 6_000_000.0);
    assert!(sx.is_nan() && sy.is_nan());
    let (bx, by) = gx.inverse(std::f64::consts::PI * gx.h, 0.0);
    assert!(bx.is_nan() && by.is_nan());
}

#[test]
fn sjtsk_kertau_tananarive_helmert_roundtrips() {
    for (h, lon, lat) in [
        (HelmertTransform::SJTSK_TO_WGS84, 14.42, 50.08),
        (HelmertTransform::KERTAU_TO_WGS84, 102.095, 3.965),
        (HelmertTransform::TANANARIVE_TO_WGS84, 46.87, -18.765),
    ] {
        let (dlon, dlat) = h.wgs84_to_datum_deg(lon, lat);
        let (lon2, lat2) = h.datum_to_wgs84_deg(dlon, dlat);
        assert!((lon2 - lon).abs() < 1e-7, "lon {lon} -> {lon2}");
        assert!((lat2 - lat).abs() < 1e-7, "lat {lat} -> {lat2}");
    }
}

#[test]
fn hotine_oblique_mercator_variant_a_b_equatorial_and_domain_boundaries() {
    // Variant B (no_uoff = false): Alaska Zone 1-style oblique Mercator
    let hom_b = HotineObliqueMercator::new(HotineObliqueMercatorParams {
        ellip: Ellipsoid::WGS84,
        lat0_deg: 57.0,
        lonc_deg: -133.666_666_666_7,
        alpha_deg: -36.869_897_645_8,
        gamma_deg: -36.869_897_645_8,
        k0: 0.9999,
        false_easting: 5_000_000.0,
        false_northing: -5_000_000.0,
        no_uoff: false,
    });
    assert!(hom_b.u_c.abs() > 1.0, "Variant B must have non-zero u_c");

    // Variant A (no_uoff = true): Kertau RSO Malaya (EPSG:3168-style)
    let hom_a = HotineObliqueMercator::new(HotineObliqueMercatorParams {
        ellip: Ellipsoid::EVEREST_1830_RSO,
        lat0_deg: 4.0,
        lonc_deg: 102.25,
        alpha_deg: 323.025_796_466_666_65,
        gamma_deg: 323.130_102_361_111_1,
        k0: 0.999_84,
        false_easting: 804_671.0,
        false_northing: 0.0,
        no_uoff: true,
    });
    assert_eq!(hom_a.u_c, 0.0, "Variant A must have u_c == 0.0");

    // Equatorial origin branch (|lat0| < 1e-10)
    let hom_eq = HotineObliqueMercator::new(HotineObliqueMercatorParams {
        ellip: Ellipsoid::WGS84,
        lat0_deg: 0.0,
        lonc_deg: 15.0,
        alpha_deg: 30.0,
        gamma_deg: 30.0,
        k0: 0.9996,
        false_easting: 500_000.0,
        false_northing: 0.0,
        no_uoff: false,
    });
    assert_eq!(hom_eq.u_c, 0.0);

    for (proj, lon_deg, lat_deg) in [
        (&hom_b, -134.4197_f64, 58.3019_f64),
        (&hom_b, -131.6461, 55.3422),
        (&hom_a, 101.6869, 3.1390),
        (&hom_a, 103.8198, 1.3521),
        (&hom_eq, 16.5, 2.25),
        (&hom_eq, 13.5, -3.5),
    ] {
        let (e, n) = proj.forward(lon_deg.to_radians(), lat_deg.to_radians());
        assert!(e.is_finite() && n.is_finite(), "non-finite forward for ({lon_deg}, {lat_deg})");
        let (lon2, lat2) = proj.inverse(e, n);
        assert!(
            (lon2.to_degrees() - lon_deg).abs() < 1e-8,
            "HOM lon round-trip: {lon_deg} -> {}",
            lon2.to_degrees()
        );
        assert!(
            (lat2.to_degrees() - lat_deg).abs() < 1e-8,
            "HOM lat round-trip: {lat_deg} -> {}",
            lat2.to_degrees()
        );
    }

    // Domain boundaries: poles and non-finite inputs return (NaN, NaN)
    for &(lon, lat) in &[
        (0.0, std::f64::consts::FRAC_PI_2),
        (0.0, -std::f64::consts::FRAC_PI_2),
        (f64::NAN, 0.5),
        (0.5, f64::INFINITY),
    ] {
        let (x, y) = hom_b.forward(lon, lat);
        assert!(x.is_nan() && y.is_nan(), "expected NaN for ({lon}, {lat}), got ({x}, {y})");
    }
    let (ilon, ilat) = hom_b.inverse(f64::NAN, 0.0);
    assert!(ilon.is_nan() && ilat.is_nan());
    let (ilon2, ilat2) = hom_b.inverse(1e12, 0.0);
    assert!(ilon2.is_nan() && ilat2.is_nan());
}

#[test]
fn krovak_east_north_and_south_west_roundtrip_and_domain_boundaries() {
    let k_en = Krovak::sjtsk(true);
    let k_sw = Krovak::sjtsk(false);

    for (lon_deg, lat_deg) in [(14.42076_f64, 50.08804_f64), (16.60684, 49.19506), (17.10775, 48.14859)]
    {
        let (x_en, y_en) = k_en.forward(lon_deg.to_radians(), lat_deg.to_radians());
        let (x_sw, y_sw) = k_sw.forward(lon_deg.to_radians(), lat_deg.to_radians());
        // East-North (EPSG:5514) is (-yw, -xs) of South-West (EPSG:5513) (xs, yw)
        assert!((x_en + y_sw).abs() < 1e-9, "x_en={x_en} vs -y_sw={}", -y_sw);
        assert!((y_en + x_sw).abs() < 1e-9, "y_en={y_en} vs -x_sw={}", -x_sw);

        let (lon_en, lat_en) = k_en.inverse(x_en, y_en);
        assert!((lon_en.to_degrees() - lon_deg).abs() < 1e-8);
        assert!((lat_en.to_degrees() - lat_deg).abs() < 1e-8);

        let (lon_sw, lat_sw) = k_sw.inverse(x_sw, y_sw);
        assert!((lon_sw.to_degrees() - lon_deg).abs() < 1e-8);
        assert!((lat_sw.to_degrees() - lat_deg).abs() < 1e-8);
    }

    // Domain boundaries: poles, non-finite inputs, and cone apex (rho == 0) return (NaN, NaN)
    for &(lon, lat) in &[
        (0.0, std::f64::consts::FRAC_PI_2),
        (0.0, -std::f64::consts::FRAC_PI_2),
        (f64::NAN, 0.8),
        (0.2, f64::NEG_INFINITY),
    ] {
        let (x, y) = k_en.forward(lon, lat);
        assert!(x.is_nan() && y.is_nan());
    }
    let (o_lon, o_lat) = k_en.inverse(0.0, 0.0);
    assert!(o_lon.is_nan() && o_lat.is_nan());
    let (n_lon, n_lat) = k_en.inverse(f64::NAN, -1_000_000.0);
    assert!(n_lon.is_nan() && n_lat.is_nan());
}

#[test]
fn helmert_transform_identity_poles_and_non_finite() {
    let identity =
        HelmertTransform::position_vector(Ellipsoid::WGS84, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0);
    for &(lon, lat) in &[
        (0.0, 0.0),
        (-122.4194, 37.7749),
        (179.9, -45.0),
        (0.0, 90.0),
        (0.0, -90.0),
    ] {
        let (lon_w, lat_w) = identity.datum_to_wgs84_deg(lon, lat);
        assert!((lat_w - lat).abs() < 1e-10, "identity lat {lat} -> {lat_w}");
        if lat.abs() < 89.9 {
            assert!((lon_w - lon).abs() < 1e-10, "identity lon {lon} -> {lon_w}");
        }
        let (lon_d, lat_d) = identity.wgs84_to_datum_deg(lon_w, lat_w);
        assert!((lat_d - lat).abs() < 1e-10);
        if lat.abs() < 89.9 {
            assert!((lon_d - lon).abs() < 1e-10);
        }
    }

    // Non-finite inputs return (NaN, NaN) in both directions
    for &(lon, lat) in &[(f64::NAN, 10.0), (10.0, f64::INFINITY), (f64::NEG_INFINITY, 0.0)] {
        let (a, b) = HelmertTransform::OSGB36_TO_WGS84.datum_to_wgs84_deg(lon, lat);
        assert!(a.is_nan() && b.is_nan());
        let (c, d) = HelmertTransform::OSGB36_TO_WGS84.wgs84_to_datum_deg(lon, lat);
        assert!(c.is_nan() && d.is_nan());
    }
}

#[test]
fn polar_stereographic_pole_scale_and_hemisphere_roundtrips() {
    // UPS North (EPSG:32661) and UPS South (EPSG:32761)
    let ups_n = PolarStereographic::new_pole_scale(
        Ellipsoid::WGS84,
        false,
        0.994,
        0.0,
        2_000_000.0,
        2_000_000.0,
    );
    let ups_s = PolarStereographic::new_pole_scale(
        Ellipsoid::WGS84,
        true,
        0.994,
        0.0,
        2_000_000.0,
        2_000_000.0,
    );

    // Exact poles map to (FE, FN) and invert back to ±90°
    let (nx, ny) = ups_n.forward(0.0, std::f64::consts::FRAC_PI_2);
    assert!((nx - 2_000_000.0).abs() < 1e-6 && (ny - 2_000_000.0).abs() < 1e-6);
    let (_, nlat) = ups_n.inverse(2_000_000.0, 2_000_000.0);
    assert!((nlat.to_degrees() - 90.0).abs() < 1e-9);

    let (sx, sy) = ups_s.forward(0.0, -std::f64::consts::FRAC_PI_2);
    assert!((sx - 2_000_000.0).abs() < 1e-6 && (sy - 2_000_000.0).abs() < 1e-6);
    let (_, slat) = ups_s.inverse(2_000_000.0, 2_000_000.0);
    assert!((slat.to_degrees() + 90.0).abs() < 1e-9);

    // Opposite poles return NaN
    let (ox, oy) = ups_n.forward(0.0, -std::f64::consts::FRAC_PI_2);
    assert!(ox.is_nan() && oy.is_nan());
    let (ox2, oy2) = ups_s.forward(0.0, std::f64::consts::FRAC_PI_2);
    assert!(ox2.is_nan() && oy2.is_nan());

    // High-latitude round-trips across all four quadrants
    for &(lon_deg, lat_deg) in &[(-135.0_f64, 84.5_f64), (45.0, 72.0), (179.5, 88.0)] {
        let (e, n) = ups_n.forward(lon_deg.to_radians(), lat_deg.to_radians());
        let (lon2, lat2) = ups_n.inverse(e, n);
        assert!((lon2.to_degrees() - lon_deg).abs() < 1e-8);
        assert!((lat2.to_degrees() - lat_deg).abs() < 1e-8);
    }
    for &(lon_deg, lat_deg) in &[(-60.0_f64, -82.0_f64), (120.0, -75.5), (-179.5, -88.0)] {
        let (e, n) = ups_s.forward(lon_deg.to_radians(), lat_deg.to_radians());
        let (lon2, lat2) = ups_s.inverse(e, n);
        assert!((lon2.to_degrees() - lon_deg).abs() < 1e-8);
        assert!((lat2.to_degrees() - lat_deg).abs() < 1e-8);
    }
}

#[test]
fn utm_zones_north_south_antimeridian_and_domain_boundaries() {
    for (zone, south, lon_deg, lat_deg) in [
        (1u8, false, -177.0_f64, 0.0_f64),
        (1, true, -177.0, 0.0),
        (10, false, -122.4194, 37.7749),
        (31, false, 3.0, 48.8566),
        (56, true, 151.2093, -33.8688),
        (60, false, 177.0, 20.0),
        (60, true, 177.0, -20.0),
    ] {
        let utm = TransverseMercator::utm(Ellipsoid::WGS84, zone, south);
        let (e, n) = utm.forward(lon_deg.to_radians(), lat_deg.to_radians());
        assert!(e.is_finite() && n.is_finite());
        if (lon_deg - ((zone as f64) * 6.0 - 183.0)).abs() < 1e-12 && lat_deg == 0.0 {
            assert!((e - 500_000.0).abs() < 1e-6);
            let expected_n = if south { 10_000_000.0 } else { 0.0 };
            assert!((n - expected_n).abs() < 1e-6);
        }
        let (lon2, lat2) = utm.inverse(e, n);
        assert!((lon2.to_degrees() - lon_deg).abs() < 1e-8);
        assert!((lat2.to_degrees() - lat_deg).abs() < 1e-8);
    }

    // Antimeridian wrap: UTM zone 60 (lon0 = +177°) projecting point at -179° (+4° east of lon0)
    let utm60 = TransverseMercator::utm(Ellipsoid::WGS84, 60, false);
    let (e_am, n_am) = utm60.forward((-179.0_f64).to_radians(), 10.0_f64.to_radians());
    assert!(e_am > 500_000.0 && e_am < 1_000_000.0 && n_am.is_finite());

    // Outside Transverse Mercator domain (|dlon| > 1.32 rad or |lat| > 1.56 rad) returns NaN
    let utm31 = TransverseMercator::utm(Ellipsoid::WGS84, 31, false);
    let (x_far, y_far) = utm31.forward(100.0_f64.to_radians(), 0.0);
    assert!(x_far.is_nan() && y_far.is_nan());
    let (x_pole, y_pole) = utm31.forward(3.0_f64.to_radians(), 89.8_f64.to_radians());
    assert!(x_pole.is_nan() && y_pole.is_nan());
}

#[test]
fn mercator_latitude_clamping_domain_boundaries_and_rotated_pole() {
    let m1 = Mercator::new_1sp(Ellipsoid::WGS84, 150.0, 1.0, 500_000.0, 100_000.0);
    let (x, y) = m1.forward(165.0_f64.to_radians(), (-33.8_f64).to_radians());
    let (lon, lat) = m1.inverse(x, y);
    assert!((lon.to_degrees() - 165.0).abs() < 1e-10);
    assert!((lat.to_degrees() + 33.8).abs() < 1e-10);

    // Poles return NaN for forward_y
    assert!(m1.forward_y(std::f64::consts::FRAC_PI_2).is_nan());
    assert!(m1.forward_y(-std::f64::consts::FRAC_PI_2).is_nan());
    assert!(m1.forward_y(std::f64::consts::FRAC_PI_2 - 1e-10).is_nan());

    // Inverse beyond |dlon| > pi returns (NaN, NaN)
    let (oob_lon, oob_lat) = m1.inverse(500_000.0 + m1.ak * 3.5, 100_000.0);
    assert!(oob_lon.is_nan() && oob_lat.is_nan());

    // Extreme |psi| > 35 and ±INFINITY clamp cleanly to ±pi/2; NaN stays NaN
    let (_, lat_hi) = m1.inverse(500_000.0, 100_000.0 + m1.ak * 40.0);
    assert!((lat_hi - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    let (_, lat_lo) = m1.inverse(500_000.0, 100_000.0 - m1.ak * 40.0);
    assert!((lat_lo + std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    let (_, lat_inf) = m1.inverse(500_000.0, f64::INFINITY);
    assert!((lat_inf - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    let (_, lat_nan) = m1.inverse(500_000.0, f64::NAN);
    assert!(lat_nan.is_nan());

    // RotatedPole round-trip and non-finite rejection
    let rp = RotatedPole::new(39.25, -162.0, 0.0);
    let (rlon, rlat) = rp.forward(10.0_f64.to_radians(), 50.0_f64.to_radians());
    let (glon, glat) = rp.inverse(rlon, rlat);
    assert!((glon.to_degrees() - 10.0).abs() < 1e-9);
    assert!((glat.to_degrees() - 50.0).abs() < 1e-9);
    let (nx, ny) = rp.forward(f64::NAN, 0.5);
    assert!(nx.is_nan() && ny.is_nan());
    let (ix, iy) = rp.inverse(0.0, f64::INFINITY);
    assert!(ix.is_nan() && iy.is_nan());
}

#[test]
fn mollweide_forward_inverse_proj_reference_and_edges() {
    let moll = Mollweide::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0);

    // Exact PROJ reference values (`pyproj` ESRI:54009 / `+proj=moll +datum=WGS84 +units=m`).
    let proj_refs: &[(f64, f64, f64, f64)] = &[
        (0.0, 0.0, 0.0, 0.0),
        (90.0, 0.0, 9_020_047.848_073_646, 0.0),
        (180.0, 0.0, 18_040_095.696_147_293, 0.0),
        (-180.0, 0.0, -18_040_095.696_147_293, 0.0),
        (0.0, 45.0, 0.0, 5_340_244.911_544_235),
        (90.0, 45.0, 7_269_322.352_617_465, 5_340_244.911_544_235),
        (180.0, 45.0, 14_538_644.705_234_93, 5_340_244.911_544_235),
        (0.0, 89.9, 0.0, 9_018_990.687_123_366),
        (90.0, 89.9, 138_094.775_860_630_6, 9_018_990.687_123_366),
        (180.0, 89.9, 276_189.551_721_261_3, 9_018_990.687_123_366),
        (-122.4194, 37.7749, -10_602_433.557_909_9, 4_539_202.337_684_206),
        (139.6917, 35.6895, 12_305_263.289_015_248, 4_302_129.440_933_382),
    ];
    for &(lon_deg, lat_deg, exp_x, exp_y) in proj_refs {
        let (x, y) = moll.forward(lon_deg.to_radians(), lat_deg.to_radians());
        assert!(
            (x - exp_x).abs() < 1e-4 && (y - exp_y).abs() < 1e-4,
            "forward({lon_deg}, {lat_deg}): got ({x}, {y}), expected ({exp_x}, {exp_y})"
        );
        let (rlon, rlat) = moll.inverse(x, y);
        assert!(
            (rlon.to_degrees() - lon_deg).abs() < 1e-7
                && (rlat.to_degrees() - lat_deg).abs() < 1e-7,
            "round-trip({lon_deg}, {lat_deg}): got ({}, {})",
            rlon.to_degrees(),
            rlat.to_degrees()
        );
    }

    // Exact poles: lat = ±90° -> x = 0, y = ±sqrt(2)*R; inverse recovers (lon0, ±90°).
    let y_pole = Ellipsoid::WGS84.a * std::f64::consts::SQRT_2;
    for &(lon_deg, lat_deg, sign) in &[
        (0.0_f64, 90.0_f64, 1.0_f64),
        (90.0, 90.0, 1.0),
        (0.0, -90.0, -1.0),
        (-135.0, -90.0, -1.0),
    ] {
        let (x, y) = moll.forward(lon_deg.to_radians(), lat_deg.to_radians());
        assert!(x.abs() < 1e-9, "pole x should be 0, got {x}");
        assert!((y - sign * y_pole).abs() < 1e-6, "pole y mismatch: {y}");
        let (rlon, rlat) = moll.inverse(x, y);
        assert!(rlon.abs() < 1e-12);
        assert!((rlat.to_degrees() - lat_deg).abs() < 1e-12);
    }

    // Non-zero central meridian, false easting/northing, and non-metre unit (ft).
    let shifted = Mollweide::new(Ellipsoid::WGS84, 15.0, 500_000.0, -200_000.0);
    let (sx, sy) = shifted.forward(30.0_f64.to_radians(), 45.0_f64.to_radians());
    assert!((sx - 1_711_553.725_436_244).abs() < 1e-4);
    assert!((sy - 5_140_244.911_544_235).abs() < 1e-4);
    let (slon, slat) = shifted.inverse(sx, sy);
    assert!((slon.to_degrees() - 30.0).abs() < 1e-9);
    assert!((slat.to_degrees() - 45.0).abs() < 1e-9);

    let mut in_feet = Mollweide::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0);
    in_feet.unit = 0.3048;
    let (fx, fy) = in_feet.forward(30.0_f64.to_radians(), 45.0_f64.to_radians());
    assert!((fx - 7_949_827.594_726_009).abs() < 1e-3);
    assert!((fy - 17_520_488.554_935_154).abs() < 1e-3);
    let (flon, flat) = in_feet.inverse(fx, fy);
    assert!((flon.to_degrees() - 30.0).abs() < 1e-9);
    assert!((flat.to_degrees() - 45.0).abs() < 1e-9);

    // Out-of-ellipse and non-finite coordinates return (NaN, NaN).
    let x_eq_max = 2.0 * std::f64::consts::SQRT_2 * Ellipsoid::WGS84.a;
    for &(bx, by) in &[
        (0.0, y_pole + 100.0),
        (0.0, -y_pole - 100.0),
        (x_eq_max + 100.0, 0.0),
        (-x_eq_max - 100.0, 0.0),
        (15_000_000.0, 6_000_000.0),
        (1_000.0, y_pole),
        (f64::NAN, 0.0),
        (0.0, f64::INFINITY),
    ] {
        let (lo, la) = moll.inverse(bx, by);
        assert!(
            lo.is_nan() && la.is_nan(),
            "expected NaN outside Mollweide ellipse for ({bx}, {by}), got ({lo}, {la})"
        );
    }
    let (nx, ny) = moll.forward(f64::NAN, 0.0);
    assert!(nx.is_nan() && ny.is_nan());

    // |lat| > 90° must be rejected as (NaN, NaN) rather than clamped to a pole.
    for &bad_lat in &[91.0_f64, -90.5_f64] {
        let (bx, by) = moll.forward(0.0, bad_lat.to_radians());
        assert!(
            bx.is_nan() && by.is_nan(),
            "expected NaN for lat={bad_lat}°, got ({bx}, {by})"
        );
    }

    // Near-pole precision: (180°, 89.9999999°) must preserve ~27.62 m easting.
    let (px, py) = moll.forward(180.0_f64.to_radians(), 89.999_999_9_f64.to_radians());
    assert!(
        (px - 27.6199).abs() < 0.05 && py.is_finite() && py < y_pole,
        "near-pole (180°, 89.9999999°) lost precision: ({px}, {py})"
    );
}
