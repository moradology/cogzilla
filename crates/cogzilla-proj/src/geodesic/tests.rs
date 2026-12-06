use super::*;

/// Distance tolerance for GeographicLib WGS84 oracle fixtures: 0.1 mm (`1e-4` m).
/// Karney's 6th-order series achieves ~15 nm accuracy; 0.1 mm leaves generous margin for
/// 6-decimal-place reference fixtures while catching any algorithmic regression.
const DIST_TOL_M: f64 = 1e-4;
/// Angular tolerance for GeographicLib WGS84 oracle fixtures where the azimuth is uniquely
/// defined: `1e-7°` (~1.1 cm across Earth's circumference).
const AZI_TOL_DEG: f64 = 1e-7;
/// Direct-from-inverse round-trip surface error tolerance: 0.1 mm (`1e-4` m).
const ROUNDTRIP_TOL_M: f64 = 1e-4;

/// Shortest signed angular difference in `(-180°, +180°]` for comparing azimuths across `±180°`.
fn azi_diff_deg(actual: f64, expected: f64) -> f64 {
    ang_diff(expected, actual).abs()
}

#[test]
fn identical_and_cardinal_distances_match_wgs84() {
    let z = geodesic_inverse(-122.0, 47.0, -122.0, 47.0);
    assert_eq!(z.distance_m, 0.0);

    // 1 degree along equator on WGS84 = pi/180 * a = 111_319.490793 m
    let eq = geodesic_inverse(0.0, 0.0, 1.0, 0.0);
    assert!(
        (eq.distance_m - 111_319.490_793).abs() < DIST_TOL_M,
        "eq={}",
        eq.distance_m
    );
    assert!(azi_diff_deg(eq.azi1_deg, 90.0) < AZI_TOL_DEG);
    assert!(azi_diff_deg(eq.azi2_deg, 90.0) < AZI_TOL_DEG);

    // 1 degree along meridian 44.5 -> 45.5 N = 111_131.777653 m
    let mer = geodesic_inverse(0.0, 44.5, 0.0, 45.5);
    assert!(
        (mer.distance_m - 111_131.777_653).abs() < DIST_TOL_M,
        "mer={}",
        mer.distance_m
    );
    assert!(azi_diff_deg(mer.azi1_deg, 0.0) < AZI_TOL_DEG);
    assert!(azi_diff_deg(mer.azi2_deg, 0.0) < AZI_TOL_DEG);
}

#[test]
fn inverse_direct_roundtrip_and_great_circle_bow_over_2700km() {
    // Seattle -> Chicago (~2,796 km): geodesic midpoint bows meaningfully north of linear lat!
    let (lon1, lat1) = (-122.3321, 47.6062);
    let (lon2, lat2) = (-87.6298, 41.8781);
    let inv = geodesic_inverse(lon1, lat1, lon2, lat2);
    assert!(inv.distance_m > 2_700_000.0 && inv.distance_m < 2_900_000.0);

    let end = geodesic_direct(lon1, lat1, inv.azi1_deg, inv.distance_m);
    assert!((end.lon_deg - lon2).abs() < 1e-7);
    assert!((end.lat_deg - lat2).abs() < 1e-7);

    let mid = geodesic_direct(lon1, lat1, inv.azi1_deg, inv.distance_m * 0.5);
    let linear_mid_lat = 0.5 * (lat1 + lat2);
    assert!(
        mid.lat_deg > linear_mid_lat + 1.2,
        "expected geodesic midpoint ({}) to bow well north of linear midpoint ({linear_mid_lat})",
        mid.lat_deg
    );
}

#[test]
fn antimeridian_crossing_takes_short_2deg_arc_and_antipodes_converge() {
    let cross = geodesic_inverse(179.0, 20.0, -179.0, 20.0);
    // 2 degrees at 20N is ~209 km, NOT 358 degrees (~37,000 km)
    assert!(
        cross.distance_m > 200_000.0 && cross.distance_m < 220_000.0,
        "dist={}",
        cross.distance_m
    );
    let mid = geodesic_direct(179.0, 20.0, cross.azi1_deg, cross.distance_m * 0.5);
    assert!(
        mid.lon_deg.abs() > 179.5,
        "mid lon should cross 180, got {}",
        mid.lon_deg
    );

    // Issue #1237 nearly antipodal pair: (-120, 35) -> (59.999, -35)
    let anti = geodesic_inverse(-120.0, 35.0, 59.999, -35.0);
    assert!(
        (anti.distance_m - 20_003_931.366_321).abs() < DIST_TOL_M,
        "dist={}",
        anti.distance_m
    );
    assert!(
        azi_diff_deg(anti.azi1_deg, 0.115_867_754) < AZI_TOL_DEG,
        "azi1={}",
        anti.azi1_deg
    );
    assert!(
        azi_diff_deg(anti.azi2_deg, 179.884_132_246) < AZI_TOL_DEG,
        "azi2={}",
        anti.azi2_deg
    );

    // Direct solve from reported distance and forward azimuth must arrive at (59.999, -35.0)
    // within sub-millimetre surface tolerance.
    let arrived = geodesic_direct(-120.0, 35.0, anti.azi1_deg, anti.distance_m);
    let err_m = geodesic_inverse(arrived.lon_deg, arrived.lat_deg, 59.999, -35.0).distance_m;
    assert!(
        err_m < ROUNDTRIP_TOL_M,
        "roundtrip surface error {err_m} m at ({}, {})",
        arrived.lon_deg,
        arrived.lat_deg
    );
    assert!(
        azi_diff_deg(arrived.azi2_deg, anti.azi2_deg) < AZI_TOL_DEG,
        "arrived azi2={} vs inverse azi2={}",
        arrived.azi2_deg,
        anti.azi2_deg
    );
}

/// Oracle regression table verified against GeographicLib (`geographiclib` Python package,
/// <https://geographiclib.sourceforge.io/html/python/code.html>).
///
/// To regenerate these reference values (note GeographicLib takes `(lat, lon)` whereas
/// `geodesic_inverse` takes `(lon, lat)`):
/// ```bash
/// uv run --with geographiclib python3 -c '
/// from geographiclib.geodesic import Geodesic
/// for lon1, lat1, lon2, lat2 in [
///     (-120.0, 35.0, 59.999, -35.0),
///     (-120.0, 35.0, 60.0, -35.0),
///     (0.0, 0.0, 180.0, 0.0),
///     (0.0, 0.0, 179.0, 0.0),
///     (0.0, 0.0, 179.5, 0.0),
///     (0.0, 0.0, 179.9, 0.0),
///     (-120.0, 35.0, 59.8, -34.9),
///     (0.0, 30.0, 179.7, -30.0),
///     (0.0, 90.0, 45.0, 30.0),
///     (45.0, 30.0, 0.0, 90.0),
///     (0.0, -90.0, 0.0, 90.0),
///     (120.0, 90.0, -60.0, -90.0),
///     (-122.0, 47.0, -122.0, 47.0),
///     (0.0, 90.0, 120.0, 90.0),
///     (179.0, 20.0, -179.0, 20.0),
///     (-179.0, -20.0, 179.0, -20.0),
///     (-122.3321, 47.6062, -87.6298, 41.8781),
///     (10.0, 50.0, 10.00001, 50.00001),
///     (-100.0, 40.0, 50.0, 40.0),
/// ]:
///     r = Geodesic.WGS84.Inverse(lat1, lon1, lat2, lon2)
///     print((lon1, lat1, lon2, lat2, round(r["s12"], 6), round(r["azi1"], 9), round(r["azi2"], 9)))
/// '
/// ```
///
/// Tolerances:
/// - Distance: `DIST_TOL_M = 1e-4` m (0.1 mm).
/// - Azimuths (`Some((azi1, azi2))` only when the shortest geodesic azimuth is uniquely
///   defined): `AZI_TOL_DEG = 1e-7°`. Non-unique cases (exact antipodes, pole-to-pole,
///   coincident points, and equatorial near-antipodal arcs that are north/south symmetric)
///   pass `None` for azimuth comparison and are still verified via direct round-trip.
#[test]
fn geographiclib_wgs84_oracle_fixtures() {
    struct OracleCase {
        name: &'static str,
        lon1: f64,
        lat1: f64,
        lon2: f64,
        lat2: f64,
        dist_m: f64,
        /// `Some((azi1_deg, azi2_deg))` when azimuth is uniquely defined, `None` when
        /// degenerate or north/south symmetric.
        unique_azi: Option<(f64, f64)>,
    }

    let cases = [
        OracleCase {
            name: "issue_1237_near_antipodal",
            lon1: -120.0,
            lat1: 35.0,
            lon2: 59.999,
            lat2: -35.0,
            dist_m: 20_003_931.366_321,
            unique_azi: Some((0.115_867_754, 179.884_132_246)),
        },
        OracleCase {
            name: "exact_antipodal_midlat",
            lon1: -120.0,
            lat1: 35.0,
            lon2: 60.0,
            lat2: -35.0,
            dist_m: 20_003_931.458_625,
            unique_azi: None,
        },
        OracleCase {
            name: "exact_antipodal_equator",
            lon1: 0.0,
            lat1: 0.0,
            lon2: 180.0,
            lat2: 0.0,
            dist_m: 20_003_931.458_625,
            unique_azi: None,
        },
        OracleCase {
            name: "near_antipodal_equator_179_0",
            lon1: 0.0,
            lat1: 0.0,
            lon2: 179.0,
            lat2: 0.0,
            dist_m: 19_926_188.851_996,
            unique_azi: Some((90.0, 90.0)),
        },
        OracleCase {
            name: "near_antipodal_equator_179_5",
            lon1: 0.0,
            lat1: 0.0,
            lon2: 179.5,
            lat2: 0.0,
            dist_m: 19_980_861.908_891,
            unique_azi: None, // symmetric north/south arc
        },
        OracleCase {
            name: "near_antipodal_equator_179_9",
            lon1: 0.0,
            lat1: 0.0,
            lon2: 179.9,
            lat2: 0.0,
            dist_m: 20_003_008.421_509,
            unique_azi: None, // symmetric north/south arc
        },
        OracleCase {
            name: "near_antipodal_asym",
            lon1: -120.0,
            lat1: 35.0,
            lon2: 59.8,
            lat2: -34.9,
            dist_m: 19_989_888.934_073,
            unique_azi: Some((18.734_934_200, 161.288_647_227)),
        },
        OracleCase {
            name: "near_antipodal_astroid_edge",
            lon1: 0.0,
            lat1: 30.0,
            lon2: 179.7,
            lat2: -30.0,
            dist_m: 19_995_624.889_961,
            unique_azi: Some((35.021_117_804, 144.978_882_196)),
        },
        OracleCase {
            name: "north_pole_to_midlat",
            lon1: 0.0,
            lat1: 90.0,
            lon2: 45.0,
            lat2: 30.0,
            dist_m: 6_681_852.331_372,
            unique_azi: Some((135.0, 180.0)),
        },
        OracleCase {
            name: "midlat_to_north_pole",
            lon1: 45.0,
            lat1: 30.0,
            lon2: 0.0,
            lat2: 90.0,
            dist_m: 6_681_852.331_372,
            unique_azi: Some((0.0, -45.0)),
        },
        OracleCase {
            name: "south_pole_to_north_pole",
            lon1: 0.0,
            lat1: -90.0,
            lon2: 0.0,
            lat2: 90.0,
            dist_m: 20_003_931.458_625,
            unique_azi: None,
        },
        OracleCase {
            name: "north_pole_to_south_pole",
            lon1: 120.0,
            lat1: 90.0,
            lon2: -60.0,
            lat2: -90.0,
            dist_m: 20_003_931.458_625,
            unique_azi: None,
        },
        OracleCase {
            name: "coincident_midlat",
            lon1: -122.0,
            lat1: 47.0,
            lon2: -122.0,
            lat2: 47.0,
            dist_m: 0.0,
            unique_azi: None,
        },
        OracleCase {
            name: "coincident_pole",
            lon1: 0.0,
            lat1: 90.0,
            lon2: 120.0,
            lat2: 90.0,
            dist_m: 0.0,
            unique_azi: None,
        },
        OracleCase {
            name: "antimeridian_short",
            lon1: 179.0,
            lat1: 20.0,
            lon2: -179.0,
            lat2: 20.0,
            dist_m: 209_292.929_508,
            unique_azi: Some((89.657_949_005, 90.342_050_995)),
        },
        OracleCase {
            name: "antimeridian_reverse",
            lon1: -179.0,
            lat1: -20.0,
            lon2: 179.0,
            lat2: -20.0,
            dist_m: 209_292.929_508,
            unique_azi: Some((-90.342_050_995, -89.657_949_005)),
        },
        OracleCase {
            name: "seattle_chicago",
            lon1: -122.3321,
            lat1: 47.6062,
            lon2: -87.6298,
            lat2: 41.8781,
            dist_m: 2_796_121.407_922,
            unique_azi: Some((90.226_922_765, 115.066_095_350)),
        },
        OracleCase {
            name: "short_1m",
            lon1: 10.0,
            lat1: 50.0,
            lon2: 10.000_01,
            lat2: 50.000_01,
            dist_m: 1.323_336,
            unique_azi: Some((32.804_911_454, 32.804_919_114)),
        },
        OracleCase {
            name: "same_lat_long_arc",
            lon1: -100.0,
            lat1: 40.0,
            lon2: 50.0,
            lat2: 40.0,
            dist_m: 10_638_665.626_894,
            unique_azi: Some((22.602_052_929, 157.397_947_071)),
        },
    ];

    for c in cases {
        let inv = geodesic_inverse(c.lon1, c.lat1, c.lon2, c.lat2);
        let dist_err = (inv.distance_m - c.dist_m).abs();
        assert!(
            dist_err < DIST_TOL_M,
            "{}: distance_m={} expected={} (err={} m)",
            c.name,
            inv.distance_m,
            c.dist_m,
            dist_err
        );

        if let Some((exp_azi1, exp_azi2)) = c.unique_azi {
            let err1 = azi_diff_deg(inv.azi1_deg, exp_azi1);
            let err2 = azi_diff_deg(inv.azi2_deg, exp_azi2);
            assert!(
                err1 < AZI_TOL_DEG,
                "{}: azi1_deg={} expected={} (err={}°)",
                c.name,
                inv.azi1_deg,
                exp_azi1,
                err1
            );
            assert!(
                err2 < AZI_TOL_DEG,
                "{}: azi2_deg={} expected={} (err={}°)",
                c.name,
                inv.azi2_deg,
                exp_azi2,
                err2
            );
        }

        // Direct round-trip must land at the target endpoint within sub-millimetre tolerance.
        let dir = geodesic_direct(c.lon1, c.lat1, inv.azi1_deg, inv.distance_m);
        let rt_err = geodesic_inverse(dir.lon_deg, dir.lat_deg, c.lon2, c.lat2).distance_m;
        assert!(
            rt_err < ROUNDTRIP_TOL_M,
            "{}: direct roundtrip landed at ({}, {}), {} m from ({}, {})",
            c.name,
            dir.lon_deg,
            dir.lat_deg,
            rt_err,
            c.lon2,
            c.lat2
        );
    }
}

#[test]
fn geodesic_zero_distance_coincident_and_non_finite_direct() {
    // Coincident points across equator, antimeridian wrap (±180°, 360°), and both poles
    for (lon1, lat1, lon2, lat2) in [
        (0.0, 0.0, 0.0, 0.0),
        (180.0, 25.0, -180.0, 25.0),
        (360.0, -15.0, 0.0, -15.0),
        (-45.0, 90.0, 135.0, 90.0),
        (10.0, -90.0, -170.0, -90.0),
    ] {
        let inv = geodesic_inverse(lon1, lat1, lon2, lat2);
        assert_eq!(inv.distance_m, 0.0, "expected 0 m for ({lon1},{lat1})->({lon2},{lat2})");
    }

    // Direct solver with zero, sub-epsilon, and non-finite distances returns start point
    for dist in [0.0, 1e-13, -1e-13, f64::NAN, f64::INFINITY] {
        let dir = geodesic_direct(370.0, 95.0, 42.0, dist);
        assert!((dir.lon_deg - 10.0).abs() < 1e-12);
        assert_eq!(dir.lat_deg, 90.0);
        assert_eq!(dir.azi2_deg, 42.0);
    }

    // unwrap_lon_near keeps longitude within [-180, 180] of reference
    assert!((unwrap_lon_near(-179.0, 179.0) - 181.0).abs() < 1e-12);
    assert!((unwrap_lon_near(179.0, -179.0) - (-181.0)).abs() < 1e-12);
    assert!((unwrap_lon_near(370.0, 5.0) - 10.0).abs() < 1e-12);
}

#[test]
fn geodesic_equatorial_meridional_and_antipodal_symmetry() {
    // Strictly equatorial east and west arcs match WGS84_A * dlon exactly
    for dlon in [10.0_f64, 90.0, 170.0] {
        let east = geodesic_inverse(0.0, 0.0, dlon, 0.0);
        let west = geodesic_inverse(0.0, 0.0, -dlon, 0.0);
        let expected = WGS84_A * dlon.to_radians();
        assert!((east.distance_m - expected).abs() < DIST_TOL_M);
        assert!((west.distance_m - expected).abs() < DIST_TOL_M);
        assert!(azi_diff_deg(east.azi1_deg, 90.0) < AZI_TOL_DEG);
        assert!(azi_diff_deg(west.azi1_deg, -90.0) < AZI_TOL_DEG);

        let dir = geodesic_direct(0.0, 0.0, 90.0, expected);
        assert!(dir.lat_deg.abs() < 1e-12);
        assert!((dir.lon_deg - dlon).abs() < 1e-9);
    }

    // Meridional arcs: north, south, and over-the-pole (lon12 == 180°)
    let north = geodesic_inverse(15.0, -30.0, 15.0, 45.0);
    let south = geodesic_inverse(15.0, 45.0, 15.0, -30.0);
    assert!((north.distance_m - south.distance_m).abs() < DIST_TOL_M);
    assert!(azi_diff_deg(north.azi1_deg, 0.0) < AZI_TOL_DEG);
    assert!(azi_diff_deg(south.azi1_deg, 180.0) < AZI_TOL_DEG);

    let over_pole = geodesic_inverse(10.0, 60.0, -170.0, 60.0);
    let to_pole = geodesic_inverse(10.0, 60.0, 10.0, 90.0);
    assert!((over_pole.distance_m - 2.0 * to_pole.distance_m).abs() < DIST_TOL_M);

    // Exact antipodes across varied latitudes share the half-meridian distance
    let half_meridian = 20_003_931.458_625;
    for (lon, lat) in [(0.0, 0.0), (25.0, 40.0), (-73.5, -52.25)] {
        let anti_lon = if lon > 0.0 { lon - 180.0 } else { lon + 180.0 };
        let inv = geodesic_inverse(lon, lat, anti_lon, -lat);
        assert!(
            (inv.distance_m - half_meridian).abs() < DIST_TOL_M,
            "antipode ({lon},{lat}) dist={}",
            inv.distance_m
        );
        let dir = geodesic_direct(lon, lat, inv.azi1_deg, inv.distance_m);
        let err = geodesic_inverse(dir.lon_deg, dir.lat_deg, anti_lon, -lat).distance_m;
        assert!(err < ROUNDTRIP_TOL_M, "antipode roundtrip err={err}");
    }

    // Inverse distance symmetry across hemispheres
    let fwd = geodesic_inverse(-74.006, 40.7128, 139.6917, 35.6895);
    let rev = geodesic_inverse(139.6917, 35.6895, -74.006, 40.7128);
    assert!((fwd.distance_m - rev.distance_m).abs() < DIST_TOL_M);
}
