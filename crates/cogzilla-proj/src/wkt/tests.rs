use super::*;
use crate::ellipsoid::{Geostationary, Sinusoidal, SweepAxis, TransverseMercator};

fn assert_close(actual: Option<f64>, expected: f64, tol: f64) {
    let v = actual.expect("expected Some(f64)");
    assert!(
        (v - expected).abs() <= tol,
        "expected {expected} ± {tol}, got {v}"
    );
}

// -----------------------------------------------------------------------
// 1. WKT1 GEOGCS: WGS84, NAD83, NAD27 + TOWGS84, non-degree UNIT, PRIMEM
// -----------------------------------------------------------------------

#[test]
fn wkt1_geogcs_wgs84_nad83_nad27_extract_and_validate() {
    let wgs84_wkt = r#"
            GEOGCS["WGS 84",
                DATUM["WGS_1984",
                    SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],
                    AUTHORITY["EPSG","6326"]],
                PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],
                UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],
                AUTHORITY["EPSG","4326"]]
        "#;
    let root = parse_wkt(wgs84_wkt).unwrap();
    assert_eq!(root.top_level_epsg_code(), Some(4326));
    let p = extract_params_from_wkt_node(&root);
    assert_eq!(p.is_geographic, Some(true));
    assert_eq!(p.datum_name.as_deref(), Some("WGS_1984"));
    assert_eq!(p.datum_epsg, Some(6326));
    assert_eq!(p.ellipsoid_name.as_deref(), Some("WGS 84"));
    assert_eq!(p.ellipsoid, Some((6_378_137.0, 298.257_223_563)));
    assert_close(p.prime_meridian_deg, 0.0, 1e-12);
    assert_eq!(p.towgs84_xyz, None);

    let m4326 = CrsModel::from_epsg(4326).unwrap();
    validate_wkt_against_epsg(wgs84_wkt, 4326, &m4326).unwrap();

    // NAD83 (GRS80 ellipsoid, WGS84-like datum)
    let nad83_wkt = r#"
            GEOGCS["NAD83",
                DATUM["North_American_Datum_1983",
                    SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],
                    AUTHORITY["EPSG","6269"]],
                PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],
                UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],
                AUTHORITY["EPSG","4269"]]
        "#;
    let m4269 = CrsModel::from_epsg(4269).unwrap();
    validate_wkt_against_epsg(nad83_wkt, 4269, &m4269).unwrap();

    // NAD27 with TOWGS84 and Clarke 1866 ellipsoid
    let nad27_wkt = r#"
            GEOGCS["NAD27",
                DATUM["North_American_Datum_1927",
                    SPHEROID["Clarke 1866",6378206.4,294.978698213898,AUTHORITY["EPSG","7008"]],
                    TOWGS84[-8,160,176,0,0,0,0],
                    AUTHORITY["EPSG","6267"]],
                PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],
                UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],
                AUTHORITY["EPSG","4267"]]
        "#;
    let nad27_root = parse_wkt(nad27_wkt).unwrap();
    let nad27_p = extract_params_from_wkt_node(&nad27_root);
    assert_eq!(nad27_p.datum_epsg, Some(6267));
    assert_eq!(nad27_p.towgs84_xyz, Some((-8.0, 160.0, 176.0)));
    assert_eq!(nad27_p.ellipsoid, Some((6_378_206.4, 294.978_698_213_898)));

    let m4267 = CrsModel::from_epsg(4267).unwrap();
    validate_wkt_against_epsg(nad27_wkt, 4267, &m4267).unwrap();

    // NAD27 WKT must be rejected when validated against WGS84 (EPSG:4326)
    let err = validate_wkt_against_epsg(nad27_wkt, 4326, &m4326).unwrap_err();
    assert!(err.contains("NAD27") || err.contains("contradicts"), "{err}");
}

#[test]
fn wkt1_geogcs_towgs84_large_shift_rejected_on_wgs84_but_small_shift_accepted() {
    let m4326 = CrsModel::from_epsg(4326).unwrap();

    let large_shift = r#"
            GEOGCS["WGS 84",
                DATUM["WGS_1984",
                    SPHEROID["WGS 84",6378137,298.257223563],
                    TOWGS84[50,0,0,0,0,0,0]],
                PRIMEM["Greenwich",0],
                UNIT["degree",0.0174532925199433]]
        "#;
    let err = validate_wkt_against_epsg(large_shift, 4326, &m4326).unwrap_err();
    assert!(err.contains("TOWGS84"), "{err}");

    let small_shift = r#"
            GEOGCS["WGS 84",
                DATUM["WGS_1984",
                    SPHEROID["WGS 84",6378137,298.257223563],
                    TOWGS84[0.5,-0.2,1.0,0,0,0,0]],
                PRIMEM["Greenwich",0],
                UNIT["degree",0.0174532925199433]]
        "#;
    validate_wkt_against_epsg(small_shift, 4326, &m4326).unwrap();
}

#[test]
fn wkt1_geogcs_non_degree_unit_and_prime_meridian() {
    // Grads: 1 grad = pi / 200 rad = 0.9 deg. Paris PM = 2.5969213 grads ≈ 2.33722917 deg.
    let grad_rad = std::f64::consts::PI / 200.0;
    let paris_grad_wkt = format!(
        r#"
            GEOGCS["NTF (Paris)",
                DATUM["Nouvelle_Triangulation_Francaise_Paris",
                    SPHEROID["Clarke 1880 (IGN)",6378249.2,293.466021293627]],
                PRIMEM["Paris",2.5969213],
                UNIT["grad",{grad_rad}]]
            "#
    );
    let root = parse_wkt(&paris_grad_wkt).unwrap();
    let p = extract_params_from_wkt_node(&root);
    assert_close(p.prime_meridian_deg, 2.596_921_3 * 0.9, 1e-9);

    // Explicit child ANGLEUNIT on PRIMEM overrides the GEOGCS UNIT (radian = 1.0).
    let explicit_pm_unit_wkt = r#"
            GEOGCS["WGS 84",
                DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                PRIMEM["Paris",2.33722917,ANGLEUNIT["degree",0.0174532925199433]],
                UNIT["radian",1.0]]
        "#;
    let root2 = parse_wkt(explicit_pm_unit_wkt).unwrap();
    let p2 = extract_params_from_wkt_node(&root2);
    assert_close(p2.prime_meridian_deg, 2.337_229_17, 1e-6);

    // Non-Greenwich PM rejected on EPSG:4326
    let m4326 = CrsModel::from_epsg(4326).unwrap();
    let err = validate_wkt_against_epsg(explicit_pm_unit_wkt, 4326, &m4326).unwrap_err();
    assert!(err.contains("prime meridian"), "{err}");

    // Non-Greenwich PM allowed on EPSG:2065 (S-JTSK Ferro / Krovak)
    let m2065 = CrsModel::from_epsg(2065).unwrap();
    let krovak_ferro = r#"
            PROJCS["S-JTSK (Ferro) / Krovak",
                GEOGCS["S-JTSK (Ferro)",
                    DATUM["System_Jednotne_Trigonometricke_Site_Katastralni_Ferro",
                        SPHEROID["Bessel 1841",6377397.155,299.1528128]],
                    PRIMEM["Ferro",-17.66666666666667],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Krovak"],
                UNIT["metre",1]]
        "#;
    validate_wkt_against_epsg(krovak_ferro, 2065, &m2065).unwrap();
}

// -----------------------------------------------------------------------
// 2. WKT1 PROJCS: Major projection methods, linear units, authority fallback
// -----------------------------------------------------------------------

#[test]
fn wkt1_projcs_transverse_mercator_utm_and_authority_fallback() {
    let m32632 = CrsModel::from_epsg(32632).unwrap();

    // Explicit full UTM 32N
    let utm32n = r#"
            PROJCS["WGS 84 / UTM zone 32N",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",
                        SPHEROID["WGS 84",6378137,298.257223563],
                        AUTHORITY["EPSG","6326"]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433],
                    AUTHORITY["EPSG","4326"]],
                PROJECTION["Transverse_Mercator"],
                PARAMETER["latitude_of_origin",0],
                PARAMETER["central_meridian",9],
                PARAMETER["scale_factor",0.9996],
                PARAMETER["false_easting",500000],
                PARAMETER["false_northing",0],
                UNIT["metre",1,AUTHORITY["EPSG","9001"]],
                AUTHORITY["EPSG","32632"]]
        "#;
    validate_wkt_against_epsg(utm32n, 32632, &m32632).unwrap();

    // Minimal AUTHORITY-only fallback (no explicit projection/parameters) is accepted
    let minimal = r#"PROJCS["WGS 84 / UTM zone 32N",AUTHORITY["EPSG","32632"]]"#;
    validate_wkt_against_epsg(minimal, 32632, &m32632).unwrap();

    // Contradicting central meridian is rejected even when AUTHORITY says 32632
    let bad_cm = utm32n.replace(
        r#"PARAMETER["central_meridian",9]"#,
        r#"PARAMETER["central_meridian",15]"#,
    );
    let err = validate_wkt_against_epsg(&bad_cm, 32632, &m32632).unwrap_err();
    assert!(err.contains("central meridian"), "{err}");

    // Contradicting scale factor is rejected
    let bad_k0 = utm32n.replace(
        r#"PARAMETER["scale_factor",0.9996]"#,
        r#"PARAMETER["scale_factor",1.0]"#,
    );
    let err = validate_wkt_against_epsg(&bad_k0, 32632, &m32632).unwrap_err();
    assert!(err.contains("scale factor"), "{err}");

    // Contradicting false easting / northing is rejected
    let bad_fe = utm32n.replace(
        r#"PARAMETER["false_easting",500000]"#,
        r#"PARAMETER["false_easting",0]"#,
    );
    let err = validate_wkt_against_epsg(&bad_fe, 32632, &m32632).unwrap_err();
    assert!(err.contains("false easting"), "{err}");

    let bad_fn = utm32n.replace(
        r#"PARAMETER["false_northing",0]"#,
        r#"PARAMETER["false_northing",10000000]"#,
    );
    let err = validate_wkt_against_epsg(&bad_fn, 32632, &m32632).unwrap_err();
    assert!(err.contains("false northing"), "{err}");
}

#[test]
fn wkt1_projcs_web_mercator_and_world_mercator() {
    let m3857 = CrsModel::from_epsg(3857).unwrap();

    // EPSG:3857 allows spherical ellipsoid and both Mercator_1SP / Mercator_Auxiliary_Sphere
    let web_merc_sphere = r#"
            PROJCS["WGS 84 / Pseudo-Mercator",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84 Sphere",6378137,0]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Mercator_Auxiliary_Sphere"],
                PARAMETER["central_meridian",0],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","3857"]]
        "#;
    validate_wkt_against_epsg(web_merc_sphere, 3857, &m3857).unwrap();

    let web_merc_1sp = web_merc_sphere.replace("Mercator_Auxiliary_Sphere", "Mercator_1SP");
    validate_wkt_against_epsg(&web_merc_1sp, 3857, &m3857).unwrap();

    // World Mercator (EPSG:3395) requires ellipsoidal WGS84 and Mercator (NOT Pseudo-Mercator)
    let m3395 = CrsModel::from_epsg(3395).unwrap();
    let world_merc = r#"
            PROJCS["WGS 84 / World Mercator",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Mercator_1SP"],
                PARAMETER["central_meridian",0],
                PARAMETER["scale_factor",1],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","3395"]]
        "#;
    validate_wkt_against_epsg(world_merc, 3395, &m3395).unwrap();

    // Spherical ellipsoid rejected on EPSG:3395
    let err = validate_wkt_against_epsg(web_merc_sphere, 3395, &m3395).unwrap_err();
    assert!(err.contains("ellipsoid"), "{err}");

    // Pseudo-Mercator method rejected on EPSG:3395
    let pseudo_on_3395 =
        world_merc.replace("Mercator_1SP", "Popular Visualisation Pseudo Mercator");
    let err = validate_wkt_against_epsg(&pseudo_on_3395, 3395, &m3395).unwrap_err();
    assert!(err.contains("projection method"), "{err}");
}

#[test]
fn wkt1_projcs_lcc_1sp_and_2sp_and_standard_parallels() {
    // LCC 2SP: EPSG:2154 (RGF93 / Lambert-93: sp1=49, sp2=44, lat0=46.5, lon0=3, fe=700000, fn=6600000)
    let m2154 = CrsModel::from_epsg(2154).unwrap();
    let lcc2sp = r#"
            PROJCS["RGF93 / Lambert-93",
                GEOGCS["RGF93",
                    DATUM["Reseau_Geodesique_Francais_1993",
                        SPHEROID["GRS 1980",6378137,298.257222101]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Lambert_Conformal_Conic_2SP"],
                PARAMETER["standard_parallel_1",49],
                PARAMETER["standard_parallel_2",44],
                PARAMETER["latitude_of_origin",46.5],
                PARAMETER["central_meridian",3],
                PARAMETER["false_easting",700000],
                PARAMETER["false_northing",6600000],
                UNIT["metre",1],
                AUTHORITY["EPSG","2154"]]
        "#;
    validate_wkt_against_epsg(lcc2sp, 2154, &m2154).unwrap();

    // Swapped standard parallel order (44, 49) is also accepted
    let swapped = lcc2sp
        .replace(r#"PARAMETER["standard_parallel_1",49]"#, r#"PARAMETER["standard_parallel_1",44]"#)
        .replace(r#"PARAMETER["standard_parallel_2",44]"#, r#"PARAMETER["standard_parallel_2",49]"#);
    validate_wkt_against_epsg(&swapped, 2154, &m2154).unwrap();

    // Wrong standard parallel is rejected
    let bad_sp = lcc2sp.replace(
        r#"PARAMETER["standard_parallel_2",44]"#,
        r#"PARAMETER["standard_parallel_2",40]"#,
    );
    let err = validate_wkt_against_epsg(&bad_sp, 2154, &m2154).unwrap_err();
    assert!(err.contains("standard parallel"), "{err}");

    // LCC 1SP: EPSG:3448 (JAD2001 / Jamaica Metric Grid)
    let m3448 = CrsModel::from_epsg(3448).unwrap();
    let def3448 = crate::epsg::lookup(3448).unwrap();
    let lcc1sp = format!(
        r#"
            PROJCS["JAD2001 / Jamaica Metric Grid",
                GEOGCS["JAD2001",
                    DATUM["Jamaica_2001",SPHEROID["WGS 84",{},{}]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Lambert_Conformal_Conic_1SP"],
                PARAMETER["latitude_of_origin",{}],
                PARAMETER["central_meridian",{}],
                PARAMETER["scale_factor",{}],
                PARAMETER["false_easting",{}],
                PARAMETER["false_northing",{}],
                UNIT["metre",1],
                AUTHORITY["EPSG","3448"]]
            "#,
        def3448.a, def3448.rf, def3448.p[0], def3448.p[1], def3448.p[2], def3448.p[3], def3448.p[4]
    );
    validate_wkt_against_epsg(&lcc1sp, 3448, &m3448).unwrap();
}

#[test]
fn wkt1_projcs_albers_polar_oblique_laea_eqc_cea_equal_earth_hom_somerc() {
    // Albers Equal Area (EPSG:5070)
    let m5070 = CrsModel::from_epsg(5070).unwrap();
    let albers = r#"
            PROJCS["NAD83 / Conus Albers",
                GEOGCS["NAD83",
                    DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,298.257222101]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Albers_Conic_Equal_Area"],
                PARAMETER["standard_parallel_1",29.5],
                PARAMETER["standard_parallel_2",45.5],
                PARAMETER["latitude_of_center",23],
                PARAMETER["longitude_of_center",-96],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","5070"]]
        "#;
    validate_wkt_against_epsg(albers, 5070, &m5070).unwrap();

    // Polar Stereographic North (EPSG:3413) — accepts lat_ts=70 in latitude_of_origin
    let m3413 = CrsModel::from_epsg(3413).unwrap();
    let polar_n = r#"
            PROJCS["WGS 84 / NSIDC Sea Ice Polar Stereographic North",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Polar_Stereographic"],
                PARAMETER["latitude_of_origin",70],
                PARAMETER["central_meridian",-45],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","3413"]]
        "#;
    validate_wkt_against_epsg(polar_n, 3413, &m3413).unwrap();

    // Wrong hemisphere on Polar Stereographic South (EPSG:3031) is rejected
    let m3031 = CrsModel::from_epsg(3031).unwrap();
    let polar_wrong_hemi = polar_n
        .replace(r#"PARAMETER["central_meridian",-45]"#, r#"PARAMETER["central_meridian",0]"#)
        .replace(r#"PARAMETER["latitude_of_origin",70]"#, r#"PARAMETER["latitude_of_origin",71]"#);
    let err = validate_wkt_against_epsg(&polar_wrong_hemi, 3031, &m3031).unwrap_err();
    assert!(err.contains("hemisphere"), "{err}");

    // Oblique Stereographic (EPSG:28992 Amersfoort / RD New)
    let m28992 = CrsModel::from_epsg(28992).unwrap();
    let rd_new = r#"
            PROJCS["Amersfoort / RD New",
                GEOGCS["Amersfoort",
                    DATUM["Amersfoort",
                        SPHEROID["Bessel 1841",6377397.155,299.1528128],
                        AUTHORITY["EPSG","6289"]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Oblique_Stereographic"],
                PARAMETER["latitude_of_origin",52.1561605555556],
                PARAMETER["central_meridian",5.38763888888889],
                PARAMETER["scale_factor",0.9999079],
                PARAMETER["false_easting",155000],
                PARAMETER["false_northing",463000],
                UNIT["metre",1],
                AUTHORITY["EPSG","28992"]]
        "#;
    validate_wkt_against_epsg(rd_new, 28992, &m28992).unwrap();

    // LAEA (EPSG:3035 ETRS89 / LAEA Europe)
    let m3035 = CrsModel::from_epsg(3035).unwrap();
    let laea = r#"
            PROJCS["ETRS89 / LAEA Europe",
                GEOGCS["ETRS89",
                    DATUM["European_Terrestrial_Reference_System_1989",
                        SPHEROID["GRS 1980",6378137,298.257222101]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Lambert_Azimuthal_Equal_Area"],
                PARAMETER["latitude_of_center",52],
                PARAMETER["longitude_of_center",10],
                PARAMETER["false_easting",4321000],
                PARAMETER["false_northing",3210000],
                UNIT["metre",1],
                AUTHORITY["EPSG","3035"]]
        "#;
    validate_wkt_against_epsg(laea, 3035, &m3035).unwrap();

    // Equirectangular / Plate Carree (EPSG:32662)
    let m32662 = CrsModel::from_epsg(32662).unwrap();
    let eqc = r#"
            PROJCS["WGS 84 / Plate Carree",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Equirectangular"],
                PARAMETER["latitude_of_origin",0],
                PARAMETER["central_meridian",0],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","32662"]]
        "#;
    validate_wkt_against_epsg(eqc, 32662, &m32662).unwrap();

    // Cylindrical Equal Area (EPSG:6933)
    let m6933 = CrsModel::from_epsg(6933).unwrap();
    let cea = r#"
            PROJCS["WGS 84 / NSIDC EASE-Grid 2.0 Global",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Cylindrical_Equal_Area"],
                PARAMETER["central_meridian",0],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","6933"]]
        "#;
    validate_wkt_against_epsg(cea, 6933, &m6933).unwrap();

    // Equal Earth (EPSG:8857)
    let m8857 = CrsModel::from_epsg(8857).unwrap();
    let eqearth = r#"
            PROJCS["WGS 84 / Equal Earth Greenwich",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Equal_Earth"],
                PARAMETER["central_meridian",0],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","8857"]]
        "#;
    validate_wkt_against_epsg(eqearth, 8857, &m8857).unwrap();

    // Hotine Oblique Mercator (EPSG:3375)
    let m3375 = CrsModel::from_epsg(3375).unwrap();
    let def3375 = crate::epsg::lookup(3375).unwrap();
    let hom = format!(
        r#"
            PROJCS["GDM2000 / Peninsula RSO",
                GEOGCS["GDM2000",
                    DATUM["Geodetic_Datum_of_Malaysia_2000",SPHEROID["GRS 1980",{},{}]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Hotine_Oblique_Mercator"],
                PARAMETER["latitude_of_center",{}],
                PARAMETER["longitude_of_center",{}],
                PARAMETER["scale_factor",{}],
                PARAMETER["false_easting",{}],
                PARAMETER["false_northing",{}],
                UNIT["metre",1],
                AUTHORITY["EPSG","3375"]]
            "#,
        def3375.a, def3375.rf, def3375.p[0], def3375.p[1], def3375.p[4], def3375.p[5], def3375.p[6]
    );
    validate_wkt_against_epsg(&hom, 3375, &m3375).unwrap();

    // Swiss Oblique Cylindrical (EPSG:2056)
    let m2056 = CrsModel::from_epsg(2056).unwrap();
    let somerc = r#"
            PROJCS["CH1903+ / LV95",
                GEOGCS["CH1903+",
                    DATUM["CH1903+",SPHEROID["Bessel 1841",6377397.155,299.1528128]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Hotine_Oblique_Mercator_Azimuth_Center"],
                UNIT["metre",1],
                AUTHORITY["EPSG","2056"]]
        "#;
    validate_wkt_against_epsg(somerc, 2056, &m2056).unwrap();

    // Sinusoidal & Geostationary via validate_wkt_against_model
    let sinu_model = CrsModel::Sinusoidal(Sinusoidal::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0));
    let sinu_wkt = r#"
            PROJCS["World Sinusoidal",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Sinusoidal"],
                PARAMETER["central_meridian",0],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1]]
        "#;
    validate_wkt_against_model(sinu_wkt, "CF:sinusoidal", &sinu_model).unwrap();

    let geos_model = CrsModel::Geostationary(Geostationary::new(
        Ellipsoid::WGS84,
        -75.0,
        35_786_023.0,
        SweepAxis::X,
        0.0,
        0.0,
    ));
    let geos_wkt = r#"
            PROJCS["GOES-East Geostationary",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Geostationary_Satellite"],
                UNIT["metre",1]]
        "#;
    validate_wkt_against_model(geos_wkt, "CF:geostationary", &geos_model).unwrap();
}

#[test]
fn wkt1_projcs_linear_units_metre_us_ft_intl_ft_and_km() {
    // US Survey Foot: EPSG:2229 (NAD83 / California zone 5 ftUS)
    let m2229 = CrsModel::from_epsg(2229).unwrap();
    let def2229 = crate::epsg::lookup(2229).unwrap();
    let us_ft = unit_metres(def2229.unit);
    assert!((us_ft - 0.304_800_609_601_219_2).abs() < 1e-12);
    let wkt_us_ft = format!(
        r#"
            PROJCS["NAD83 / California zone 5 (ftUS)",
                GEOGCS["NAD83",
                    DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",{},{}]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Lambert_Conformal_Conic_2SP"],
                PARAMETER["standard_parallel_1",{}],
                PARAMETER["standard_parallel_2",{}],
                PARAMETER["latitude_of_origin",{}],
                PARAMETER["central_meridian",{}],
                PARAMETER["false_easting",{}],
                PARAMETER["false_northing",{}],
                UNIT["US survey foot",0.3048006096012192,AUTHORITY["EPSG","9003"]],
                AUTHORITY["EPSG","2229"]]
            "#,
        def2229.a,
        def2229.rf,
        def2229.p[0],
        def2229.p[1],
        def2229.p[2],
        def2229.p[3],
        def2229.p[4],
        def2229.p[5]
    );
    validate_wkt_against_epsg(&wkt_us_ft, 2229, &m2229).unwrap();

    // Substituting international foot (0.3048) fails because 0.3048 differs by ~2e-6 > 1e-6
    let wrong_ft = wkt_us_ft.replace("0.3048006096012192", "0.3048");
    let err = validate_wkt_against_epsg(&wrong_ft, 2229, &m2229).unwrap_err();
    assert!(err.contains("linear unit"), "{err}");

    // International Foot: EPSG:2992 (NAD83 / Oregon GIC Lambert ft)
    let m2992 = CrsModel::from_epsg(2992).unwrap();
    let def2992 = crate::epsg::lookup(2992).unwrap();
    let wkt_intl_ft = format!(
        r#"
            PROJCS["NAD83 / Oregon GIC Lambert (ft)",
                GEOGCS["NAD83",
                    DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",{},{}]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Lambert_Conformal_Conic_2SP"],
                PARAMETER["standard_parallel_1",{}],
                PARAMETER["standard_parallel_2",{}],
                PARAMETER["latitude_of_origin",{}],
                PARAMETER["central_meridian",{}],
                PARAMETER["false_easting",{}],
                PARAMETER["false_northing",{}],
                UNIT["foot",0.3048,AUTHORITY["EPSG","9002"]],
                AUTHORITY["EPSG","2992"]]
            "#,
        def2992.a,
        def2992.rf,
        def2992.p[0],
        def2992.p[1],
        def2992.p[2],
        def2992.p[3],
        def2992.p[4],
        def2992.p[5]
    );
    validate_wkt_against_epsg(&wkt_intl_ft, 2992, &m2992).unwrap();

    // Kilometres (1000.0 m) on a custom TM model
    let mut tm_km = TransverseMercator::new(Ellipsoid::WGS84, 9.0, 0.0, 0.9996, 500.0, 0.0);
    tm_km.unit = 1000.0;
    let model_km = CrsModel::TransverseMercator(tm_km);
    let wkt_km = r#"
            PROJCS["UTM 32N km",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Transverse_Mercator"],
                PARAMETER["central_meridian",9],
                PARAMETER["scale_factor",0.9996],
                PARAMETER["false_easting",500],
                PARAMETER["false_northing",0],
                UNIT["kilometre",1000]]
        "#;
    let root_km = parse_wkt(wkt_km).unwrap();
    let p_km = extract_params_from_wkt_node(&root_km);
    assert_close(p_km.linear_unit_m, 1000.0, 1e-9);
    assert_close(p_km.false_easting_m, 500_000.0, 1e-6);
    validate_wkt_against_model(wkt_km, "custom:tm_km", &model_km).unwrap();
}

// -----------------------------------------------------------------------
// 3. WKT2: PROJCRS, GEOGCRS, BOUNDCRS, ID, PARAMETER, LENGTHUNIT, ANGLEUNIT
// -----------------------------------------------------------------------

#[test]
fn wkt2_geogcrs_projcrs_and_boundcrs() {
    // WKT2 GEOGCRS with ENSEMBLE, ELLIPSOID + LENGTHUNIT[kilometre], ANGLEUNIT, ID
    let geogcrs = r#"
            GEOGCRS["WGS 84",
                ENSEMBLE["World Geodetic System 1984 ensemble",
                    ELLIPSOID["WGS 84",6378.137,298.257223563,LENGTHUNIT["kilometre",1000]],
                    ID["EPSG",6326]],
                PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],
                CS[ellipsoidal,2],
                AXIS["geodetic latitude (Lat)",north,ORDER[1],ANGLEUNIT["degree",0.0174532925199433]],
                AXIS["geodetic longitude (Lon)",east,ORDER[2],ANGLEUNIT["degree",0.0174532925199433]],
                ID["EPSG",4326]]
        "#;
    let root = parse_wkt(geogcrs).unwrap();
    assert_eq!(root.top_level_epsg_code(), Some(4326));
    let p = extract_params_from_wkt_node(&root);
    assert_eq!(p.is_geographic, Some(true));
    assert_eq!(p.datum_epsg, Some(6326));
    assert_close(p.ellipsoid.map(|e| e.0), 6_378_137.0, 1e-6);
    assert_close(p.ellipsoid.map(|e| e.1), 298.257_223_563, 1e-9);
    validate_wkt_against_epsg(geogcrs, 4326, &CrsModel::from_epsg(4326).unwrap()).unwrap();

    // WKT2 PROJCRS with BASEGEOGCRS, CONVERSION + METHOD + PARAMETER (with explicit units),
    // and LENGTHUNIT nested inside AXIS (no direct LENGTHUNIT child on PROJCRS)
    let projcrs = r#"
            PROJCRS["WGS 84 / UTM zone 32N",
                BASEGEOGCRS["WGS 84",
                    DATUM["World Geodetic System 1984",
                        ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],
                    PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],
                    ID["EPSG",4326]],
                CONVERSION["UTM zone 32N",
                    METHOD["Transverse Mercator",ID["EPSG",9807]],
                    PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],
                    PARAMETER["Longitude of natural origin",9,ANGLEUNIT["degree",0.0174532925199433]],
                    PARAMETER["Scale factor at natural origin",0.9996,SCALEUNIT["unity",1]],
                    PARAMETER["False easting",500,LENGTHUNIT["kilometre",1000]],
                    PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],
                CS[Cartesian,2],
                AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],
                AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]],
                USAGE[SCOPE["Navigation and medium accuracy spatial referencing."],
                    AREA["Between 6°E and 12°E, northern hemisphere."],
                    BBOX[0,6,84,12]],
                ID["EPSG",32632]]
        "#;
    let proot = parse_wkt(projcrs).unwrap();
    assert_eq!(proot.top_level_epsg_code(), Some(32632));
    let pp = extract_params_from_wkt_node(&proot);
    assert_eq!(pp.is_geographic, Some(false));
    assert_eq!(pp.base_geog_epsg, Some(4326));
    assert_eq!(pp.projection_method.as_deref(), Some("Transverse Mercator"));
    assert_close(pp.lon0_deg, 9.0, 1e-9);
    assert_close(pp.lat0_deg, 0.0, 1e-9);
    assert_close(pp.k0, 0.9996, 1e-12);
    assert_close(pp.false_easting_m, 500_000.0, 1e-6);
    assert_close(pp.false_northing_m, 0.0, 1e-6);
    assert_close(pp.linear_unit_m, 1.0, 1e-12);
    validate_wkt_against_epsg(projcrs, 32632, &CrsModel::from_epsg(32632).unwrap()).unwrap();

    // WKT2 BOUNDCRS parses cleanly and does not trigger false validation errors
    let boundcrs = r#"
            BOUNDCRS[
                SOURCECRS[
                    GEOGCRS["NAD27",
                        DATUM["North American Datum 1927",
                            ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]],
                        CS[ellipsoidal,2],
                        AXIS["latitude",north,ORDER[1],ANGLEUNIT["degree",0.0174532925199433]],
                        AXIS["longitude",east,ORDER[2],ANGLEUNIT["degree",0.0174532925199433]],
                        ID["EPSG",4267]]],
                TARGETCRS[
                    GEOGCRS["WGS 84",
                        DATUM["World Geodetic System 1984",
                            ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],
                        CS[ellipsoidal,2],
                        AXIS["latitude",north,ORDER[1],ANGLEUNIT["degree",0.0174532925199433]],
                        AXIS["longitude",east,ORDER[2],ANGLEUNIT["degree",0.0174532925199433]],
                        ID["EPSG",4326]]],
                ABRIDGEDTRANSFORMATION["NAD27 to WGS 84",
                    METHOD["Geocentric translations (geog2D domain)",ID["EPSG",9603]],
                    PARAMETER["X-axis translation",-8,LENGTHUNIT["metre",1]],
                    PARAMETER["Y-axis translation",160,LENGTHUNIT["metre",1]],
                    PARAMETER["Z-axis translation",176,LENGTHUNIT["metre",1]]]]
        "#;
    let broot = parse_wkt(boundcrs).unwrap();
    assert_eq!(broot.keyword, "BOUNDCRS");
    assert_eq!(
        extract_params_from_wkt_node(&broot),
        DeclaredCrsParams::default()
    );
    validate_wkt_against_epsg(boundcrs, 4267, &CrsModel::from_epsg(4267).unwrap()).unwrap();
}

#[test]
fn wkt2_utm_scale_in_parts_per_million() {
    let wkt = r#"PROJCRS["WGS 84 / UTM zone 31N",BASEGEOGCRS["WGS 84",ID["EPSG",4326]],
            CONVERSION["UTM zone 31N",METHOD["Transverse Mercator"],
            PARAMETER["Scale factor at natural origin",999600,SCALEUNIT["parts per million",1E-6]]],
            CS[Cartesian,2],LENGTHUNIT["metre",1],ID["EPSG",32631]]"#;
    let (utm, code) = CrsModel::from_wkt(wkt).unwrap();
    assert_eq!(code, 32631);
    let (x, y) = utm.from_lonlat_deg(3.0, 45.0);
    assert!((x - 500_000.0).abs() < 0.001 && (y - 4_982_950.400).abs() < 0.001);
    assert!(CrsModel::from_wkt(&wkt.replace("1E-6", "1E-5")).is_err());
}

#[test]
fn wkt2_angleunit_override_on_conversion_parameter() {
    // 10 grads = 9 degrees
    let grad_rad = std::f64::consts::PI / 200.0;
    let wkt = format!(
        r#"
            PROJECTEDCRS["UTM 32N grad param",
                BASEGEOGCRS["WGS 84",ID["EPSG",4326]],
                CONVERSION["UTM 32N",
                    METHOD["Transverse Mercator"],
                    PARAMETER["Longitude of natural origin",10,ANGLEUNIT["grad",{grad_rad}]]],
                CS[Cartesian,2,LENGTHUNIT["metre",1]]]
            "#
    );
    let root = parse_wkt(&wkt).unwrap();
    let p = extract_params_from_wkt_node(&root);
    assert_close(p.lon0_deg, 9.0, 1e-9);
    assert_close(p.linear_unit_m, 1.0, 1e-12);
    validate_wkt_against_epsg(&wkt, 32632, &CrsModel::from_epsg(32632).unwrap()).unwrap();
}

// -----------------------------------------------------------------------
// 4. Edge cases, malformed inputs, case-insensitivity, extra nodes, NaN
// -----------------------------------------------------------------------

#[test]
fn parse_wkt_rejects_empty_whitespace_unbalanced_and_malformed_inputs() {
    for bad in [
        "",
        "   \t\r\n  ",
        "GEOGCS",
        "GEOGCS[",
        r#"GEOGCS["WGS 84""#,
        r#"GEOGCS["WGS 84"]]"#,
        r#"GEOGCS["WGS 84")"#,
        r#"GEOGCS("WGS 84"]"#,
        r#"GEOGCS["unterminated]"#,
        r#"GEOGCS["unterminated escape\"#,
        r#"GEOGCS["WGS 84",]"#,
        r#"GEOGCS["A" "B"]"#,
        r#"GEOGCS["WGS 84"] trailing"#,
        r#"GEOGCS["A"] GEOGCS["B"]"#,
        r#"PROJCS["X", GEOGCS["Y"]"#,
        r#"UNKNOWN_CRS["X"]"#,
        r#"UNIT["metre",1]"#,
        r#"DATUM["WGS_1984"]"#,
        r#"GEOGCS[12.3[4]]"#,
        r#"GEOGCS[foo"bar"]"#,
    ] {
        assert!(
            parse_wkt(bad).is_err(),
            "expected parse_wkt to reject malformed input: {bad:?}"
        );
    }

    // Excessive nesting (> MAX_WKT_DEPTH) is rejected cleanly without overflowing the stack
    let mut deep = String::new();
    for _ in 0..=MAX_WKT_DEPTH + 2 {
        deep.push_str("PROJCS[");
    }
    deep.push_str("\"x\"");
    for _ in 0..=MAX_WKT_DEPTH + 2 {
        deep.push(']');
    }
    assert!(parse_wkt(&deep).is_err());
}

#[test]
fn parse_wkt_handles_case_insensitivity_parens_escapes_and_extra_nodes() {
    // Mixed-case keywords, legacy parentheses syntax, escaped quotes ("" and \"),
    // non-ASCII UTF-8 text, and extra WKT2 REMARK / EXTENSION nodes.
    let wkt = r#"
            projcs ( "WGS 84 ""UTM"" \"32N\" — Zürich" ,
                geogcs ( "WGS 84",
                    datum ( "WGS_1984",
                        spheroid ( "WGS 84", 6378137, 298.257223563 ),
                        authority ( "epsg", "6326" ) ),
                    primem ( "Greenwich", 0 ),
                    unit ( "degree", 0.0174532925199433 ) ),
                projection ( "transverse_mercator" ),
                parameter ( "CENTRAL_MERIDIAN", 9 ),
                parameter ( "Scale_Factor", 0.9996 ),
                parameter ( "False_Easting", 500000 ),
                parameter ( "False_Northing", 0 ),
                unit ( "metre", 1 ),
                remark ( "nested comment / metadata note" ),
                extension ( "custom_tag", 42, nested_extra ( "ignored" ) ),
                id ( "epsg", 32632 ) )
        "#;
    let root = parse_wkt(wkt).unwrap();
    assert_eq!(root.top_level_epsg_code(), Some(32632));
    assert_eq!(root.first_str(), Some("WGS 84 \"UTM\" \"32N\" — Zürich"));
    let p = extract_params_from_wkt_node(&root);
    assert_eq!(p.is_geographic, Some(false));
    assert_close(p.lon0_deg, 9.0, 1e-12);
    assert_close(p.k0, 0.9996, 1e-12);
    assert_close(p.false_easting_m, 500_000.0, 1e-9);
    assert_close(p.linear_unit_m, 1.0, 1e-12);
    validate_wkt_against_epsg(wkt, 32632, &CrsModel::from_epsg(32632).unwrap()).unwrap();

    // Empty argument list is syntactically valid for a recognized root keyword
    let empty_args = parse_wkt("GEOGCS[]").unwrap();
    assert_eq!(empty_args.first_str(), None);
    assert_eq!(empty_args.top_level_epsg_code(), None);
}

#[test]
fn non_numeric_and_non_finite_parameter_values_are_ignored() {
    let wkt = r#"
            PROJCS["Weird params",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",
                        SPHEROID["WGS 84",NaN,inf],
                        TOWGS84[NaN,0,0,0,0,0,0]],
                    PRIMEM["Greenwich",not_a_number],
                    UNIT["degree",NaN]],
                PROJECTION["Transverse_Mercator"],
                PARAMETER["central_meridian",NaN],
                PARAMETER["latitude_of_origin",Infinity],
                PARAMETER["scale_factor",-inf],
                PARAMETER["standard_parallel_1","quoted_not_atom"],
                PARAMETER["false_easting",abc],
                PARAMETER["false_northing"],
                PARAMETER[123, 456],
                UNIT["metre",NaN]]
        "#;
    let root = parse_wkt(wkt).unwrap();
    let p = extract_params_from_wkt_node(&root);
    assert_eq!(p.ellipsoid, None);
    assert_eq!(p.towgs84_xyz, None);
    assert_eq!(p.prime_meridian_deg, None);
    assert_eq!(p.lon0_deg, None);
    assert_eq!(p.lat0_deg, None);
    assert_eq!(p.k0, None);
    assert_eq!(p.std_parallel_1_deg, None);
    assert_eq!(p.false_easting_m, None);
    assert_eq!(p.false_northing_m, None);
    assert_eq!(p.linear_unit_m, None);
}

#[test]
fn unknown_projection_method_and_kind_and_datum_mismatches_are_rejected() {
    let m32632 = CrsModel::from_epsg(32632).unwrap();
    let m4326 = CrsModel::from_epsg(4326).unwrap();

    // Unknown projection method fails validation against a known projected EPSG
    let unknown_proj = r#"
            PROJCS["Custom",
                PROJECTION["Van_der_Grinten_I"],
                UNIT["metre",1]]
        "#;
    let err = validate_wkt_against_epsg(unknown_proj, 32632, &m32632).unwrap_err();
    assert!(err.contains("projection method"), "{err}");

    // Geographic WKT against projected EPSG
    let geo_wkt = r#"GEOGCS["WGS 84"]"#;
    let err = validate_wkt_against_epsg(geo_wkt, 32632, &m32632).unwrap_err();
    assert!(err.contains("geographic CRS"), "{err}");

    // Projected WKT against geographic EPSG
    let proj_wkt = r#"PROJCS["WGS 84 / UTM zone 32N"]"#;
    let err = validate_wkt_against_epsg(proj_wkt, 4326, &m4326).unwrap_err();
    assert!(err.contains("projected CRS"), "{err}");

    // Contradicting base geographic CRS EPSG (ED50 4230 on WGS84 UTM 32632)
    let bad_base = r#"
            PROJCS["UTM 32N",
                GEOGCS["ED50",AUTHORITY["EPSG","4230"]],
                PROJECTION["Transverse_Mercator"],
                UNIT["metre",1]]
        "#;
    let err = validate_wkt_against_epsg(bad_base, 32632, &m32632).unwrap_err();
    assert!(err.contains("ED50") || err.contains("4230"), "{err}");

    // Contradicting datum EPSG on a shifted CRS (OSGB36 datum 6277 on NAD27 4267)
    let m4267 = CrsModel::from_epsg(4267).unwrap();
    let params = DeclaredCrsParams {
        is_geographic: Some(true),
        datum_epsg: Some(6277),
        ..DeclaredCrsParams::default()
    };
    let err = validate_crs_params_against_epsg(4267, &m4267, &params).unwrap_err();
    assert!(err.contains("6277") && err.contains("NAD27"), "{err}");
}

#[test]
fn top_level_epsg_code_filters_inner_components_and_picks_last_valid_epsg() {
    // Inner-only component codes (6326, 7030, 8901, 9001, 9002, 9003, 9102, 9122) are ignored
    // by top_level_epsg_code, while epsg_code returns them.
    for inner in [6326_u16, 7030, 8901, 9001, 9002, 9003, 9102, 9122] {
        let wkt = format!(r#"GEOGCS["X",AUTHORITY["EPSG","{inner}"]]"#);
        let node = parse_wkt(&wkt).unwrap();
        assert_eq!(node.epsg_code(), Some(inner));
        assert_eq!(node.top_level_epsg_code(), None);
    }

    // Non-EPSG authorities and zero/invalid codes are skipped; last valid EPSG wins
    let wkt = r#"
            PROJCS["X",
                AUTHORITY["ESRI","102100"],
                AUTHORITY["EPSG","0"],
                AUTHORITY["EPSG","abc"],
                ID["EPSG",32632],
                AUTHORITY["OGC","CRS84"],
                AUTHORITY["EPSG","3857"]]
        "#;
    let node = parse_wkt(wkt).unwrap();
    assert_eq!(node.top_level_epsg_code(), Some(3857));
}

#[test]
fn helper_functions_normalize_angular_diff_and_classifications() {
    assert_eq!(normalize_label("  NAD_83 / UTM-zone  32N! "), "nad 83 utm zone 32n");
    assert_eq!(normalize_label("---"), "");

    // Angular difference wraps across ±180°
    assert!((angular_diff_deg(179.0, -179.0) - 2.0).abs() < 1e-12);
    assert!((angular_diff_deg(-180.0, 180.0) - 0.0).abs() < 1e-12);
    assert!((angular_diff_deg(360.0, 0.0) - 0.0).abs() < 1e-12);
    assert!((angular_diff_deg(-10.0, 10.0) - 20.0).abs() < 1e-12);

    // Datum name classification precedence (specific vintages before generic)
    assert_eq!(
        classify_datum_name("European_Datum_1950_1977"),
        Some(DeclaredDatum::OtherNonWgs84 {
            label: "ED50(1977)".into(),
            epsg: Some(6154),
        })
    );
    assert_eq!(
        classify_datum_name("European Datum 1950"),
        Some(DeclaredDatum::OtherNonWgs84 {
            label: "ED50".into(),
            epsg: Some(6230),
        })
    );
    assert_eq!(
        classify_datum_name("Pulkovo 1942(58)"),
        Some(DeclaredDatum::OtherNonWgs84 {
            label: "Pulkovo 1942(58)".into(),
            epsg: Some(6179),
        })
    );
    assert_eq!(
        classify_datum_name("North_American_Datum_1927"),
        Some(DeclaredDatum::Known(ExpectedDatum::Nad27))
    );
    assert_eq!(
        classify_datum_name("WGS_1984"),
        Some(DeclaredDatum::Known(ExpectedDatum::Wgs84Like))
    );
    assert_eq!(classify_datum_name("Unrecognized Custom Datum"), None);

    // Projection method classification
    assert_eq!(
        classify_projection_method("Popular Visualisation Pseudo Mercator"),
        Some(ExpectedMethod::PseudoMercator)
    );
    assert_eq!(
        classify_projection_method("tmerc"),
        Some(ExpectedMethod::TransverseMercator)
    );
    assert_eq!(
        classify_projection_method("Mercator (variant A)"),
        Some(ExpectedMethod::Mercator)
    );
    assert_eq!(
        classify_projection_method("Lambert Conic Conformal (2SP)"),
        Some(ExpectedMethod::LambertConformalConic)
    );
    assert_eq!(
        classify_projection_method("Albers Equal Area"),
        Some(ExpectedMethod::Albers)
    );
    assert_eq!(
        classify_projection_method("Polar_Stereographic"),
        Some(ExpectedMethod::PolarStereographic)
    );
    assert_eq!(
        classify_projection_method("Oblique_Stereographic"),
        Some(ExpectedMethod::ObliqueStereographic)
    );
    assert_eq!(
        classify_projection_method("Lambert Azimuthal Equal Area"),
        Some(ExpectedMethod::Laea)
    );
    assert_eq!(
        classify_projection_method("Sinusoidal"),
        Some(ExpectedMethod::Sinusoidal)
    );
    assert_eq!(
        classify_projection_method("Plate_Carree"),
        Some(ExpectedMethod::Equirectangular)
    );
    assert_eq!(
        classify_projection_method("Equidistant_Cylindrical"),
        Some(ExpectedMethod::Equirectangular)
    );
    assert_eq!(
        classify_projection_method("Laborde_Madagascar"),
        Some(ExpectedMethod::HotineObliqueMercator)
    );
    assert_eq!(
        classify_projection_method("Swiss_Oblique_Cylindrical"),
        Some(ExpectedMethod::SwissObliqueMercator)
    );
    assert_eq!(
        classify_projection_method("Krovak"),
        Some(ExpectedMethod::Krovak)
    );
    assert_eq!(
        classify_projection_method("Geostationary_Satellite"),
        Some(ExpectedMethod::Geostationary)
    );
    assert_eq!(
        classify_projection_method("Mollweide"),
        Some(ExpectedMethod::Mollweide)
    );
    assert_eq!(classify_projection_method("Robinson"), None);
}

#[test]
fn validate_wkt_against_model_with_explicit_sphere_ellipsoid() {
    let gfs_sphere_wkt = concat!(
        r#"GEOGCRS["unknown",DATUM["unknown","#,
        r#"ELLIPSOID["unknown",6371229,0,LENGTHUNIT["metre",1]]],"#,
        r#"CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]]]"#,
    );
    let clarke_wkt = concat!(
        r#"GEOGCRS["unknown",DATUM["unknown","#,
        r#"ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]],"#,
        r#"CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]]]"#,
    );

    // Matching explicit sphere ellipsoid succeeds
    validate_wkt_against_model_with_ellipsoid(
        gfs_sphere_wkt,
        "EPSG:4326",
        &CrsModel::Geographic,
        Some(Ellipsoid::sphere(6_371_229.0)),
    )
    .expect("matching explicit sphere ellipsoid should succeed");

    // Explicit WGS84 rejects sphere WKT
    let err = validate_wkt_against_model_with_ellipsoid(
        gfs_sphere_wkt,
        "EPSG:4326",
        &CrsModel::Geographic,
        Some(Ellipsoid::WGS84),
    )
    .unwrap_err();
    assert!(err.contains("ellipsoid"), "{err}");

    // Explicit sphere rejects Clarke 1866 WKT
    let err = validate_wkt_against_model_with_ellipsoid(
        clarke_wkt,
        "EPSG:4326",
        &CrsModel::Geographic,
        Some(Ellipsoid::sphere(6_371_229.0)),
    )
    .unwrap_err();
    assert!(err.contains("ellipsoid"), "{err}");

    // Omitted ellipsoid on Geographic accepts Earth sphere, rejects Clarke 1866
    validate_wkt_against_model_with_ellipsoid(
        gfs_sphere_wkt,
        "EPSG:4326",
        &CrsModel::Geographic,
        None,
    )
    .expect("Earth sphere should be accepted when ellipsoid is omitted on Geographic");
    let err = validate_wkt_against_model_with_ellipsoid(
        clarke_wkt,
        "EPSG:4326",
        &CrsModel::Geographic,
        None,
    )
    .unwrap_err();
    assert!(err.contains("ellipsoid"), "{err}");

    // Explicit EPSG:4326 validation STILL rejects sphere WKT
    let epsg_err = validate_wkt_against_epsg(gfs_sphere_wkt, 4326, &CrsModel::Geographic)
        .unwrap_err();
    assert!(epsg_err.contains("ellipsoid"), "{epsg_err}");
}
