//! Directional PROJ 9.8.1 verification of every entry in the extended EPSG tables (#1619).
//!
//! `data/extended_epsg_reference.csv` holds independent forward (`EPSG:4326 -> CRS`) and
//! inverse (`CRS -> EPSG:4326`) PROJ reference coordinates across a 3x3 grid inside each
//! admitted code's area of use. Regenerate both the table and fixtures with:
//!   `benches/.venv/bin/python benches/gen_epsg_table.py --extended-only --max-accuracy 2.0`

use std::collections::{HashMap, HashSet};

use cogzilla_proj::{
    CrsModel, GeoKeys,
    epsg::unit_metres,
    epsg_extended::{ExtendedGcsDef, ExtendedProjDef, HelmertEntry, SHIFT_NONE},
    epsg_extended_table::{
        EXTENDED_ELLIPSOIDS, EXTENDED_GCS_TABLE, EXTENDED_HELMERTS, EXTENDED_PARAM_POOL,
        EXTENDED_PROJ_TABLE,
    },
    epsg_table::{EPSG_TABLE, WGS84_LIKE_GCS},
    geodesic_inverse,
};

const REFERENCE: &str = include_str!("data/extended_epsg_reference.csv");

/// One centimetre tolerance against PROJ 9.8.1 in both directions.
const TOLERANCE_M: f64 = 0.01;

#[test]
fn extended_tables_are_compact_sorted_unique_and_disjoint_from_core() {
    assert_eq!(std::mem::size_of::<ExtendedProjDef>(), 24);
    assert_eq!(std::mem::size_of::<ExtendedGcsDef>(), 8);
    assert_eq!(std::mem::size_of::<HelmertEntry>(), 20);

    assert!(EXTENDED_PROJ_TABLE.windows(2).all(|w| w[0].code < w[1].code));
    assert!(EXTENDED_GCS_TABLE.windows(2).all(|w| w[0].code < w[1].code));
    assert!(EXTENDED_PROJ_TABLE.len() >= 800);
    assert!(EXTENDED_GCS_TABLE.len() >= 70);

    // Keep cogzilla-raster::georef::SHIFTED_GCS in exact lockstep with EXTENDED_GCS_TABLE.
    let gcs_codes: Vec<u16> = EXTENDED_GCS_TABLE.iter().map(|g| g.code).collect();
    assert_eq!(
        gcs_codes.as_slice(),
        cogzilla_raster::georef::SHIFTED_GCS,
        "cogzilla_raster::georef::SHIFTED_GCS drifted from EXTENDED_GCS_TABLE"
    );

    // Every index into the deduplicated pools must be in bounds, and no code may collide with core.
    for p in EXTENDED_PROJ_TABLE {
        assert!(
            EPSG_TABLE.binary_search_by_key(&p.code, |d| d.code).is_err(),
            "projected EPSG:{} collides with core EPSG_TABLE",
            p.code
        );
        assert!((p.ell_idx as usize) < EXTENDED_ELLIPSOIDS.len());
        if p.shift_idx != SHIFT_NONE {
            assert!((p.shift_idx as usize) < EXTENDED_HELMERTS.len());
        }
        for &pi in &p.p {
            assert!((pi as usize) < EXTENDED_PARAM_POOL.len());
        }
    }
    for g in EXTENDED_GCS_TABLE {
        assert!(
            WGS84_LIKE_GCS.binary_search(&g.code).is_err(),
            "geographic EPSG:{} collides with core WGS84_LIKE_GCS",
            g.code
        );
        assert!((g.ell_idx as usize) < EXTENDED_ELLIPSOIDS.len());
        assert!((g.shift_idx as usize) < EXTENDED_HELMERTS.len());
    }
    for h in EXTENDED_HELMERTS {
        for &ci in &h.coeff {
            assert!((ci as usize) < EXTENDED_PARAM_POOL.len());
        }
    }
}

#[test]
fn every_extended_entry_matches_proj_directionally() {
    let mut proj_pts: HashMap<u16, u32> = HashMap::new();
    let mut gcs_pts: HashMap<u16, u32> = HashMap::new();
    let mut worst_fwd = (0.0_f64, 0u16);
    let mut worst_inv = (0.0_f64, 0u16);

    for line in REFERENCE.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let kind = f[0];
        let code: u16 = f[1].parse().unwrap();
        let [lon, lat, ref_x, ref_y, inv_lon, inv_lat]: [f64; 6] =
            std::array::from_fn(|i| f[i + 2].parse().unwrap());

        let crs_epsg = CrsModel::from_epsg(code)
            .unwrap_or_else(|e| panic!("CrsModel::from_epsg({code}) failed: {e}"));

        let crs_gk = match kind {
            "P" => CrsModel::from_geo_keys(&GeoKeys {
                projected_cs_type: Some(code),
                ..Default::default()
            })
            .unwrap_or_else(|e| panic!("from_geo_keys projected EPSG:{code} failed: {e}")),
            "G" => CrsModel::from_geo_keys(&GeoKeys {
                model_type: Some(2),
                geographic_type: Some(code),
                ..Default::default()
            })
            .unwrap_or_else(|e| panic!("from_geo_keys geographic EPSG:{code} failed: {e}")),
            other => panic!("unexpected fixture kind {other:?}"),
        };
        assert_eq!(crs_epsg, crs_gk, "from_epsg and from_geo_keys diverged on EPSG:{code}");

        let (fx, fy) = crs_epsg.from_lonlat_deg(lon, lat);
        let fwd_err_m = match kind {
            "P" => {
                let unit_m = crs_epsg.linear_unit_metres();
                (fx - ref_x).hypot(fy - ref_y) * unit_m
            }
            "G" => geodesic_inverse(fy, fx, ref_y, ref_x).distance_m,
            _ => unreachable!(),
        };
        assert!(
            fwd_err_m < TOLERANCE_M,
            "EPSG:{code} ({kind}): forward({lon}, {lat}) = ({fx}, {fy}), PROJ says ({ref_x}, {ref_y}); off by {fwd_err_m:.4} m"
        );
        if fwd_err_m > worst_fwd.0 {
            worst_fwd = (fwd_err_m, code);
        }

        let (ilon, ilat) = crs_epsg.to_lonlat_deg(ref_x, ref_y);
        let inv_err_m = geodesic_inverse(ilat, ilon, inv_lat, inv_lon).distance_m;
        assert!(
            inv_err_m < TOLERANCE_M,
            "EPSG:{code} ({kind}): inverse({ref_x}, {ref_y}) = ({ilon}, {ilat}), PROJ says ({inv_lon}, {inv_lat}); off by {inv_err_m:.4} m"
        );
        if inv_err_m > worst_inv.0 {
            worst_inv = (inv_err_m, code);
        }

        match kind {
            "P" => *proj_pts.entry(code).or_default() += 1,
            "G" => *gcs_pts.entry(code).or_default() += 1,
            _ => unreachable!(),
        }
    }

    let proj_table_codes: HashSet<u16> = EXTENDED_PROJ_TABLE.iter().map(|d| d.code).collect();
    let gcs_table_codes: HashSet<u16> = EXTENDED_GCS_TABLE.iter().map(|d| d.code).collect();
    assert_eq!(
        proj_table_codes,
        proj_pts.keys().copied().collect::<HashSet<_>>(),
        "projected fixture codes must match EXTENDED_PROJ_TABLE exactly"
    );
    assert_eq!(
        gcs_table_codes,
        gcs_pts.keys().copied().collect::<HashSet<_>>(),
        "geographic fixture codes must match EXTENDED_GCS_TABLE exactly"
    );
    for (&code, &n) in proj_pts.iter().chain(gcs_pts.iter()) {
        assert!(n >= 3, "EPSG:{code} has fewer than 3 reference points ({n})");
    }
    println!(
        "verified {} projected + {} geographic extended EPSG codes; worst fwd={:.3e}m (EPSG:{}), worst inv={:.3e}m (EPSG:{})",
        proj_table_codes.len(),
        gcs_table_codes.len(),
        worst_fwd.0,
        worst_fwd.1,
        worst_inv.0,
        worst_inv.1,
    );
}

#[test]
fn extended_geo_keys_reject_conflicting_units_and_keep_ballpark_refused() {
    // Pick the first metre-based extended projected CRS and verify conflicting foot override fails.
    let metre_def = EXTENDED_PROJ_TABLE
        .iter()
        .find(|d| d.unit == 0)
        .expect("at least one metre-based extended projected CRS");
    assert_eq!(unit_metres(metre_def.unit), 1.0);
    let conflict = CrsModel::from_geo_keys(&GeoKeys {
        projected_cs_type: Some(metre_def.code),
        proj_linear_units: Some(9002), // international feet conflict
        ..Default::default()
    });
    assert!(
        conflict.is_err(),
        "conflicting linear unit override on extended EPSG:{} must fail",
        metre_def.code
    );

    // Ballpark-only non-WGS84 datums and regional-split CRSs (e.g. EPSG:4214 Beijing 1954 where
    // Tarim vs Ordos Helmerts differ by > 4 m across China, and EPSG:4154 ED50(1977) where South
    // Pars field op 15745 differs by ~20 m from nationwide op 1514) must stay refused.
    for code in [6984_u16, 9300, 9549, 9697, 6983, 9299, 9547, 9696, 4214, 4154] {
        assert!(
            CrsModel::from_epsg(code).is_err(),
            "EPSG:{code} must stay refused"
        );
    }

    // Reverse EPSG lookup preserves admitted extended geographic codes (e.g. RT90 EPSG:4124).
    if EXTENDED_GCS_TABLE.binary_search_by_key(&4124, |d| d.code).is_ok() {
        let rt90 = CrsModel::from_epsg(4124).expect("EPSG:4124 resolves");
        assert_eq!(rt90.epsg(), Some(4124));
    }

    // Absorbed global projected CRSs resolve through the generated table, and legacy aliases
    // 32662 / 32663 still reverse-map to canonical EPSG:4087.
    for code in [32662_u16, 32663, 4087, 3832, 3994] {
        let model = CrsModel::from_epsg(code)
            .unwrap_or_else(|e| panic!("absorbed EPSG:{code} must resolve: {e}"));
        if matches!(code, 32662 | 32663 | 4087) {
            assert_eq!(model.epsg(), Some(4087));
        }
    }

    // WKT validation must accept a canonical non-WGS84 datum on an extended shifted CRS and
    // reject both a contradicting WGS84 datum AND a same-ellipsoid mismatched datum (NZGD49
    // uses International 1924 just like ED50, so only exact datum_epsg catches this!).
    if EXTENDED_PROJ_TABLE.binary_search_by_key(&23038, |d| d.code).is_ok() {
        let wkt_ok = r#"PROJCS["ED50 / UTM zone 38N",GEOGCS["ED50",DATUM["European_Datum_1950",SPHEROID["International 1924",6378388,297]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",45],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","23038"]]"#;
        let (model, epsg) = CrsModel::from_wkt(wkt_ok).expect("canonical ED50 WKT must validate");
        assert_eq!(epsg, 23038);
        assert!(matches!(model, CrsModel::DatumShifted { .. }));

        let wkt_bad_wgs84 = r#"PROJCS["Bogus WGS84",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",45],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","23038"]]"#;
        assert!(
            CrsModel::from_wkt(wkt_bad_wgs84).is_err(),
            "contradicting WGS84 datum on ED50 EPSG:23038 must be rejected"
        );

        let wkt_bad_nzgd49 = r#"PROJCS["Bogus NZGD49",GEOGCS["NZGD49",DATUM["New_Zealand_Geodetic_Datum_1949",SPHEROID["International 1924",6378388,297]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",45],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","23038"]]"#;
        assert!(
            CrsModel::from_wkt(wkt_bad_nzgd49).is_err(),
            "same-ellipsoid NZGD49 datum on ED50 EPSG:23038 must be rejected"
        );
    }

    // Cuba NAD27 (EPSG:2085) uses a regional NAD27 Helmert yet shares datum EPSG:6267 (NAD27).
    if EXTENDED_PROJ_TABLE.binary_search_by_key(&2085, |d| d.code).is_ok() {
        let wkt_cuba = r#"PROJCS["NAD27 / Cuba Norte",GEOGCS["NAD27",DATUM["North_American_Datum_1927",SPHEROID["Clarke 1866",6378206.4,294.978698213898]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["standard_parallel_1",22.35],PARAMETER["standard_parallel_2",22.35],PARAMETER["latitude_of_origin",22.35],PARAMETER["central_meridian",-81],PARAMETER["false_easting",500000],PARAMETER["false_northing",280296.016],UNIT["metre",1],AUTHORITY["EPSG","2085"]]"#;
        let (_, epsg) = CrsModel::from_wkt(wkt_cuba).expect("canonical Cuba NAD27 WKT must validate");
        assert_eq!(epsg, 2085);
    }

    // Pulkovo 1942(58) (EPSG:2171) must not be misclassified as Pulkovo 1942 (6284).
    if EXTENDED_PROJ_TABLE.binary_search_by_key(&2171, |d| d.code).is_ok() {
        let wkt_pl = r#"PROJCS["Pulkovo 1942(58) / Poland zone I",GEOGCS["Pulkovo 1942(58)",DATUM["Pulkovo_1942_58",SPHEROID["Krassowsky 1940",6378245,298.3]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Oblique_Stereographic"],PARAMETER["latitude_of_origin",50.625],PARAMETER["central_meridian",21.0833333333333],PARAMETER["scale_factor",0.9998],PARAMETER["false_easting",4637000],PARAMETER["false_northing",5647000],UNIT["metre",1],AUTHORITY["EPSG","2171"]]"#;
        let (_, epsg) = CrsModel::from_wkt(wkt_pl).expect("canonical Pulkovo 1942(58) WKT must validate");
        assert_eq!(epsg, 2171);
    }

    // Extended LCC2SP (Belge 1972 / Belgian Lambert 72 EPSG:31370) must reject contradictory
    // projection parameters (e.g. central meridian 0° instead of 4.3674867°).
    if EXTENDED_PROJ_TABLE.binary_search_by_key(&31370, |d| d.code).is_ok() {
        let wkt_bad_cm = r#"PROJCS["Belge 1972 / Belgian Lambert 72",GEOGCS["Belge 1972",DATUM["Reseau_National_Belge_1972",SPHEROID["International 1924",6378388,297]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["standard_parallel_1",51.1666672333333],PARAMETER["standard_parallel_2",49.8333339],PARAMETER["latitude_of_origin",90],PARAMETER["central_meridian",0],PARAMETER["false_easting",150000.013],PARAMETER["false_northing",5400088.438],UNIT["metre",1],AUTHORITY["EPSG","31370"]]"#;
        assert!(
            CrsModel::from_wkt(wkt_bad_cm).is_err(),
            "contradictory central_meridian=0 on EPSG:31370 must be rejected"
        );
    }
}
