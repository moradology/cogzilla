//! Every entry of the generated EPSG table checked against PROJ.
//!
//! `data/epsg_reference.csv` holds five points inside each code's area of use,
//! projected by PROJ from the CRS's own geographic CRS. Regenerate both the
//! table and the reference with `benches/gen_epsg_table.py`.

use std::collections::HashMap;

use cogzilla_proj::{
    CrsModel, GeoKeys,
    epsg::unit_metres,
    epsg_table::{EPSG_TABLE, WGS84_LIKE_GCS},
    lookup_epsg,
};

const REFERENCE: &str = include_str!("data/epsg_reference.csv");

/// One millimetre.
const TOLERANCE_M: f64 = 1e-3;

#[test]
fn table_is_sorted_and_unique() {
    assert_eq!(
        std::mem::size_of::<cogzilla_proj::epsg::CompactEpsgDef>(),
        18,
        "CompactEpsgDef should stay 18 bytes (#1328)"
    );
    assert!(EPSG_TABLE.windows(2).all(|w| w[0].code < w[1].code));
    assert!(EPSG_TABLE.len() > 3000);
}

#[test]
fn every_entry_matches_proj() {
    let mut points_per_code: HashMap<u16, u32> = HashMap::new();
    let mut worst = (0.0_f64, 0u16);
    for line in REFERENCE.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let code: u16 = f[0].parse().unwrap();
        let [lon, lat, x, y]: [f64; 4] = std::array::from_fn(|i| f[i + 1].parse().unwrap());

        let def = lookup_epsg(code).unwrap_or_else(|| panic!("EPSG:{code} has reference points but no entry"));
        // Go through the same door a file would.
        let keys = GeoKeys { projected_cs_type: Some(code), ..Default::default() };
        let crs = CrsModel::from_geo_keys(&keys).unwrap_or_else(|e| panic!("EPSG:{code}: {e}"));
        let unit_m = unit_metres(def.unit);

        let (fx, fy) = crs.from_lonlat_deg(lon, lat);
        let err_m = (fx - x).hypot(fy - y) * unit_m;
        assert!(
            err_m < TOLERANCE_M,
            "EPSG:{code}: forward({lon}, {lat}) = ({fx}, {fy}), PROJ says ({x}, {y}); off by {err_m} m"
        );
        if err_m > worst.0 {
            worst = (err_m, code);
        }

        let (ilon, ilat) = crs.to_lonlat_deg(x, y);
        let dlon = (ilon - lon + 540.0).rem_euclid(360.0) - 180.0;
        let ground_m = (dlon * lat.to_radians().cos()).hypot(ilat - lat) * 111_320.0;
        assert!(
            ground_m < TOLERANCE_M,
            "EPSG:{code}: inverse({x}, {y}) = ({ilon}, {ilat}), expected ({lon}, {lat}); off by {ground_m} m"
        );
        *points_per_code.entry(code).or_default() += 1;
    }
    for def in EPSG_TABLE {
        assert!(
            points_per_code.get(&def.code).copied().unwrap_or(0) >= 3,
            "EPSG:{} has fewer than three reference points",
            def.code
        );
    }
    println!("largest forward error: {:.3e} m (EPSG:{})", worst.0, worst.1);
}

#[test]
fn ballpark_only_non_wgs84_datums_are_refused() {
    // Issue #1189: IG05 Intermediate Datum (EPSG:6984 Israeli Grid 05, EPSG:6983 IG05 Intermediate
    // CRS) and UK Network Rail Intermediate Reference Frames (e.g. EPSG:9300 HS2 Survey Grid,
    // EPSG:9299 HS2-IRF) only have ballpark transformations in PROJ and must not be accepted as
    // WGS84-equivalent.
    for code in [6984_u16, 9300, 9549, 9697] {
        assert!(
            lookup_epsg(code).is_none(),
            "ballpark-only non-WGS84 projected EPSG:{code} must not be in EPSG_TABLE"
        );
        let keys = GeoKeys {
            projected_cs_type: Some(code),
            ..Default::default()
        };
        assert!(
            CrsModel::from_geo_keys(&keys).is_err(),
            "EPSG:{code} must be refused by CrsModel::from_geo_keys"
        );
    }

    for code in [6983_u16, 9299, 9547, 9696, 4019, 4030] {
        assert!(
            WGS84_LIKE_GCS.binary_search(&code).is_err(),
            "ballpark-only non-WGS84 geographic EPSG:{code} must not be in WGS84_LIKE_GCS"
        );
        assert!(
            !cogzilla_raster::is_geographic_epsg(code),
            "ballpark-only non-WGS84 geographic EPSG:{code} must not pass is_geographic_epsg"
        );
        let keys = GeoKeys {
            model_type: Some(2),
            geographic_type: Some(code),
            ..Default::default()
        };
        assert!(
            CrsModel::from_geo_keys(&keys).is_err(),
            "geographic EPSG:{code} must be refused by CrsModel::from_geo_keys"
        );
    }
}

#[test]
fn wgs84_equivalent_frames_remain_supported() {
    // Modern geocentric frames (CGCS2000, NAD83 realizations, ETRS89, WGS84 UTM) and intentional
    // authalic sphere equal-area projections remain supported even when PROJ lacks a direct
    // non-ballpark transform to EPSG:4326.
    for code in [4547_u16, 6307, 10285, 25832, 32632, 2163, 3408] {
        assert!(
            lookup_epsg(code).is_some(),
            "WGS84-equivalent projected EPSG:{code} should remain in EPSG_TABLE"
        );
        let keys = GeoKeys {
            projected_cs_type: Some(code),
            ..Default::default()
        };
        assert!(
            CrsModel::from_geo_keys(&keys).is_ok(),
            "projected EPSG:{code} should resolve via CrsModel::from_geo_keys"
        );
    }

    for code in [4326_u16, 4269, 4258, 4490, 6783, 10284] {
        assert!(
            WGS84_LIKE_GCS.binary_search(&code).is_ok(),
            "WGS84-equivalent geographic EPSG:{code} should remain in WGS84_LIKE_GCS"
        );
        let keys = GeoKeys {
            model_type: Some(2),
            geographic_type: Some(code),
            ..Default::default()
        };
        assert!(
            CrsModel::from_geo_keys(&keys).is_ok(),
            "geographic EPSG:{code} should resolve via CrsModel::from_geo_keys"
        );
    }

    assert_eq!(
        cogzilla_raster::WGS84_LIKE_GCS,
        WGS84_LIKE_GCS,
        "cogzilla-raster::WGS84_LIKE_GCS must stay in sync with cogzilla-proj::epsg_table::WGS84_LIKE_GCS"
    );
}
