//! Static lookup for datum-shifted projected and geographic EPSG CRSs (#1619).
//!
//! Backed by static Rust tables generated offline from PROJ's `proj.db` by
//! `benches/gen_epsg_table.py` (zero runtime SQLite or C dependencies).

use crate::crs::CrsModel;
use crate::ellipsoid::{
    AlbersEqualArea, CylindricalEqualArea, Ellipsoid, EqualEarth, Equirectangular,
    HelmertTransform, HotineObliqueMercator, HotineObliqueMercatorParams,
    LambertAzimuthalEqualArea, LambertConformalConic, Mercator, ObliqueStereographic,
    PolarStereographic, Sinusoidal, SwissObliqueMercator, TransverseMercator,
};
use crate::epsg::unit_metres;
use crate::epsg_extended_table::{
    EXTENDED_ELLIPSOIDS, EXTENDED_GCS_TABLE, EXTENDED_HELMERTS, EXTENDED_PARAM_POOL,
    EXTENDED_PROJ_TABLE,
};

/// Sentinel `shift_idx` indicating no Helmert datum shift (WGS84-equivalent datum).
pub const SHIFT_NONE: u16 = u16::MAX;

/// Projection method tag for [`ExtendedProjDef`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExtMethod {
    Tm = 0,
    Lcc2sp = 1,
    Lcc1sp = 2,
    Albers = 3,
    PolarTs = 4,
    PolarK = 5,
    Laea = 6,
    Sinusoidal = 7,
    Cea = 8,
    EqualEarth = 9,
    OmercA = 10,
    OmercB = 11,
    Merc1sp = 12,
    Merc2sp = 13,
    Eqc = 14,
    ObliqueStere = 15,
    Somerc = 16,
}

/// Deduplicated 7-parameter Position-Vector Helmert shift (`local -> WGS84`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct HelmertEntry {
    pub epsg_op: u32,
    /// Indices into [`EXTENDED_PARAM_POOL`]: `[dx_m, dy_m, dz_m, rx_arcsec, ry_arcsec, rz_arcsec, ds_ppm]`.
    pub coeff: [u16; 7],
}

/// Compact static entry for a datum-shifted geographic 2D EPSG CRS (8 bytes).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ExtendedGcsDef {
    pub code: u16,
    pub datum_epsg: u16,
    pub ell_idx: u16,
    pub shift_idx: u16,
}

/// Compact static entry for an extended projected EPSG CRS (24 bytes).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ExtendedProjDef {
    pub code: u16,
    pub datum_epsg: u16,
    pub ell_idx: u16,
    pub shift_idx: u16,
    pub p: [u16; 7],
    pub method: ExtMethod,
    /// 0 metres, 1 international feet, 2 US survey feet.
    pub unit: u8,
}

fn expand_helmert(ellip: Ellipsoid, shift_idx: u16) -> HelmertTransform {
    let entry = EXTENDED_HELMERTS[shift_idx as usize];
    let c = entry.coeff;
    HelmertTransform::position_vector(
        ellip,
        [
            EXTENDED_PARAM_POOL[c[0] as usize],
            EXTENDED_PARAM_POOL[c[1] as usize],
            EXTENDED_PARAM_POOL[c[2] as usize],
        ],
        [
            EXTENDED_PARAM_POOL[c[3] as usize],
            EXTENDED_PARAM_POOL[c[4] as usize],
            EXTENDED_PARAM_POOL[c[5] as usize],
        ],
        EXTENDED_PARAM_POOL[c[6] as usize],
    )
}

/// Look up an extended projected EPSG code, returning `(CrsModel, unit_id)`.
pub fn lookup_projected(code: u16) -> Option<(CrsModel, u8)> {
    let idx = EXTENDED_PROJ_TABLE
        .binary_search_by_key(&code, |d| d.code)
        .ok()?;
    let def = EXTENDED_PROJ_TABLE[idx];
    let (a, rf) = EXTENDED_ELLIPSOIDS[def.ell_idx as usize];
    let ellip = Ellipsoid::new(a, rf);
    let unit = unit_metres(def.unit);
    let p: [f64; 7] = std::array::from_fn(|i| EXTENDED_PARAM_POOL[def.p[i] as usize]);

    let inner = match def.method {
        ExtMethod::Tm => {
            let mut m = TransverseMercator::new(ellip, p[1], p[0], p[2], p[3], p[4]);
            m.unit = unit;
            CrsModel::TransverseMercator(m)
        }
        ExtMethod::Lcc2sp => {
            let mut m = LambertConformalConic::new_2sp(ellip, p[0], p[1], p[2], p[3], p[4], p[5]);
            m.unit = unit;
            CrsModel::LambertConformalConic(m)
        }
        ExtMethod::Lcc1sp => {
            let mut m = LambertConformalConic::new_1sp(ellip, p[0], p[1], p[2], p[3], p[4]);
            m.unit = unit;
            CrsModel::LambertConformalConic(m)
        }
        ExtMethod::Albers => {
            let mut m = AlbersEqualArea::new(ellip, p[0], p[1], p[2], p[3], p[4], p[5]);
            m.unit = unit;
            CrsModel::Albers(m)
        }
        ExtMethod::PolarTs => {
            let mut m = PolarStereographic::new(ellip, p[0], p[1], p[2], p[3]);
            m.unit = unit;
            CrsModel::PolarStereographic(m)
        }
        ExtMethod::PolarK => {
            let mut m =
                PolarStereographic::new_pole_scale(ellip, p[0] < 0.0, p[1], p[2], p[3], p[4]);
            m.unit = unit;
            CrsModel::PolarStereographic(m)
        }
        ExtMethod::Laea => {
            let mut m = LambertAzimuthalEqualArea::new(ellip, p[0], p[1], p[2], p[3]);
            m.unit = unit;
            CrsModel::Laea(m)
        }
        ExtMethod::Sinusoidal => {
            let mut m = Sinusoidal::new(ellip, p[0], p[1], p[2]);
            m.unit = unit;
            CrsModel::Sinusoidal(m)
        }
        ExtMethod::Cea => {
            let mut m = CylindricalEqualArea::new(ellip, p[0], p[1], p[2], p[3]);
            m.unit = unit;
            CrsModel::CylindricalEqualArea(m)
        }
        ExtMethod::EqualEarth => {
            let mut m = EqualEarth::new(ellip, p[0], p[1], p[2]);
            m.unit = unit;
            CrsModel::EqualEarth(m)
        }
        ExtMethod::OmercA | ExtMethod::OmercB => {
            let mut m = HotineObliqueMercator::new(HotineObliqueMercatorParams {
                ellip,
                lat0_deg: p[0],
                lonc_deg: p[1],
                alpha_deg: p[2],
                gamma_deg: p[3],
                k0: p[4],
                false_easting: p[5],
                false_northing: p[6],
                no_uoff: matches!(def.method, ExtMethod::OmercA),
            });
            m.unit = unit;
            CrsModel::HotineObliqueMercator(m)
        }
        ExtMethod::Merc1sp => {
            let mut m = Mercator::new_1sp(ellip, p[0], p[1], p[2], p[3]);
            m.unit = unit;
            CrsModel::Mercator(m)
        }
        ExtMethod::Merc2sp => {
            let mut m = Mercator::new_2sp(ellip, p[0], p[1], p[2], p[3]);
            m.unit = unit;
            CrsModel::Mercator(m)
        }
        ExtMethod::Eqc => {
            let mut m = Equirectangular::new(ellip, p[0], p[1], p[2], p[3], p[4]);
            m.unit = unit;
            CrsModel::Equirectangular(m)
        }
        ExtMethod::ObliqueStere => {
            let mut m = ObliqueStereographic::new(ellip, p[0], p[1], p[2], p[3], p[4]);
            m.unit = unit;
            CrsModel::ObliqueStereographic(m)
        }
        ExtMethod::Somerc => {
            let mut m = SwissObliqueMercator::new(ellip, p[0], p[1], p[2], p[3]);
            m.unit = unit;
            CrsModel::SwissObliqueMercator(m)
        }
    };

    let model = if def.shift_idx == SHIFT_NONE {
        inner
    } else {
        CrsModel::DatumShifted {
            inner: Box::new(inner),
            helmert: expand_helmert(ellip, def.shift_idx),
        }
    };
    Some((model, def.unit))
}

/// Look up an extended datum-shifted geographic 2D EPSG code.
pub fn lookup_geographic(code: u16) -> Option<CrsModel> {
    let idx = EXTENDED_GCS_TABLE
        .binary_search_by_key(&code, |d| d.code)
        .ok()?;
    let def = EXTENDED_GCS_TABLE[idx];
    let (a, rf) = EXTENDED_ELLIPSOIDS[def.ell_idx as usize];
    let ellip = Ellipsoid::new(a, rf);
    Some(CrsModel::DatumShifted {
        inner: Box::new(CrsModel::Geographic),
        helmert: expand_helmert(ellip, def.shift_idx),
    })
}

/// Returns `true` if `code` is an admitted extended geographic 2D EPSG CRS.
#[inline]
pub fn is_extended_geographic(code: u16) -> bool {
    EXTENDED_GCS_TABLE
        .binary_search_by_key(&code, |d| d.code)
        .is_ok()
}

/// Look up the EPSG geodetic datum code for an extended projected or geographic EPSG code.
pub(crate) fn lookup_datum_epsg(code: u16) -> Option<u16> {
    if let Ok(i) = EXTENDED_PROJ_TABLE.binary_search_by_key(&code, |d| d.code) {
        let d = EXTENDED_PROJ_TABLE[i].datum_epsg;
        return (d != 0).then_some(d);
    }
    if let Ok(i) = EXTENDED_GCS_TABLE.binary_search_by_key(&code, |d| d.code) {
        let d = EXTENDED_GCS_TABLE[i].datum_epsg;
        return (d != 0).then_some(d);
    }
    None
}

/// Look up decoded projection metadata `(method, a, rf, params, unit)` for an extended projected
/// EPSG code, used by WKT parameter validation.
pub(crate) fn lookup_proj_params(code: u16) -> Option<(ExtMethod, f64, f64, [f64; 7], u8)> {
    let idx = EXTENDED_PROJ_TABLE
        .binary_search_by_key(&code, |d| d.code)
        .ok()?;
    let def = EXTENDED_PROJ_TABLE[idx];
    let (a, rf) = EXTENDED_ELLIPSOIDS[def.ell_idx as usize];
    let p = std::array::from_fn(|i| EXTENDED_PARAM_POOL[def.p[i] as usize]);
    Some((def.method, a, rf, p, def.unit))
}

/// Reverse lookup from a [`CrsModel`] to its lowest matching extended EPSG code, if any.
pub fn reverse_lookup(model: &CrsModel) -> Option<u16> {
    if matches!(model.unshifted(), CrsModel::Geographic) {
        for def in EXTENDED_GCS_TABLE {
            if lookup_geographic(def.code).as_ref() == Some(model) {
                return Some(def.code);
            }
        }
        return None;
    }
    for def in EXTENDED_PROJ_TABLE {
        if lookup_projected(def.code).is_some_and(|(m, _)| &m == model) {
            return Some(def.code);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn first_gap_code(codes: impl Iterator<Item = u16>) -> u16 {
        let mut prev = None;
        for code in codes {
            if let Some(p) = prev
                && code > p + 1
            {
                return p + 1;
            }
            prev = Some(code);
        }
        panic!("expected a gap in sorted EPSG table");
    }

    #[test]
    fn lookup_projected_known_methods_and_variants() {
        // Transverse Mercator (shifted, metres)
        let (model, unit) = lookup_projected(2006).expect("EPSG:2006 must exist");
        assert_eq!(unit, 0);
        assert!(matches!(model, CrsModel::DatumShifted { .. }));
        assert!(matches!(model.unshifted(), CrsModel::TransverseMercator(_)));

        // Lambert Conformal Conic 1SP (shifted, metres)
        let (model, unit) = lookup_projected(2085).expect("EPSG:2085 must exist");
        assert_eq!(unit, 0);
        assert!(matches!(model, CrsModel::DatumShifted { .. }));
        assert!(matches!(
            model.unshifted(),
            CrsModel::LambertConformalConic(_)
        ));

        // Lambert Conformal Conic 2SP (shifted, metres)
        let (model, unit) = lookup_projected(3165).expect("EPSG:3165 must exist");
        assert_eq!(unit, 0);
        assert!(matches!(model, CrsModel::DatumShifted { .. }));
        assert!(matches!(
            model.unshifted(),
            CrsModel::LambertConformalConic(_)
        ));

        // Oblique Stereographic (shifted, metres)
        let (model, unit) = lookup_projected(2171).expect("EPSG:2171 must exist");
        assert_eq!(unit, 0);
        assert!(matches!(model, CrsModel::DatumShifted { .. }));
        assert!(matches!(
            model.unshifted(),
            CrsModel::ObliqueStereographic(_)
        ));

        // Hotine Oblique Mercator Variant B (shifted, metres)
        let (model, unit) = lookup_projected(2057).expect("EPSG:2057 must exist");
        assert_eq!(unit, 0);
        assert!(matches!(model, CrsModel::DatumShifted { .. }));
        assert!(matches!(
            model.unshifted(),
            CrsModel::HotineObliqueMercator(_)
        ));

        // Mercator 1SP (SHIFT_NONE, metres)
        let (model, unit) = lookup_projected(3349).expect("EPSG:3349 must exist");
        assert_eq!(unit, 0);
        assert!(matches!(model, CrsModel::Mercator(_)));

        // Mercator 2SP (SHIFT_NONE, metres)
        let (model, unit) = lookup_projected(3994).expect("EPSG:3994 must exist");
        assert_eq!(unit, 0);
        assert!(matches!(model, CrsModel::Mercator(_)));

        // Equirectangular (SHIFT_NONE, metres)
        let (model, unit) = lookup_projected(4087).expect("EPSG:4087 must exist");
        assert_eq!(unit, 0);
        assert!(matches!(model, CrsModel::Equirectangular(_)));
        let (x, y) = model.from_lonlat_deg(10.0, 20.0);
        let (lon, lat) = model.to_lonlat_deg(x, y);
        assert!((lon - 10.0).abs() < 1e-9);
        assert!((lat - 20.0).abs() < 1e-9);
    }

    #[test]
    fn lookup_projected_unit_scaling_metres_vs_feet() {
        let (metres_model, metres_unit) = lookup_projected(2006).expect("EPSG:2006 must exist");
        assert_eq!(metres_unit, 0);
        assert_eq!(metres_model.linear_unit_metres(), unit_metres(0));
        assert_eq!(metres_model.linear_unit_metres(), 1.0);

        // EPSG:6129 uses international feet (unit == 1 -> 0.3048 m).
        let (feet_model, feet_unit) = lookup_projected(6129).expect("EPSG:6129 must exist");
        assert_eq!(feet_unit, 1);
        assert_eq!(feet_model.linear_unit_metres(), unit_metres(1));
        assert!((feet_model.linear_unit_metres() - 0.3048).abs() < 1e-12);
        match feet_model.unshifted() {
            CrsModel::TransverseMercator(tm) => {
                assert!((tm.unit - 0.3048).abs() < 1e-12);
            }
            other => panic!("expected TransverseMercator for EPSG:6129, got {other:?}"),
        }

        // Verify coordinate round-trip in international feet.
        let (_, _, _, p, _) = lookup_proj_params(6129).expect("params for EPSG:6129");
        let (lon0, lat0) = (p[1], p[0]);
        let (x, y) = feet_model.from_lonlat_deg(lon0 + 0.1, lat0 + 0.1);
        assert!(x.is_finite() && y.is_finite());
        let (lon, lat) = feet_model.to_lonlat_deg(x, y);
        assert!((lon - (lon0 + 0.1)).abs() < 1e-6);
        assert!((lat - (lat0 + 0.1)).abs() < 1e-6);
    }

    #[test]
    fn lookup_projected_helmert_shift_and_shift_none() {
        // SHIFT_NONE entries must not be wrapped in DatumShifted.
        for code in [3349_u16, 3832, 3994, 4087, 5641, 32662, 32663] {
            let (model, _) = lookup_projected(code).expect("unshifted code must exist");
            assert!(
                !matches!(model, CrsModel::DatumShifted { .. }),
                "EPSG:{code} has SHIFT_NONE and should not be wrapped in DatumShifted"
            );
        }

        // Datum-shifted entry must carry the exact expanded HelmertTransform.
        let idx = EXTENDED_PROJ_TABLE
            .binary_search_by_key(&2006, |d| d.code)
            .expect("EPSG:2006 in table");
        let def = EXTENDED_PROJ_TABLE[idx];
        assert_ne!(def.shift_idx, SHIFT_NONE);
        let (a, rf) = EXTENDED_ELLIPSOIDS[def.ell_idx as usize];
        let expected_helmert = expand_helmert(Ellipsoid::new(a, rf), def.shift_idx);

        let (model, _) = lookup_projected(2006).expect("EPSG:2006 must exist");
        match model {
            CrsModel::DatumShifted { helmert, .. } => {
                assert_eq!(helmert, expected_helmert);
            }
            other => panic!("expected DatumShifted for EPSG:2006, got {other:?}"),
        }
    }

    #[test]
    fn lookup_projected_all_table_entries_match_method_unit_and_shift() {
        for def in EXTENDED_PROJ_TABLE {
            let (model, unit) = lookup_projected(def.code)
                .unwrap_or_else(|| panic!("lookup_projected failed for EPSG:{}", def.code));
            assert_eq!(unit, def.unit);
            assert_eq!(
                model.linear_unit_metres(),
                unit_metres(def.unit),
                "unit mismatch for EPSG:{}",
                def.code
            );
            assert_eq!(
                matches!(model, CrsModel::DatumShifted { .. }),
                def.shift_idx != SHIFT_NONE,
                "shift wrapper mismatch for EPSG:{}",
                def.code
            );

            let method_matches = matches!(
                (def.method, model.unshifted()),
                (ExtMethod::Tm, CrsModel::TransverseMercator(_))
                    | (
                        ExtMethod::Lcc1sp | ExtMethod::Lcc2sp,
                        CrsModel::LambertConformalConic(_)
                    )
                    | (ExtMethod::Albers, CrsModel::Albers(_))
                    | (
                        ExtMethod::PolarTs | ExtMethod::PolarK,
                        CrsModel::PolarStereographic(_)
                    )
                    | (ExtMethod::Laea, CrsModel::Laea(_))
                    | (ExtMethod::Sinusoidal, CrsModel::Sinusoidal(_))
                    | (ExtMethod::Cea, CrsModel::CylindricalEqualArea(_))
                    | (ExtMethod::EqualEarth, CrsModel::EqualEarth(_))
                    | (
                        ExtMethod::OmercA | ExtMethod::OmercB,
                        CrsModel::HotineObliqueMercator(_)
                    )
                    | (
                        ExtMethod::Merc1sp | ExtMethod::Merc2sp,
                        CrsModel::Mercator(_)
                    )
                    | (ExtMethod::Eqc, CrsModel::Equirectangular(_))
                    | (ExtMethod::ObliqueStere, CrsModel::ObliqueStereographic(_))
                    | (ExtMethod::Somerc, CrsModel::SwissObliqueMercator(_))
            );
            assert!(
                method_matches,
                "EPSG:{} method {:?} produced unexpected model {:?}",
                def.code,
                def.method,
                model.unshifted()
            );
        }
    }

    #[test]
    fn lookup_projected_unknown_codes_return_none() {
        let gap = first_gap_code(EXTENDED_PROJ_TABLE.iter().map(|d| d.code));
        for code in [0_u16, 1, 4326, 3857, 32632, 4121, gap, u16::MAX] {
            assert!(
                lookup_projected(code).is_none(),
                "expected None for unknown projected EPSG:{code}"
            );
        }
    }

    #[test]
    fn lookup_geographic_known_codes_and_helmert_shifts() {
        for def in EXTENDED_GCS_TABLE {
            let model = lookup_geographic(def.code)
                .unwrap_or_else(|| panic!("lookup_geographic failed for EPSG:{}", def.code));
            let (a, rf) = EXTENDED_ELLIPSOIDS[def.ell_idx as usize];
            let expected_helmert = expand_helmert(Ellipsoid::new(a, rf), def.shift_idx);
            match model {
                CrsModel::DatumShifted { inner, helmert } => {
                    assert_eq!(*inner, CrsModel::Geographic);
                    assert_eq!(helmert, expected_helmert);
                }
                other => panic!(
                    "expected DatumShifted(Geographic) for EPSG:{}, got {other:?}",
                    def.code
                ),
            }
        }

        // EPSG:4121 (GGRS87) has a non-trivial Helmert shift relative to WGS84.
        let ggrs87 = lookup_geographic(4121).expect("EPSG:4121 must exist");
        let (lon_in, lat_in) = (23.7275, 37.9838);
        let (lon_local, lat_local) = ggrs87.from_lonlat_deg(lon_in, lat_in);
        assert!(
            (lon_local - lon_in).abs() > 1e-6 || (lat_local - lat_in).abs() > 1e-6,
            "expected non-zero datum shift for EPSG:4121"
        );
        let (lon_back, lat_back) = ggrs87.to_lonlat_deg(lon_local, lat_local);
        assert!((lon_back - lon_in).abs() < 1e-6);
        assert!((lat_back - lat_in).abs() < 1e-6);
    }

    #[test]
    fn lookup_geographic_unknown_codes_return_none() {
        let gap = first_gap_code(EXTENDED_GCS_TABLE.iter().map(|d| d.code));
        for code in [0_u16, 4326, 3857, 2006, 4087, gap, u16::MAX] {
            assert!(
                lookup_geographic(code).is_none(),
                "expected None for unknown geographic EPSG:{code}"
            );
        }
    }

    #[test]
    fn is_extended_geographic_consistency() {
        for def in EXTENDED_GCS_TABLE {
            assert!(is_extended_geographic(def.code));
        }
        for def in EXTENDED_PROJ_TABLE {
            assert!(!is_extended_geographic(def.code));
        }
        for code in [0_u16, 4326, 3857, 32632, u16::MAX] {
            assert!(!is_extended_geographic(code));
        }
    }

    #[test]
    fn lookup_datum_epsg_projected_geographic_and_unknown() {
        // Spot-check known projected and geographic codes.
        assert_eq!(lookup_datum_epsg(2006), Some(6606));
        assert_eq!(lookup_datum_epsg(2057), Some(6153));
        assert_eq!(lookup_datum_epsg(4087), Some(6326));
        assert_eq!(lookup_datum_epsg(4121), Some(6121));
        assert_eq!(lookup_datum_epsg(4123), Some(6123));

        // Exhaustive check against both static tables.
        for def in EXTENDED_PROJ_TABLE {
            let expected = (def.datum_epsg != 0).then_some(def.datum_epsg);
            assert_eq!(lookup_datum_epsg(def.code), expected);
        }
        for def in EXTENDED_GCS_TABLE {
            let expected = (def.datum_epsg != 0).then_some(def.datum_epsg);
            assert_eq!(lookup_datum_epsg(def.code), expected);
        }

        // Unknown codes return None.
        let gap = first_gap_code(EXTENDED_PROJ_TABLE.iter().map(|d| d.code));
        for code in [0_u16, 4326, 3857, 32632, gap, u16::MAX] {
            assert_eq!(lookup_datum_epsg(code), None);
        }
    }

    #[test]
    fn lookup_proj_params_known_and_unknown() {
        // Spot-check method and unit decoding across representative codes.
        let (method, a, rf, _, unit) = lookup_proj_params(2006).expect("EPSG:2006");
        assert_eq!(method, ExtMethod::Tm);
        assert_eq!(unit, 0);
        assert!(a > 6_300_000.0 && rf > 290.0);

        let (method, _, _, _, unit) = lookup_proj_params(6129).expect("EPSG:6129");
        assert_eq!(method, ExtMethod::Tm);
        assert_eq!(unit, 1);

        assert_eq!(
            lookup_proj_params(2085).map(|v| v.0),
            Some(ExtMethod::Lcc1sp)
        );
        assert_eq!(
            lookup_proj_params(3165).map(|v| v.0),
            Some(ExtMethod::Lcc2sp)
        );
        assert_eq!(
            lookup_proj_params(2171).map(|v| v.0),
            Some(ExtMethod::ObliqueStere)
        );
        assert_eq!(
            lookup_proj_params(2057).map(|v| v.0),
            Some(ExtMethod::OmercB)
        );
        assert_eq!(
            lookup_proj_params(3349).map(|v| v.0),
            Some(ExtMethod::Merc1sp)
        );
        assert_eq!(
            lookup_proj_params(3994).map(|v| v.0),
            Some(ExtMethod::Merc2sp)
        );
        assert_eq!(lookup_proj_params(4087).map(|v| v.0), Some(ExtMethod::Eqc));

        // Exhaustive table consistency check.
        for def in EXTENDED_PROJ_TABLE {
            let (method, a, rf, p, unit) = lookup_proj_params(def.code)
                .unwrap_or_else(|| panic!("lookup_proj_params failed for EPSG:{}", def.code));
            let (exp_a, exp_rf) = EXTENDED_ELLIPSOIDS[def.ell_idx as usize];
            assert_eq!(method, def.method);
            assert_eq!(a, exp_a);
            assert_eq!(rf, exp_rf);
            assert_eq!(unit, def.unit);
            for (i, &val) in p.iter().enumerate() {
                assert!(val.is_finite());
                assert_eq!(val, EXTENDED_PARAM_POOL[def.p[i] as usize]);
            }
        }

        // Geographic and unknown codes return None.
        for code in [0_u16, 4121, 4123, 4326, 3857, 32632, u16::MAX] {
            assert!(
                lookup_proj_params(code).is_none(),
                "expected None from lookup_proj_params({code})"
            );
        }
    }

    #[test]
    fn reverse_lookup_projected_round_trip() {
        let representative_codes = [
            2006_u16, // Tm (shifted, metres)
            2057,     // OmercB (shifted, metres)
            2085,     // Lcc1sp (shifted, metres)
            2171,     // ObliqueStere (shifted, metres)
            3165,     // Lcc2sp (shifted, metres)
            3349,     // Merc1sp (SHIFT_NONE, metres)
            3994,     // Merc2sp (SHIFT_NONE, metres)
            4087,     // Eqc (SHIFT_NONE, metres)
            6129,     // Tm (shifted, international feet)
            EXTENDED_PROJ_TABLE.first().unwrap().code,
            EXTENDED_PROJ_TABLE.last().unwrap().code,
        ];

        for code in representative_codes {
            let (model, _) = lookup_projected(code).expect("representative code must exist");
            let matched = reverse_lookup(&model)
                .unwrap_or_else(|| panic!("reverse_lookup failed for projected EPSG:{code}"));
            assert!(
                matched <= code,
                "reverse_lookup should return the lowest matching code (got {matched} for {code})"
            );
            let (matched_model, _) = lookup_projected(matched).expect("matched code must resolve");
            assert_eq!(matched_model, model);
        }

        // Unique projected definitions round-trip to their exact EPSG code.
        for code in [2006_u16, 2057, 2085, 2171, 3165, 3349, 3994, 4087, 6129] {
            let (model, _) = lookup_projected(code).unwrap();
            assert_eq!(reverse_lookup(&model), Some(code));
        }
    }

    #[test]
    fn reverse_lookup_geographic_round_trip() {
        for def in EXTENDED_GCS_TABLE {
            let model = lookup_geographic(def.code).expect("GCS code must exist");
            let matched = reverse_lookup(&model).unwrap_or_else(|| {
                panic!("reverse_lookup failed for geographic EPSG:{}", def.code)
            });
            assert!(
                matched <= def.code,
                "reverse_lookup should return lowest matching code (got {matched} for {})",
                def.code
            );
            assert_eq!(lookup_geographic(matched).as_ref(), Some(&model));
        }
    }

    #[test]
    fn reverse_lookup_unmatched_models_return_none() {
        assert_eq!(reverse_lookup(&CrsModel::Geographic), None);
        assert_eq!(reverse_lookup(&CrsModel::Epsg3857), None);
        assert_eq!(reverse_lookup(&CrsModel::WorldMercator), None);

        // Unshifted WGS84 UTM 32N lives in core EPSG_TABLE, not EXTENDED_PROJ_TABLE.
        let utm32n =
            CrsModel::TransverseMercator(TransverseMercator::utm(Ellipsoid::WGS84, 32, false));
        assert_eq!(reverse_lookup(&utm32n), None);

        // Synthetic datum-shifted geographic model not in EXTENDED_GCS_TABLE.
        let custom_helmert = HelmertTransform::position_vector(
            Ellipsoid::WGS84,
            [123.456, -789.012, 345.678],
            [0.11, -0.22, 0.33],
            1.234,
        );
        let custom_gcs = CrsModel::DatumShifted {
            inner: Box::new(CrsModel::Geographic),
            helmert: custom_helmert,
        };
        assert_eq!(reverse_lookup(&custom_gcs), None);

        // Synthetic datum-shifted projected model not in EXTENDED_PROJ_TABLE.
        let custom_proj = CrsModel::DatumShifted {
            inner: Box::new(utm32n),
            helmert: custom_helmert,
        };
        assert_eq!(reverse_lookup(&custom_proj), None);
    }

    #[test]
    fn extended_table_registry_counts_and_method_coverage() {
        // Expected snapshot for PROJ 9.8.1 / EPSG v12.029 (pinned in benches/requirements-epsg.txt).
        // Update these constants deliberately when bumping PROJ / EPSG versions (#1807).
        const EXPECTED_HEADER_VERSION: &str = "PROJ 9.8.1 / EPSG v12.029";
        const EXPECTED_PROJ_COUNT: usize = 842;
        const EXPECTED_GCS_COUNT: usize = 70;
        const EXPECTED_HELMERT_COUNT: usize = 85;
        const EXPECTED_CSV_ROWS: usize = 8208;

        let table_src = include_str!("epsg_extended_table.rs");
        let first_line = table_src.lines().next().unwrap_or_default();
        assert!(
            first_line.contains(EXPECTED_HEADER_VERSION),
            "epsg_extended_table.rs header `{first_line}` does not match expected `{EXPECTED_HEADER_VERSION}`; \
             update coverage expectations when intentionally bumping PROJ/EPSG"
        );

        assert_eq!(
            EXTENDED_PROJ_TABLE.len(),
            EXPECTED_PROJ_COUNT,
            "EXTENDED_PROJ_TABLE count drifted for {EXPECTED_HEADER_VERSION}"
        );
        assert_eq!(
            EXTENDED_GCS_TABLE.len(),
            EXPECTED_GCS_COUNT,
            "EXTENDED_GCS_TABLE count drifted for {EXPECTED_HEADER_VERSION}"
        );
        assert_eq!(
            EXTENDED_HELMERTS.len(),
            EXPECTED_HELMERT_COUNT,
            "EXTENDED_HELMERTS count drifted for {EXPECTED_HEADER_VERSION}"
        );

        let csv = include_str!("../tests/data/extended_epsg_reference.csv");
        let csv_rows = csv.lines().skip(1).filter(|l| !l.is_empty()).count();
        assert_eq!(
            csv_rows, EXPECTED_CSV_ROWS,
            "extended_epsg_reference.csv row count drifted for {EXPECTED_HEADER_VERSION}"
        );

        // Verify per-method counts and representative codes so silent generator filtering
        // regressions cannot drop a projection family unnoticed.
        let mut counts = [0usize; 17];
        for def in EXTENDED_PROJ_TABLE {
            counts[def.method as usize] += 1;
        }
        let expected_methods: &[(ExtMethod, usize, Option<u16>)] = &[
            (ExtMethod::Tm, 812, Some(2006)),
            (ExtMethod::Lcc2sp, 7, Some(3165)),
            (ExtMethod::Lcc1sp, 8, Some(2085)),
            (ExtMethod::Albers, 0, None),
            (ExtMethod::PolarTs, 0, None),
            (ExtMethod::PolarK, 0, None),
            (ExtMethod::Laea, 0, None),
            (ExtMethod::Sinusoidal, 0, None),
            (ExtMethod::Cea, 0, None),
            (ExtMethod::EqualEarth, 0, None),
            (ExtMethod::OmercA, 0, None),
            (ExtMethod::OmercB, 1, Some(2057)),
            (ExtMethod::Merc1sp, 2, Some(3349)),
            (ExtMethod::Merc2sp, 2, Some(3994)),
            (ExtMethod::Eqc, 3, Some(4087)),
            (ExtMethod::ObliqueStere, 7, Some(2171)),
            (ExtMethod::Somerc, 0, None),
        ];
        for &(method, expected_count, representative) in expected_methods {
            assert_eq!(
                counts[method as usize], expected_count,
                "unexpected count for {method:?} in EXTENDED_PROJ_TABLE"
            );
            if let Some(code) = representative {
                let (actual_method, _, _, _, _) = lookup_proj_params(code)
                    .unwrap_or_else(|| panic!("representative EPSG:{code} for {method:?} missing"));
                assert_eq!(actual_method, method);
            }
        }
    }
}
