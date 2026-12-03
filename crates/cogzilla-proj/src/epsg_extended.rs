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
