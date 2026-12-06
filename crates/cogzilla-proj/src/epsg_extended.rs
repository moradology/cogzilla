//! Static lookup for datum-shifted projected and geographic EPSG CRSs (#1619).
//!
//! Backed by static Rust tables generated offline from PROJ's `proj.db` by
//! `benches/gen_epsg_table.py` (zero runtime SQLite or C dependencies).

use crate::crs::{CrsModel, build_projected_model_in_crs_units};
use crate::ellipsoid::{Ellipsoid, HelmertTransform};
use crate::epsg::unit_metres;
use crate::epsg_extended_table::{
    EXTENDED_ELLIPSOIDS, EXTENDED_GCS_TABLE, EXTENDED_HELMERTS, EXTENDED_PARAM_POOL,
    EXTENDED_PROJ_TABLE,
};

/// Sentinel `shift_idx` indicating no Helmert datum shift (WGS84-equivalent datum).
pub const SHIFT_NONE: u16 = u16::MAX;

/// Projection method tag for [`ExtendedProjDef`] (unified with [`crate::epsg_def::Method`]).
pub type ExtMethod = crate::epsg_def::Method;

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

    let inner = build_projected_model_in_crs_units(def.method, ellip, unit, &p);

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
mod tests;
