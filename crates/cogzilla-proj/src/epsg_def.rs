//! Pure data definitions for projected EPSG table entries (`Method`, `EpsgDef`, `unit_metres`).

/// Projection method of a table entry. The meaning of `EpsgDef::p` depends on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// `[lat0, lon0, k0, x0, y0]`
    Tm,
    /// `[lat1, lat2, lat0, lon0, x0, y0]`
    Lcc2sp,
    /// `[lat0, lon0, k0, x0, y0]`
    Lcc1sp,
    /// `[lat1, lat2, lat0, lon0, x0, y0]`
    Albers,
    /// `[lat_ts, lon0, x0, y0]`
    PolarTs,
    /// `[hemisphere (+1 or -1), k0, lon0, x0, y0]`
    PolarK,
    /// `[lat0, lon0, x0, y0]`
    Laea,
    /// `[lon0, x0, y0]`
    Sinusoidal,
    /// `[lat_ts, lon0, x0, y0]`
    Cea,
    /// `[lon0, x0, y0]`
    EqualEarth,
    /// Hotine Oblique Mercator Variant A (`+no_uoff`): `[lat0, lonc, alpha, gamma, k0, x0, y0]`
    OmercA,
    /// Hotine Oblique Mercator Variant B (center origin): `[lat0, lonc, alpha, gamma, k0, x0, y0]`
    OmercB,
}

/// One projected CRS. Angles are degrees; `x0`/`y0` are in the CRS's own units.
#[derive(Debug, Clone, Copy)]
pub struct EpsgDef {
    pub code: u16,
    pub method: Method,
    /// 0 metres, 1 international feet, 2 US survey feet.
    pub unit: u8,
    /// Semi-major axis and inverse flattening (0 for a sphere).
    pub a: f64,
    pub rf: f64,
    pub p: [f64; 7],
}

/// Metres per unit for a table unit id.
pub fn unit_metres(unit: u8) -> f64 {
    match unit {
        1 => 0.3048,
        2 => 1200.0 / 3937.0,
        _ => 1.0,
    }
}
