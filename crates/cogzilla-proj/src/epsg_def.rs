//! Pure data definitions for projected EPSG table entries (`Method`, `EpsgDef`, `unit_metres`).

/// Projection method of a table entry. The meaning of `EpsgDef::p` depends on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Method {
    /// `[lat0, lon0, k0, x0, y0]`
    Tm = 0,
    /// `[lat1, lat2, lat0, lon0, x0, y0]`
    Lcc2sp = 1,
    /// `[lat0, lon0, k0, x0, y0]`
    Lcc1sp = 2,
    /// `[lat1, lat2, lat0, lon0, x0, y0]`
    Albers = 3,
    /// `[lat_ts, lon0, x0, y0]`
    PolarTs = 4,
    /// `[hemisphere (+1 or -1), k0, lon0, x0, y0]`
    PolarK = 5,
    /// `[lat0, lon0, x0, y0]`
    Laea = 6,
    /// `[lon0, x0, y0]`
    Sinusoidal = 7,
    /// `[lat_ts, lon0, x0, y0]`
    Cea = 8,
    /// `[lon0, x0, y0]`
    EqualEarth = 9,
    /// Hotine Oblique Mercator Variant A (`+no_uoff`): `[lat0, lonc, alpha, gamma, k0, x0, y0]`
    OmercA = 10,
    /// Hotine Oblique Mercator Variant B (center origin): `[lat0, lonc, alpha, gamma, k0, x0, y0]`
    OmercB = 11,
    /// Mercator (variant A / 1SP): `[lon0, k0, x0, y0]`
    Merc1sp = 12,
    /// Mercator (variant B / 2SP): `[lat_ts, lon0, x0, y0]`
    Merc2sp = 13,
    /// Equidistant Cylindrical / Plate Carrée: `[lat0, lat_ts, lon0, x0, y0]`
    Eqc = 14,
    /// Oblique Stereographic: `[lat0, lon0, k0, x0, y0]`
    ObliqueStere = 15,
    /// Swiss Oblique Mercator: `[lat0, lon0, x0, y0]`
    Somerc = 16,
}

impl Method {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Tm,
            1 => Self::Lcc2sp,
            2 => Self::Lcc1sp,
            3 => Self::Albers,
            4 => Self::PolarTs,
            5 => Self::PolarK,
            6 => Self::Laea,
            7 => Self::Sinusoidal,
            8 => Self::Cea,
            9 => Self::EqualEarth,
            10 => Self::OmercA,
            11 => Self::OmercB,
            12 => Self::Merc1sp,
            13 => Self::Merc2sp,
            14 => Self::Eqc,
            15 => Self::ObliqueStere,
            _ => Self::Somerc,
        }
    }
}

/// Compact static representation of an [`EpsgDef`] (18 bytes vs 80 bytes, #1328).
///
/// `meta` packs `(method as u8) | (unit << 4) | (ellipsoid_idx << 6)`.
#[derive(Debug, Clone, Copy)]
pub struct CompactEpsgDef {
    pub code: u16,
    pub p: [u16; 7],
    pub meta: u8,
}

impl CompactEpsgDef {
    #[inline]
    pub const fn new(code: u16, method: Method, unit: u8, ell_idx: u8, p: [u16; 7]) -> Self {
        assert!((method as u8) < 16, "CompactEpsgDef packs method in 4 bits");
        Self {
            code,
            p,
            meta: (method as u8) | ((unit & 0x3) << 4) | ((ell_idx & 0x3) << 6),
        }
    }

    #[inline]
    pub const fn method(self) -> Method {
        Method::from_u8(self.meta & 0x0F)
    }

    #[inline]
    pub const fn unit(self) -> u8 {
        (self.meta >> 4) & 0x03
    }

    #[inline]
    pub const fn ellipsoid_idx(self) -> usize {
        ((self.meta >> 6) & 0x03) as usize
    }

    #[inline]
    pub fn expand(self, ellipsoids: &[(f64, f64)], params: &[f64]) -> EpsgDef {
        let (a, rf) = ellipsoids[self.ellipsoid_idx()];
        EpsgDef {
            code: self.code,
            method: self.method(),
            unit: self.unit(),
            a,
            rf,
            p: [
                params[self.p[0] as usize],
                params[self.p[1] as usize],
                params[self.p[2] as usize],
                params[self.p[3] as usize],
                params[self.p[4] as usize],
                params[self.p[5] as usize],
                params[self.p[6] as usize],
            ],
        }
    }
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
