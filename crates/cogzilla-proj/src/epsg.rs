//! Lookup of projected EPSG codes in the generated table.

use crate::crs::CrsModel;
use crate::ellipsoid::{
    AlbersEqualArea, CylindricalEqualArea, Ellipsoid, EqualEarth, LambertAzimuthalEqualArea,
    LambertConformalConic, PolarStereographic, Sinusoidal, TransverseMercator,
};
use crate::epsg_table::EPSG_TABLE;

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
    pub p: [f64; 6],
}

/// Metres per unit for a table unit id.
pub fn unit_metres(unit: u8) -> f64 {
    match unit {
        1 => 0.3048,
        2 => 1200.0 / 3937.0,
        _ => 1.0,
    }
}

impl EpsgDef {
    pub fn to_model(&self) -> CrsModel {
        let ellip = Ellipsoid::new(self.a, self.rf);
        let unit = unit_metres(self.unit);
        let p = &self.p;
        match self.method {
            Method::Tm => {
                let mut m = TransverseMercator::new(ellip, p[1], p[0], p[2], p[3], p[4]);
                m.unit = unit;
                CrsModel::TransverseMercator(m)
            }
            Method::Lcc2sp => {
                let mut m = LambertConformalConic::new_2sp(ellip, p[0], p[1], p[2], p[3], p[4], p[5]);
                m.unit = unit;
                CrsModel::LambertConformalConic(m)
            }
            Method::Lcc1sp => {
                let mut m = LambertConformalConic::new_1sp(ellip, p[0], p[1], p[2], p[3], p[4]);
                m.unit = unit;
                CrsModel::LambertConformalConic(m)
            }
            Method::Albers => {
                let mut m = AlbersEqualArea::new(ellip, p[0], p[1], p[2], p[3], p[4], p[5]);
                m.unit = unit;
                CrsModel::Albers(m)
            }
            Method::PolarTs => {
                let mut m = PolarStereographic::new(ellip, p[0], p[1], p[2], p[3]);
                m.unit = unit;
                CrsModel::PolarStereographic(m)
            }
            Method::PolarK => {
                let mut m =
                    PolarStereographic::new_pole_scale(ellip, p[0] < 0.0, p[1], p[2], p[3], p[4]);
                m.unit = unit;
                CrsModel::PolarStereographic(m)
            }
            Method::Laea => {
                let mut m = LambertAzimuthalEqualArea::new(ellip, p[0], p[1], p[2], p[3]);
                m.unit = unit;
                CrsModel::Laea(m)
            }
            Method::Sinusoidal => {
                let mut m = Sinusoidal::new(ellip, p[0], p[1], p[2]);
                m.unit = unit;
                CrsModel::Sinusoidal(m)
            }
            Method::Cea => {
                let mut m = CylindricalEqualArea::new(ellip, p[0], p[1], p[2], p[3]);
                m.unit = unit;
                CrsModel::CylindricalEqualArea(m)
            }
            Method::EqualEarth => {
                let mut m = EqualEarth::new(ellip, p[0], p[1], p[2]);
                m.unit = unit;
                CrsModel::EqualEarth(m)
            }
        }
    }
}

/// The table entry for a projected EPSG code, if cogzilla can place it.
pub fn lookup(code: u16) -> Option<&'static EpsgDef> {
    EPSG_TABLE
        .binary_search_by_key(&code, |d| d.code)
        .ok()
        .map(|i| &EPSG_TABLE[i])
}

/// Resolve the WGS84 UTM or Polar Stereographic (UPS) EPSG code for a geographic `(lon, lat)`
/// center in degrees, honoring MGRS Norway (`32V`) and Svalbard (`31X`/`33X`/`35X`/`37X`)
/// exceptions as well as polar UPS North (`EPSG:32661`, `lat >= 84°`) and UPS South
/// (`EPSG:32761`, `lat < -80°`).
///
/// Returns `None` for non-finite coordinates, latitudes outside `[-90°, 90°]`, or longitudes
/// outside `[-720°, +720°]`.
pub fn auto_utm_epsg(lon: f64, lat: f64) -> Option<u16> {
    if !lat.is_finite() || !(-90.0..=90.0).contains(&lat) {
        return None;
    }
    let norm_lon = crate::normalize_geographic_lon(lon)?;
    // Wrap +180.0 into [-180.0, 180.0) so antimeridian resolves to Zone 1 instead of Zone 61.
    let lon = if norm_lon >= 180.0 {
        norm_lon - 360.0
    } else {
        norm_lon
    };
    if lat >= 84.0 {
        return Some(32661);
    }
    if lat < -80.0 {
        return Some(32761);
    }
    let mut zone = (((lon + 180.0) / 6.0).floor() as i32 + 1).clamp(1, 60) as u16;
    if (56.0..64.0).contains(&lat) && (3.0..12.0).contains(&lon) {
        zone = 32;
    } else if (72.0..84.0).contains(&lat) {
        if (0.0..9.0).contains(&lon) {
            zone = 31;
        } else if (9.0..21.0).contains(&lon) {
            zone = 33;
        } else if (21.0..33.0).contains(&lon) {
            zone = 35;
        } else if (33.0..42.0).contains(&lon) {
            zone = 37;
        }
    }
    let base = if lat >= 0.0 { 32600 } else { 32700 };
    Some(base + zone)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_utm_resolves_standard_zones_mgrs_exceptions_and_polar_ups() {
        // Standard northern & southern hemisphere UTM zones
        assert_eq!(auto_utm_epsg(-122.33, 47.61), Some(32610)); // Seattle -> 10N
        assert_eq!(auto_utm_epsg(151.21, -33.87), Some(32756)); // Sydney -> 56S
        assert_eq!(auto_utm_epsg(0.0, 0.0), Some(32631)); // Equator/Prime Meridian -> 31N
        assert_eq!(auto_utm_epsg(-0.001, -0.001), Some(32730)); // Just west/south -> 30S

        // Antimeridian wrapping: +180 wraps to -180 (Zone 1)
        assert_eq!(auto_utm_epsg(180.0, 10.0), Some(32601));
        assert_eq!(auto_utm_epsg(-180.0, 10.0), Some(32601));
        assert_eq!(auto_utm_epsg(540.0, -10.0), Some(32701));
        assert_eq!(auto_utm_epsg(179.9, -10.0), Some(32760));

        // Norway 32V exception: 56 <= lat < 64 && 3 <= lon < 12 -> 32632
        assert_eq!(auto_utm_epsg(5.0, 60.0), Some(32632));
        assert_eq!(auto_utm_epsg(3.0, 60.0), Some(32632));
        assert_eq!(auto_utm_epsg(2.99, 60.0), Some(32631));
        assert_eq!(auto_utm_epsg(12.0, 60.0), Some(32633));

        // Svalbard 31X/33X/35X/37X exceptions: 72 <= lat < 84
        assert_eq!(auto_utm_epsg(5.0, 78.0), Some(32631));
        assert_eq!(auto_utm_epsg(15.0, 78.0), Some(32633));
        assert_eq!(auto_utm_epsg(25.0, 78.0), Some(32635));
        assert_eq!(auto_utm_epsg(35.0, 78.0), Some(32637));

        // Polar UPS North (lat >= 84) & South (lat < -80)
        assert_eq!(auto_utm_epsg(0.0, 85.0), Some(32661));
        assert_eq!(auto_utm_epsg(0.0, 84.0), Some(32661));
        assert_eq!(auto_utm_epsg(0.0, -85.0), Some(32761));
        assert_eq!(auto_utm_epsg(0.0, -80.001), Some(32761));
        assert_eq!(auto_utm_epsg(0.0, -80.0), Some(32731));

        // Invalid inputs
        assert_eq!(auto_utm_epsg(f64::NAN, 0.0), None);
        assert_eq!(auto_utm_epsg(0.0, 90.1), None);
        assert_eq!(auto_utm_epsg(0.0, -90.1), None);
        assert_eq!(auto_utm_epsg(900.0, 0.0), None);

        // Round-trip through CrsModel::from_epsg for all 122 codes at their domain centers
        for code in (32601..=32661).chain(32701..=32761) {
            let model = CrsModel::from_epsg(code)
                .unwrap_or_else(|e| panic!("EPSG:{code} failed CrsModel::from_epsg: {e}"));
            let zone = code % 100;
            let (lon, lat) = if zone == 61 {
                (0.0, if code == 32661 { 85.0 } else { -85.0 })
            } else {
                let cm = -183.0 + f64::from(zone) * 6.0;
                (cm, if code >= 32700 { -45.0 } else { 45.0 })
            };
            let (x, y) = model.from_lonlat_deg(lon, lat);
            assert!(x.is_finite() && y.is_finite(), "EPSG:{code} produced non-finite coords");
            let (rlon, rlat) = model.to_lonlat_deg(x, y);
            assert!((rlon - lon).abs() < 1e-6 && (rlat - lat).abs() < 1e-6);
        }
    }
}
