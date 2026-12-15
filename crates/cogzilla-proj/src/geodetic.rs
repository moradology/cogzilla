//! Axis-typed trigonometry for lattices with shared rows and columns.
use crate::Ellipsoid;

#[derive(Debug, Copy, Clone)]
pub struct LonSinCos((f64, f64));
#[derive(Debug, Copy, Clone)]
pub struct LatSinCos((f64, f64));

impl LonSinCos {
    pub fn from_degrees(lon: f64) -> Self {
        Self(lon.to_radians().sin_cos())
    }
}
impl LatSinCos {
    pub fn from_degrees(lat: f64) -> Self {
        Self(lat.to_radians().sin_cos())
    }
}

/// Precomputed longitude and latitude, in geodetic order.
///
/// ```compile_fail
/// use cogzilla_proj::{GeodeticTrig, LatSinCos, LonSinCos};
/// GeodeticTrig::new(LatSinCos::from_degrees(45.), LonSinCos::from_degrees(7.));
/// ```
#[derive(Debug, Copy, Clone)]
pub struct GeodeticTrig {
    lon: LonSinCos,
    lat: LatSinCos,
}

impl GeodeticTrig {
    pub fn new(lon: LonSinCos, lat: LatSinCos) -> Self {
        Self { lon, lat }
    }
}

/// Axis-safe adapter for the tuple-based upstream ECEF API.
pub trait EllipsoidTrigExt {
    fn geodetic_trig_to_ecef(&self, angles: GeodeticTrig, height_m: f64) -> [f64; 3];
}

impl EllipsoidTrigExt for Ellipsoid {
    #[inline]
    fn geodetic_trig_to_ecef(&self, angles: GeodeticTrig, height_m: f64) -> [f64; 3] {
        self.geodetic_sin_cos_to_ecef(angles.lon.0, angles.lat.0, height_m)
    }
}
