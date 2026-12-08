//! Closed-form ellipsoidal and spherical map projection kernels and 7-parameter Helmert datum
//! transforms.
//!
//! # Angle & Unit Conventions
//!
//! - **Constructors** (`new`, `new_1sp`, `new_2sp`, `utm`, `sjtsk`, etc.) accept angular
//!   parameters (`lon0_deg`, `lat0_deg`, standard parallels, azimuths) in **degrees** and false
//!   origins in the CRS's linear units (`unit` defaults to `1.0` metre).
//! - **Projection kernels (`forward` / `inverse`)** operate on geodetic `(lon, lat)` in
//!   **radians** and projected `(x, y)` in CRS linear units (with one exception: [`RotatedPole`]
//!   projects to/from rotated `(rlon_deg, rlat_deg)` in **degrees**, while its geodetic inputs
//!   and outputs are still in **radians**).
//! - **Domain / error behavior**: low-level kernels return `(f64::NAN, f64::NAN)` (or non-finite
//!   values) for non-finite or out-of-domain inputs. For a higher-level degree-based API that
//!   returns `Option<(f64, f64)>`, use [`crate::CrsModel::transform_point`].

mod conformal;
mod cylindrical;
mod equal_area;
mod geocentric;
mod geostationary;
mod helmert;
mod oblique;
mod pseudocylindrical;

pub use conformal::{LambertConformalConic, Mercator, PolarStereographic, TransverseMercator};
pub use cylindrical::Equirectangular;
pub use equal_area::{AlbersEqualArea, CylindricalEqualArea, LambertAzimuthalEqualArea};
pub use geostationary::{Geostationary, SweepAxis};
pub use helmert::HelmertTransform;
pub use oblique::{
    HotineObliqueMercator, HotineObliqueMercatorParams, Krovak, KrovakParams, ObliqueStereographic,
    RotatedPole, SwissObliqueMercator,
};
pub use pseudocylindrical::{EqualEarth, Mollweide, Sinusoidal};

/// Ellipsoid parameters for closed-form geodetic projections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ellipsoid {
    pub a: f64,
    pub f: f64,
    pub e: f64,
    pub e2: f64,
}

impl Ellipsoid {
    pub const WGS84: Self = Self::from_a_inv_f(6_378_137.0, 298.257_223_563);
    pub const GRS80: Self = Self::from_a_inv_f(6_378_137.0, 298.257_222_101);
    pub const AIRY_1830: Self = Self::from_a_inv_f(6_377_563.396, 299.324_964_6);
    pub const BESSEL_1841: Self = Self::from_a_inv_f(6_377_397.155, 299.152_812_8);
    pub const CLARKE_1866: Self = Self::from_a_inv_f(6_378_206.4, 294.978_698_213_898_2);
    pub const INTL_1924: Self = Self::from_a_inv_f(6_378_388.0, 297.0);
    pub const EVEREST_1830_RSO: Self = Self::from_a_inv_f(6_377_295.664, 300.8017);

    pub const fn from_a_inv_f(a: f64, inv_f: f64) -> Self {
        let f = 1.0 / inv_f;
        let e2 = f * (2.0 - f);
        // Const sqrt on the minimum supported Rust version. Start above the root and
        // stop when Newton's iteration can no longer decrease the estimate.
        let mut e = if e2 == 0.0 { 0.0 } else { f64::NAN };
        if e2 > 0.0 {
            e = 1.0;
            loop {
                let next = 0.5 * (e + e2 / e);
                if next >= e {
                    break;
                }
                e = next;
            }
        }
        Self { a, f, e, e2 }
    }

    /// A sphere of radius `r`.
    pub fn sphere(r: f64) -> Self {
        Self { a: r, f: 0.0, e: 0.0, e2: 0.0 }
    }

    /// Returns `true` if `r` is a plausible Earth sphere radius in metres (`6.35e6..=6.40e6`).
    #[inline]
    pub(crate) fn is_earth_sphere_radius(r: f64) -> bool {
        (6.35e6..=6.40e6).contains(&r)
    }

    /// Resolve a `(a, inv_f)` pair as either an Earth-radius sphere (`inv_f == 0.0`) or a
    /// WGS84/GRS80-compatible ellipsoid (`|a - WGS84.a| <= 1.0`, `|inv_f - 298.257223563| <= 0.01`).
    pub(crate) fn resolve_wgs84_or_sphere(
        a: f64,
        inv_f: f64,
        proj_label: &str,
    ) -> Result<Self, String> {
        if !a.is_finite() || a <= 0.0 || !inv_f.is_finite() || inv_f < 0.0 {
            return Err(format!("invalid ellipsoid (a={a}, 1/f={inv_f})"));
        }
        if inv_f == 0.0 {
            if !Self::is_earth_sphere_radius(a) {
                return Err(format!("sphere radius {a} m is outside Earth range"));
            }
            Ok(Self::sphere(a))
        } else if (a - Self::WGS84.a).abs() <= 1.0 && (inv_f - 298.257_223_563).abs() <= 0.01 {
            Ok(Self::new(a, inv_f))
        } else {
            Err(format!(
                "unsupported ellipsoid (a={a}, 1/f={inv_f}) for {proj_label}"
            ))
        }
    }

    pub fn new(a: f64, inv_f: f64) -> Self {
        if inv_f == 0.0 {
            return Self::sphere(a);
        }
        let f = 1.0 / inv_f;
        let e2 = f * (2.0 - f);
        Self {
            a,
            f,
            e: e2.sqrt(),
            e2,
        }
    }

    /// Approximate `(meters_per_deg_lon, meters_per_deg_lat)` on this ellipsoid at `lat_deg`.
    ///
    /// Uses the local prime-vertical and meridional radii of curvature so geographic degree
    /// pixel steps convert cleanly to ground metres for physically scaled terrain derivatives.
    /// Clamped away from exact poles (`±89.9°`) so longitudinal scaling stays strictly positive.
    #[inline]
    pub fn meters_per_degree(self, lat_deg: f64) -> (f64, f64) {
        let lat_rad = lat_deg.clamp(-89.9, 89.9).to_radians();
        let (sin_lat, cos_lat) = lat_rad.sin_cos();
        let denom_sq = (1.0 - self.e2 * sin_lat * sin_lat).max(1e-12);
        let denom = denom_sq.sqrt();
        let rad_per_deg = std::f64::consts::PI / 180.0;
        let m_lon = rad_per_deg * self.a * cos_lat / denom;
        let m_lat = rad_per_deg * self.a * (1.0 - self.e2) / (denom_sq * denom);
        (m_lon, m_lat)
    }
}

/// Wrap a longitude difference into `[-pi, pi]`, so a projection whose central
/// meridian is near the antimeridian still sees nearby points as nearby.
#[inline(always)]
fn wrap_dlon(dlon: f64) -> f64 {
    use std::f64::consts::{PI, TAU};
    if dlon > PI {
        dlon - TAU
    } else if dlon < -PI {
        dlon + TAU
    } else {
        dlon
    }
}

/// Ellipsoidal parallel scale factor `m(lat) = cos(lat) / sqrt(1 - e^2 sin^2(lat))`.
#[inline(always)]
fn conformal_m(e2: f64, lat: f64) -> f64 {
    let (s, c) = lat.sin_cos();
    c / (1.0 - e2 * s * s).sqrt()
}

/// Conformal colatitude parameter `t(lat) = tan(pi/4 - lat/2) / ((1 - e sin(lat)) / (1 + e sin(lat)))^(e/2)`.
#[inline(always)]
fn isometric_t(e: f64, lat: f64) -> f64 {
    let es = e * lat.sin();
    (std::f64::consts::FRAC_PI_4 - 0.5 * lat).tan() / ((1.0 - es) / (1.0 + es)).powf(0.5 * e)
}

/// Invert `isometric_t(e, lat) = t` for geodetic latitude `lat` (rad).
#[inline(always)]
fn lat_from_isometric_t(e: f64, t: f64) -> f64 {
    let mut lat = std::f64::consts::FRAC_PI_2 - 2.0 * t.atan();
    for _ in 0..7 {
        let es = e * lat.sin();
        lat = std::f64::consts::FRAC_PI_2
            - 2.0 * (t * ((1.0 - es) / (1.0 + es)).powf(0.5 * e)).atan();
    }
    lat
}

/// Evaluate `angle + sum_{i=0..4} coeffs[i] * sin(2 * (i + 1) * angle)`.
#[inline(always)]
fn eval_sin2_series(angle: f64, coeffs: &[f64; 4]) -> f64 {
    let mut acc = angle;
    for (i, &c) in coeffs.iter().enumerate() {
        acc += c * (2.0 * (i as f64 + 1.0) * angle).sin();
    }
    acc
}

/// Authalic `q` (Snyder 3-12). On a sphere it reduces to `2 sin(lat)`.
#[inline(always)]
fn authalic_q(e: f64, e2: f64, sin_lat: f64) -> f64 {
    if e < 1e-12 {
        return 2.0 * sin_lat;
    }
    let es = e * sin_lat;
    (1.0 - e2) * (sin_lat / (1.0 - es * es) - (1.0 / (2.0 * e)) * ((1.0 - es) / (1.0 + es)).ln())
}

/// Latitude whose authalic `q` is `q`, by Newton iteration from the spherical answer.
#[inline(always)]
fn lat_from_authalic_q(e: f64, e2: f64, q: f64, qp: f64) -> f64 {
    let mut lat = (q / qp).clamp(-1.0, 1.0).asin();
    if e < 1e-12 {
        return lat;
    }
    for _ in 0..6 {
        let (s, c) = lat.sin_cos();
        if c.abs() < 1e-12 {
            break;
        }
        let one_m = 1.0 - e2 * s * s;
        let step = (authalic_q(e, e2, s) - q) * one_m * one_m / ((1.0 - e2) * 2.0 * c);
        lat = (lat - step).clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
        if step.abs() < 1e-15 {
            break;
        }
    }
    lat
}

/// Krüger 4th-order third-flattening series for meridian distance:
/// returns `(rect_a, to_mu, from_mu)` where meridian arc length from the equator is
/// `M(lat) = rect_a * mu(lat)` and `mu(lat) = lat + Σ to_mu[i] * sin(2*(i+1)*lat)`.
/// On a sphere (`f == 0`), `rect_a == a` and both coefficient arrays are zero.
fn meridional_arc_series(ellip: Ellipsoid) -> (f64, [f64; 4], [f64; 4]) {
    let n = ellip.f / (2.0 - ellip.f);
    let (n2, n3, n4) = (n * n, n * n * n, n * n * n * n);
    let rect_a = (ellip.a / (1.0 + n)) * (1.0 + n2 / 4.0 + n4 / 64.0);
    let to_mu = [
        -1.5 * n + (9.0 / 16.0) * n3,
        (15.0 / 16.0) * n2 - (15.0 / 32.0) * n4,
        -(35.0 / 48.0) * n3,
        (315.0 / 512.0) * n4,
    ];
    let from_mu = [
        1.5 * n - (27.0 / 32.0) * n3,
        (21.0 / 16.0) * n2 - (55.0 / 32.0) * n4,
        (151.0 / 96.0) * n3,
        (1097.0 / 512.0) * n4,
    ];
    (rect_a, to_mu, from_mu)
}

/// Solve `asinh(tan(lat)) - e * atanh(e * sin(lat)) = psi` for geodetic latitude `lat` (rad).
#[inline(always)]
fn inverse_isometric_lat(psi: f64, e: f64) -> f64 {
    if !psi.is_finite() {
        return if psi.is_nan() {
            f64::NAN
        } else {
            psi.signum() * std::f64::consts::FRAC_PI_2
        };
    }
    if psi.abs() > 35.0 {
        return psi.signum() * std::f64::consts::FRAC_PI_2;
    }
    let mut lat = psi.sinh().atan();
    if e == 0.0 {
        return lat;
    }
    let e2 = e * e;
    for _ in 0..6 {
        let sin_lat = lat.sin();
        let cos_lat = lat.cos();
        if cos_lat.abs() < 1e-15 {
            break;
        }
        let f = lat.tan().asinh() - e * (e * sin_lat).atanh() - psi;
        let df = (1.0 - e2) / (cos_lat * (1.0 - e2 * sin_lat * sin_lat));
        let step = f / df;
        lat = (lat - step).clamp(-std::f64::consts::FRAC_PI_2 + 1e-15, std::f64::consts::FRAC_PI_2 - 1e-15);
        if step.abs() < 1e-13 {
            break;
        }
    }
    lat
}

#[cfg(test)]
mod tests;
