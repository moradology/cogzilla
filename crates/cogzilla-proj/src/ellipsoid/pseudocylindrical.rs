use super::{
    Ellipsoid, authalic_q, eval_sin2_series, lat_from_authalic_q, meridional_arc_series, wrap_dlon,
};

/// Sinusoidal (Sanson-Flamsteed), ellipsoidal or spherical. MODIS and VIIRS
/// land products use the spherical form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sinusoidal {
    pub a: f64,
    pub e2: f64,
    pub lon0: f64,
    /// Rectifying radius: meridian distance is `rect_a * mu`.
    pub rect_a: f64,
    /// Series taking geodetic latitude to rectifying latitude, and back.
    pub to_mu: [f64; 4],
    pub from_mu: [f64; 4],
    pub false_easting: f64,
    pub false_northing: f64,
    /// Metres per CRS linear unit (1.0 for metres). False origins are in CRS units.
    pub unit: f64,
}

impl Sinusoidal {
    pub fn new(ellip: Ellipsoid, lon0_deg: f64, false_easting: f64, false_northing: f64) -> Self {
        let (rect_a, to_mu, from_mu) = meridional_arc_series(ellip);
        Self {
            a: ellip.a,
            e2: ellip.e2,
            lon0: lon0_deg.to_radians(),
            rect_a,
            to_mu,
            from_mu,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Forward Sinusoidal projection: geodetic `(lon, lat)` in **radians** ->
    /// `(easting, northing)` in CRS linear units.
    ///
    /// Non-finite inputs produce non-finite outputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        let dlon = wrap_dlon(lon - self.lon0);
        let (s, c) = lat.sin_cos();
        let mu = eval_sin2_series(lat, &self.to_mu);
        let x = self.a * dlon * c / (1.0 - self.e2 * s * s).sqrt();
        let y = self.rect_a * mu;
        (
            self.false_easting + x / self.unit,
            self.false_northing + y / self.unit,
        )
    }

    /// Inverse Sinusoidal projection: `(easting, northing)` in CRS linear units ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside the sinusoidal lobe (`|Δlon| > π`, `|lat| > π/2`)
    /// or for non-finite inputs.
    pub fn inverse(&self, easting: f64, northing: f64) -> (f64, f64) {
        let x = (easting - self.false_easting) * self.unit;
        let y = (northing - self.false_northing) * self.unit;
        let mu = y / self.rect_a;
        if mu.abs() > std::f64::consts::FRAC_PI_2 + 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let lat = eval_sin2_series(mu, &self.from_mu);
        let (s, c) = lat.sin_cos();
        if c.abs() < 1e-12 {
            // The Sinusoidal lobe has zero width at ±90°; any nonzero x lies outside Earth.
            if x.abs() > 1e-6 {
                return (f64::NAN, f64::NAN);
            }
            return (self.lon0, lat);
        }
        let dlon = x * (1.0 - self.e2 * s * s).sqrt() / (self.a * c);
        // Outside the projection's lobe: the grid cell covers no part of the Earth.
        if dlon.abs() > std::f64::consts::PI + 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        (self.lon0 + dlon.clamp(-std::f64::consts::PI, std::f64::consts::PI), lat)
    }
}

/// Equal Earth pseudocylindrical equal-area projection (Šavrič et al., 2018; EPSG method 1078).
///
/// Covers `EPSG:8857` (Greenwich), `EPSG:8858` (Americas), and `EPSG:8859` (Asia-Pacific).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EqualEarth {
    pub a: f64,
    pub e: f64,
    pub e2: f64,
    pub lon0: f64,
    pub qp: f64,
    /// Authalic sphere radius `a * sqrt(qp / 2)`.
    pub rq: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    /// Metres per CRS linear unit (1.0 for metres). False origins are in CRS units.
    pub unit: f64,
}

impl EqualEarth {
    const A1: f64 = 1.340264;
    const A2: f64 = -0.081106;
    const A3: f64 = 0.000893;
    const A4: f64 = 0.003796;
    /// `sqrt(3) / 2`
    const M: f64 = 0.866_025_403_784_438_6;

    pub fn new(ellip: Ellipsoid, lon0_deg: f64, false_easting: f64, false_northing: f64) -> Self {
        let qp = authalic_q(ellip.e, ellip.e2, 1.0);
        let rq = ellip.a * (0.5 * qp).sqrt();
        Self {
            a: ellip.a,
            e: ellip.e,
            e2: ellip.e2,
            lon0: lon0_deg.to_radians(),
            qp,
            rq,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    #[inline(always)]
    fn poly(theta: f64) -> (f64, f64) {
        let t2 = theta * theta;
        let t6 = t2 * t2 * t2;
        let t8 = t6 * t2;
        (
            theta * (Self::A1 + Self::A2 * t2 + Self::A3 * t6 + Self::A4 * t8),
            Self::A1 + 3.0 * Self::A2 * t2 + 7.0 * Self::A3 * t6 + 9.0 * Self::A4 * t8,
        )
    }

    /// Forward Equal Earth projection: geodetic `(lon, lat)` in **radians** ->
    /// `(easting, northing)` in CRS linear units.
    ///
    /// Non-finite inputs produce non-finite outputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        let dlon = wrap_dlon(lon - self.lon0);
        let sin_b = (authalic_q(self.e, self.e2, lat.sin()) / self.qp).clamp(-1.0, 1.0);
        let theta = (Self::M * sin_b).asin();
        let (p, dp) = Self::poly(theta);
        let x = self.rq * dlon * theta.cos() / (Self::M * dp);
        let y = self.rq * p;
        (
            self.false_easting + x / self.unit,
            self.false_northing + y / self.unit,
        )
    }

    /// Inverse Equal Earth projection: `(easting, northing)` in CRS linear units ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside the Equal Earth lobe or for non-finite inputs.
    pub fn inverse(&self, easting: f64, northing: f64) -> (f64, f64) {
        let x = (easting - self.false_easting) * self.unit / self.rq;
        let y = (northing - self.false_northing) * self.unit / self.rq;
        // Maximum |y| at the poles (theta = asin(sqrt(3)/2) = pi/3).
        const THETA_MAX: f64 = std::f64::consts::FRAC_PI_3;
        let (y_max, _) = Self::poly(THETA_MAX);
        if y.abs() > y_max * (1.0 + 1e-9) {
            return (f64::NAN, f64::NAN);
        }
        let y_clamped = y.clamp(-y_max, y_max);
        let mut theta = (y_clamped / Self::A1).clamp(-THETA_MAX, THETA_MAX);
        for _ in 0..10 {
            let (p, dp) = Self::poly(theta);
            let dt = (p - y_clamped) / dp;
            theta -= dt;
            if dt.abs() < 1e-13 {
                break;
            }
        }
        theta = theta.clamp(-THETA_MAX, THETA_MAX);
        let (_, df) = Self::poly(theta);
        let dlon = x * (Self::M * df) / theta.cos();
        if dlon.abs() > std::f64::consts::PI + 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let sin_b = (theta.sin() / Self::M).clamp(-1.0, 1.0);
        let lat = lat_from_authalic_q(self.e, self.e2, self.qp * sin_b, self.qp);
        (self.lon0 + dlon, lat)
    }
}

/// Mollweide pseudocylindrical equal-area projection (`+proj=moll`, `ESRI:54009`).
///
/// Matches PROJ's spherical Mollweide formulation (`src/projections/moll.cpp`), which uses
/// the ellipsoid's semi-major axis `a` as the sphere radius `R`. Used by GHSL global
/// population/settlement rasters and global equal-area datasets (`ESRI:54009`, World Mollweide).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mollweide {
    /// Sphere radius / semi-major axis in metres (`6_378_137.0` for WGS84 / `ESRI:54009`).
    pub a: f64,
    /// Central meridian in **radians**.
    pub lon0: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    /// Metres per CRS linear unit (1.0 for metres). False origins are in CRS units.
    pub unit: f64,
}

impl Mollweide {
    /// `2 * sqrt(2) / pi`
    const C_X: f64 = 2.0 * std::f64::consts::SQRT_2 / std::f64::consts::PI;
    /// `sqrt(2)`
    const C_Y: f64 = std::f64::consts::SQRT_2;

    pub fn new(ellip: Ellipsoid, lon0_deg: f64, false_easting: f64, false_northing: f64) -> Self {
        Self {
            a: ellip.a,
            lon0: lon0_deg.to_radians(),
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Forward Mollweide projection: geodetic `(lon, lat)` in **radians** ->
    /// `(easting, northing)` in CRS linear units.
    ///
    /// Non-finite inputs or latitudes outside `[-π/2, π/2]` produce `(f64::NAN, f64::NAN)`.
    /// At the exact poles (`|lat| == π/2`), `θ = ±π/2`, yielding `x = 0` and `y = ±√2 R`.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        if !lon.is_finite() || !lat.is_finite() || lat.abs() > std::f64::consts::FRAC_PI_2 + 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let dlon = wrap_dlon(lon - self.lon0);
        let lat_abs = lat.abs();
        let delta = (std::f64::consts::FRAC_PI_2 - lat_abs).max(0.0);
        if delta == 0.0 {
            let y = self.a * Self::C_Y * lat.signum();
            return (self.false_easting, self.false_northing + y / self.unit);
        }

        let (sin_t, cos_t) = if lat_abs > 1.4 {
            // Near ±π/2, solve the cancellation-free complementary equation:
            //   2*eps - sin(2*eps) = 2*pi*sin^2(delta/2),  where theta = sign*(pi/2 - eps).
            let half_delta_sin = (0.5 * delta).sin();
            let rhs = 2.0 * std::f64::consts::PI * half_delta_sin * half_delta_sin;
            let mut eps = (0.75 * rhs).cbrt();
            for _ in 0..20 {
                let u = 2.0 * eps;
                let f = if u < 1e-2 {
                    let u2 = u * u;
                    u * u2
                        * (1.0 / 6.0 - u2 * (1.0 / 120.0 - u2 * (1.0 / 5040.0 - u2 / 362_880.0)))
                } else {
                    u - u.sin()
                };
                let s_eps = eps.sin();
                let df = 4.0 * s_eps * s_eps;
                if df == 0.0 {
                    break;
                }
                let deps = (f - rhs) / df;
                eps -= deps;
                if deps.abs() <= 1e-15 * eps.max(1e-15) {
                    break;
                }
            }
            eps = eps.clamp(0.0, std::f64::consts::FRAC_PI_2);
            let (sin_e, cos_e) = eps.sin_cos();
            (lat.signum() * cos_e, sin_e)
        } else {
            // Solve 2*theta + sin(2*theta) = pi * sin(lat) via Newton-Raphson.
            let k = std::f64::consts::PI * lat.sin();
            let mut theta = lat;
            for _ in 0..20 {
                let two_theta = 2.0 * theta;
                let (s2, c2) = two_theta.sin_cos();
                let denom = 1.0 + c2;
                if denom.abs() < 1e-15 {
                    break;
                }
                let dtheta = (two_theta + s2 - k) / (2.0 * denom);
                theta -= dtheta;
                if dtheta.abs() < 1e-14 {
                    break;
                }
            }
            theta = theta.clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
            theta.sin_cos()
        };

        let x = self.a * Self::C_X * dlon * cos_t;
        let y = self.a * Self::C_Y * sin_t;
        (
            self.false_easting + x / self.unit,
            self.false_northing + y / self.unit,
        )
    }

    /// Inverse Mollweide projection: `(easting, northing)` in CRS linear units ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside the Mollweide ellipse (`|y| > √2 R` or
    /// `|Δlon| > π`) or for non-finite inputs.
    pub fn inverse(&self, easting: f64, northing: f64) -> (f64, f64) {
        if !easting.is_finite() || !northing.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let x = (easting - self.false_easting) * self.unit;
        let y = (northing - self.false_northing) * self.unit;
        let sin_t = y / (self.a * Self::C_Y);
        if sin_t.abs() > 1.0 + 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let theta = sin_t.clamp(-1.0, 1.0).asin();
        let cos_t = theta.cos();
        if cos_t.abs() < 1e-12 {
            // The Mollweide ellipse collapses to a point at ±90°; any nonzero x lies outside Earth.
            if x.abs() > 1e-6 {
                return (f64::NAN, f64::NAN);
            }
            return (self.lon0, theta.signum() * std::f64::consts::FRAC_PI_2);
        }
        let dlon = x / (self.a * Self::C_X * cos_t);
        if dlon.abs() > std::f64::consts::PI + 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let sin_lat = ((2.0 * theta + (2.0 * theta).sin()) / std::f64::consts::PI).clamp(-1.0, 1.0);
        (self.lon0 + dlon, sin_lat.asin())
    }
}
