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

/// Krüger 4th-order Transverse Mercator (exact to < 5 nm across UTM zones, matching PROJ).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransverseMercator {
    pub lon0: f64,
    pub k0: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    pub e: f64,
    pub rect_a: f64,
    pub alpha: [f64; 4],
    pub beta: [f64; 4],
    pub delta: [f64; 4],
    pub m0: f64,
    /// Metres per CRS linear unit (1.0 for metres). False origins are in CRS units.
    pub unit: f64,
}

impl TransverseMercator {
    pub fn new(
        ellip: Ellipsoid,
        lon0_deg: f64,
        lat0_deg: f64,
        k0: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let n = ellip.f / (2.0 - ellip.f);
        let n2 = n * n;
        let n3 = n2 * n;
        let n4 = n2 * n2;

        let rect_a = (ellip.a / (1.0 + n)) * (1.0 + n2 / 4.0 + n4 / 64.0);
        let alpha = [
            0.5 * n - (2.0 / 3.0) * n2 + (5.0 / 16.0) * n3 + (41.0 / 180.0) * n4,
            (13.0 / 48.0) * n2 - (3.0 / 5.0) * n3 + (557.0 / 1440.0) * n4,
            (61.0 / 240.0) * n3 - (103.0 / 140.0) * n4,
            (49561.0 / 161280.0) * n4,
        ];
        let beta = [
            0.5 * n - (2.0 / 3.0) * n2 + (37.0 / 96.0) * n3 - (1.0 / 360.0) * n4,
            (1.0 / 48.0) * n2 + (1.0 / 15.0) * n3 - (437.0 / 1440.0) * n4,
            (17.0 / 480.0) * n3 - (37.0 / 840.0) * n4,
            (4397.0 / 161280.0) * n4,
        ];
        let delta = [
            2.0 * n - (2.0 / 3.0) * n2 - 2.0 * n3 + (116.0 / 45.0) * n4,
            (7.0 / 3.0) * n2 - (8.0 / 5.0) * n3 - (227.0 / 45.0) * n4,
            (56.0 / 15.0) * n3 - (136.0 / 35.0) * n4,
            (4279.0 / 630.0) * n4,
        ];

        let mut tm = Self {
            lon0: lon0_deg.to_radians(),
            k0,
            false_easting,
            false_northing,
            e: ellip.e,
            rect_a,
            alpha,
            beta,
            delta,
            m0: 0.0,
            unit: 1.0,
        };
        if lat0_deg != 0.0 {
            // Some national grids put the origin at a pole, outside the range
            // forward() accepts, so the origin's northing skips the domain check.
            let (_, n0) = tm.forward_unchecked(0.0, lat0_deg.to_radians());
            tm.m0 = n0;
        }
        tm
    }

    pub fn utm(ellip: Ellipsoid, zone: u8, south: bool) -> Self {
        let lon0_deg = (zone as f64) * 6.0 - 183.0;
        let fn_m = if south { 10_000_000.0 } else { 0.0 };
        Self::new(ellip, lon0_deg, 0.0, 0.9996, 500_000.0, fn_m)
    }

    #[inline(always)]
    fn forward_raw(&self, lon: f64, lat: f64) -> (f64, f64) {
        let dlon = wrap_dlon(lon - self.lon0);
        // Outside valid Transverse Mercator domain (~75 deg from central meridian)
        if dlon.abs() > 1.32 || lat.abs() > 1.56 {
            return (f64::NAN, f64::NAN);
        }
        self.forward_unchecked(dlon, lat)
    }

    /// The series itself, with no domain check. `dlon` is relative to `lon0`.
    #[inline(always)]
    fn forward_unchecked(&self, dlon: f64, lat: f64) -> (f64, f64) {
        let sin_lat = lat.sin();
        let t = (lat.tan().asinh() - self.e * (self.e * sin_lat).atanh()).sinh();
        let xi_p = t.atan2(dlon.cos());
        let cos_dlon = dlon.cos();
        let eta_p = (dlon.sin() / (t * t + cos_dlon * cos_dlon).sqrt()).asinh();

        let mut xi = xi_p;
        let mut eta = eta_p;
        for (idx, &a) in self.alpha.iter().enumerate() {
            let j = (2 * (idx + 1)) as f64;
            let (s_xi, c_xi) = (j * xi_p).sin_cos();
            let s_eta = (j * eta_p).sinh();
            let c_eta = (j * eta_p).cosh();
            xi += a * s_xi * c_eta;
            eta += a * c_xi * s_eta;
        }
        (self.k0 * self.rect_a * eta, self.k0 * self.rect_a * xi)
    }

    /// Forward Krüger 4th-order Transverse Mercator projection: geodetic `(lon, lat)` in
    /// **radians** -> `(easting, northing)` in CRS linear units.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside the valid domain (`|Δlon| > 1.32 rad` / ~75.6°
    /// from the central meridian, `|lat| > 1.56 rad`, or non-finite inputs).
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        let (x, y) = self.forward_raw(lon, lat);
        (
            self.false_easting + x / self.unit,
            self.false_northing + (y - self.m0) / self.unit,
        )
    }

    /// Exact Krüger 4th-order inverse projection: `(easting, northing)` in CRS linear units ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Non-finite inputs produce non-finite outputs.
    pub fn inverse(&self, easting: f64, northing: f64) -> (f64, f64) {
        let xi = ((northing - self.false_northing) * self.unit + self.m0) / (self.k0 * self.rect_a);
        let eta = (easting - self.false_easting) * self.unit / (self.k0 * self.rect_a);
        let mut xi_p = xi;
        let mut eta_p = eta;
        for (idx, &b) in self.beta.iter().enumerate() {
            let j = (2 * (idx + 1)) as f64;
            let (s_xi, c_xi) = (j * xi).sin_cos();
            let s_eta = (j * eta).sinh();
            let c_eta = (j * eta).cosh();
            xi_p -= b * s_xi * c_eta;
            eta_p -= b * c_xi * s_eta;
        }
        let chi = (xi_p.sin() / eta_p.cosh()).asin();
        let lat = eval_sin2_series(chi, &self.delta);
        let lon = self.lon0 + eta_p.sinh().atan2(xi_p.cos());
        (lon, lat)
    }
}

/// Ellipsoidal Albers Equal-Area Conic projection (e.g. EPSG:5070 CONUS Albers).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbersEqualArea {
    pub a: f64,
    pub e: f64,
    pub e2: f64,
    pub lon0: f64,
    pub n: f64,
    pub c: f64,
    pub rho0: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    /// Metres per CRS linear unit (1.0 for metres). False origins are in CRS units.
    pub unit: f64,
}

impl AlbersEqualArea {
    pub fn new(
        ellip: Ellipsoid,
        lat1_deg: f64,
        lat2_deg: f64,
        lat0_deg: f64,
        lon0_deg: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let lat1 = lat1_deg.to_radians();
        let lat2 = lat2_deg.to_radians();
        let lat0 = lat0_deg.to_radians();
        let lon0 = lon0_deg.to_radians();

        let m1 = conformal_m(ellip.e2, lat1);
        let m2 = conformal_m(ellip.e2, lat2);
        let q1 = authalic_q(ellip.e, ellip.e2, lat1.sin());
        let q2 = authalic_q(ellip.e, ellip.e2, lat2.sin());
        let q0 = authalic_q(ellip.e, ellip.e2, lat0.sin());

        let raw_n = if (lat1 - lat2).abs() < 1e-10 {
            lat1.sin()
        } else {
            (m1 * m1 - m2 * m2) / (q2 - q1)
        };
        let n = if raw_n.abs() < 1e-10 { 1e-10 } else { raw_n };
        let c = m1 * m1 + n * q1;
        let rho0 = ellip.a * (c - n * q0).max(0.0).sqrt() / n;

        Self {
            a: ellip.a,
            e: ellip.e,
            e2: ellip.e2,
            lon0,
            n,
            c,
            rho0,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Forward Albers Equal-Area Conic projection: geodetic `(lon, lat)` in **radians** ->
    /// `(easting, northing)` in CRS linear units.
    ///
    /// Returns `(f64::NAN, f64::NAN)` for non-finite inputs or points outside the cone's real
    /// domain.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        let q = authalic_q(self.e, self.e2, lat.sin());
        let rho = self.a * (self.c - self.n * q).max(0.0).sqrt() / self.n;
        let theta = self.n * wrap_dlon(lon - self.lon0);
        let (st, ct) = theta.sin_cos();
        (
            self.false_easting + rho * st / self.unit,
            self.false_northing + (self.rho0 - rho * ct) / self.unit,
        )
    }

    /// Inverse Albers Equal-Area Conic projection: `(easting, northing)` in CRS linear units ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside the projection's valid domain or for non-finite
    /// inputs.
    pub fn inverse(&self, easting: f64, northing: f64) -> (f64, f64) {
        let dx = (easting - self.false_easting) * self.unit;
        let dy = self.rho0 - (northing - self.false_northing) * self.unit;
        let sign = if self.n >= 0.0 { 1.0 } else { -1.0 };
        let rho = (dx * dx + dy * dy).sqrt();
        let theta = (sign * dx).atan2(sign * dy);
        let dlon = theta / self.n;
        if !dlon.is_finite() || dlon.abs() > std::f64::consts::PI + 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let lon = self.lon0 + dlon;
        let q = (self.c - (rho * self.n / self.a).powi(2)) / self.n;
        let qp = authalic_q(self.e, self.e2, 1.0);
        if !q.is_finite() || q.abs() > qp + 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let lat = lat_from_authalic_q(self.e, self.e2, q, qp);
        (lon, lat)
    }
}

/// Ellipsoidal Lambert Conformal Conic (1SP and 2SP, e.g. EPSG:2154 Lambert-93).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LambertConformalConic {
    pub a: f64,
    pub e: f64,
    pub lon0: f64,
    pub n: f64,
    pub f_const: f64,
    pub rho0: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    /// Metres per CRS linear unit (1.0 for metres). False origins are in CRS units.
    pub unit: f64,
}

impl LambertConformalConic {
    pub fn new_2sp(
        ellip: Ellipsoid,
        lat1_deg: f64,
        lat2_deg: f64,
        lat0_deg: f64,
        lon0_deg: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let lat1 = lat1_deg.to_radians();
        let lat2 = lat2_deg.to_radians();
        let lat0 = lat0_deg.to_radians();
        let lon0 = lon0_deg.to_radians();

        let m1 = conformal_m(ellip.e2, lat1);
        let m2 = conformal_m(ellip.e2, lat2);
        let t1 = isometric_t(ellip.e, lat1);
        let t2 = isometric_t(ellip.e, lat2);
        let t0 = isometric_t(ellip.e, lat0);

        let n_raw = if (lat1 - lat2).abs() < 1e-10 {
            lat1.sin()
        } else {
            (m1.ln() - m2.ln()) / (t1.ln() - t2.ln())
        };
        let n = if n_raw.is_finite() && n_raw.abs() >= 1e-12 {
            n_raw
        } else {
            1e-12
        };
        let f_const = m1 / (n * t1.powf(n));
        let rho0 = ellip.a * f_const * t0.powf(n);

        Self {
            a: ellip.a,
            e: ellip.e,
            lon0,
            n,
            f_const,
            rho0,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// One standard parallel at the latitude of origin, with scale factor `k0`
    /// there (EPSG method 9801, GeoTIFF `CT_LambertConfConic_1SP`).
    pub fn new_1sp(
        ellip: Ellipsoid,
        lat0_deg: f64,
        lon0_deg: f64,
        k0: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let mut lcc =
            Self::new_2sp(ellip, lat0_deg, lat0_deg, lat0_deg, lon0_deg, false_easting, false_northing);
        lcc.f_const *= k0;
        lcc.rho0 *= k0;
        lcc
    }

    /// Forward Lambert Conformal Conic projection: geodetic `(lon, lat)` in **radians** ->
    /// `(easting, northing)` in CRS linear units.
    ///
    /// Returns `(f64::NAN, f64::NAN)` at the opposite pole singularity or for non-finite inputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        // Reject the opposite pole where tan(pi/4 - lat/2) overflows to ~1e16 in f64 instead of inf.
        if (self.n > 0.0 && lat <= -std::f64::consts::FRAC_PI_2 + 1e-12)
            || (self.n < 0.0 && lat >= std::f64::consts::FRAC_PI_2 - 1e-12)
        {
            return (f64::NAN, f64::NAN);
        }
        // At the same-hemisphere pole, tan(pi/4 - lat/2) is 0 (north) or finite ~1.63e16 (south
        // in f64 instead of +inf), so clamp rho directly to the cone apex 0.0.
        let rho = if (self.n > 0.0 && lat >= std::f64::consts::FRAC_PI_2 - 1e-12)
            || (self.n < 0.0 && lat <= -std::f64::consts::FRAC_PI_2 + 1e-12)
        {
            0.0
        } else {
            let t = isometric_t(self.e, lat);
            self.a * self.f_const * t.powf(self.n)
        };
        let theta = self.n * wrap_dlon(lon - self.lon0);
        let (st, ct) = theta.sin_cos();
        (
            self.false_easting + rho * st / self.unit,
            self.false_northing + (self.rho0 - rho * ct) / self.unit,
        )
    }

    /// Inverse Lambert Conformal Conic projection: `(easting, northing)` in CRS linear units ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside the cone's angular domain or for non-finite inputs.
    pub fn inverse(&self, easting: f64, northing: f64) -> (f64, f64) {
        let dx = (easting - self.false_easting) * self.unit;
        let dy = self.rho0 - (northing - self.false_northing) * self.unit;
        let sign = if self.n >= 0.0 { 1.0 } else { -1.0 };
        let rho = sign * (dx * dx + dy * dy).sqrt();
        if rho == 0.0 {
            return (self.lon0, sign * std::f64::consts::FRAC_PI_2);
        }
        let theta = (sign * dx).atan2(sign * dy);
        let dlon = theta / self.n;
        if !dlon.is_finite() || dlon.abs() > std::f64::consts::PI + 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let lon = self.lon0 + dlon;
        let t = (rho / (self.a * self.f_const)).max(1e-15).powf(1.0 / self.n);
        (lon, lat_from_isometric_t(self.e, t))
    }
}

/// Ellipsoidal Polar Stereographic (e.g. EPSG:3413 Arctic, EPSG:3031 Antarctic).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolarStereographic {
    pub a: f64,
    pub e: f64,
    pub lon0: f64,
    pub south: bool,
    pub scale_factor: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    /// Metres per CRS linear unit (1.0 for metres). False origins are in CRS units.
    pub unit: f64,
}

impl PolarStereographic {
    pub fn new(
        ellip: Ellipsoid,
        lat_ts_deg: f64,
        lon0_deg: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let south = lat_ts_deg < 0.0;
        if lat_ts_deg.abs() == 90.0 {
            return Self::new_pole_scale(ellip, south, 1.0, lon0_deg, false_easting, false_northing);
        }
        let lat_ts = lat_ts_deg.abs().to_radians();
        let scale_factor = ellip.a * conformal_m(ellip.e2, lat_ts) / isometric_t(ellip.e, lat_ts);

        Self {
            a: ellip.a,
            e: ellip.e,
            lon0: lon0_deg.to_radians(),
            south,
            scale_factor,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Scale factor `k0` given at the pole instead of a latitude of true scale
    /// (EPSG method 9810, "variant A", as used by UPS).
    pub fn new_pole_scale(
        ellip: Ellipsoid,
        south: bool,
        k0: f64,
        lon0_deg: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let e = ellip.e;
        let scale_factor =
            2.0 * ellip.a * k0 / ((1.0 + e).powf(1.0 + e) * (1.0 - e).powf(1.0 - e)).sqrt();
        Self {
            a: ellip.a,
            e,
            lon0: lon0_deg.to_radians(),
            south,
            scale_factor,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Forward Polar Stereographic projection: geodetic `(lon, lat)` in **radians** ->
    /// `(easting, northing)` in CRS linear units.
    ///
    /// Returns `(f64::NAN, f64::NAN)` at the opposite pole singularity or for non-finite inputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        let sign = if self.south { -1.0 } else { 1.0 };
        let phi = sign * lat;
        // Reject the opposite pole where tan(pi/4 - phi/2) overflows to ~1e16 in f64 instead of inf.
        if phi <= -std::f64::consts::FRAC_PI_2 + 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let rho = self.scale_factor * isometric_t(self.e, phi);
        let dlon = lon - self.lon0;
        let (s, c) = dlon.sin_cos();
        let x = self.false_easting + rho * s / self.unit;
        let y = self.false_northing + if self.south { rho * c } else { -rho * c } / self.unit;
        (x, y)
    }

    /// Inverse Polar Stereographic projection: `(easting, northing)` in CRS linear units ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Non-finite inputs produce non-finite outputs.
    pub fn inverse(&self, easting: f64, northing: f64) -> (f64, f64) {
        let dx = (easting - self.false_easting) * self.unit;
        let dy = (northing - self.false_northing) * self.unit;
        let rho = (dx * dx + dy * dy).sqrt();
        let phi = lat_from_isometric_t(self.e, rho / self.scale_factor);
        let lon = self.lon0 + if self.south { dx.atan2(dy) } else { dx.atan2(-dy) };
        let lat = if self.south { -phi } else { phi };
        (lon, lat)
    }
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

/// Lambert Azimuthal Equal-Area, ellipsoidal or spherical, in its oblique,
/// equatorial and polar aspects (EPSG method 9820; e.g. EPSG:3035 for Europe,
/// EASE-Grid 2.0 at the poles).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LambertAzimuthalEqualArea {
    pub a: f64,
    pub e: f64,
    pub e2: f64,
    pub lon0: f64,
    pub lat0: f64,
    /// +1 north polar, -1 south polar, 0 oblique or equatorial.
    pub pole: i8,
    pub qp: f64,
    pub rq: f64,
    pub sin_b1: f64,
    pub cos_b1: f64,
    pub d: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    /// Metres per CRS linear unit (1.0 for metres). False origins are in CRS units.
    pub unit: f64,
}

impl LambertAzimuthalEqualArea {
    pub fn new(
        ellip: Ellipsoid,
        lat0_deg: f64,
        lon0_deg: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let lat0 = lat0_deg.to_radians();
        let pole = if lat0_deg >= 90.0 - 1e-9 {
            1
        } else if lat0_deg <= -90.0 + 1e-9 {
            -1
        } else {
            0
        };
        let qp = authalic_q(ellip.e, ellip.e2, 1.0);
        let rq = (0.5 * qp).sqrt();
        let (sin0, cos0) = lat0.sin_cos();
        let sin_b1 = authalic_q(ellip.e, ellip.e2, sin0) / qp;
        let cos_b1 = (1.0 - sin_b1 * sin_b1).max(0.0).sqrt();
        let d = if pole != 0 {
            1.0
        } else {
            cos0 / ((1.0 - ellip.e2 * sin0 * sin0).sqrt() * rq * cos_b1)
        };
        Self {
            a: ellip.a,
            e: ellip.e,
            e2: ellip.e2,
            lon0: lon0_deg.to_radians(),
            lat0,
            pole,
            qp,
            rq,
            sin_b1,
            cos_b1,
            d,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Forward Lambert Azimuthal Equal-Area projection: geodetic `(lon, lat)` in **radians** ->
    /// `(easting, northing)` in CRS linear units.
    ///
    /// Returns `(f64::NAN, f64::NAN)` at the antipodal point or for non-finite inputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        let dlon = wrap_dlon(lon - self.lon0);
        let (sin_l, cos_l) = dlon.sin_cos();
        let q = authalic_q(self.e, self.e2, lat.sin());
        let (x, y) = match self.pole {
            1 if lat == -std::f64::consts::FRAC_PI_2 => return (f64::NAN, f64::NAN),
            -1 if lat == std::f64::consts::FRAC_PI_2 => return (f64::NAN, f64::NAN),
            1 => {
                let rho = self.a * (self.qp - q).max(0.0).sqrt();
                (rho * sin_l, -rho * cos_l)
            }
            -1 => {
                let rho = self.a * (self.qp + q).max(0.0).sqrt();
                (rho * sin_l, rho * cos_l)
            }
            _ => {
                let sin_b = (q / self.qp).clamp(-1.0, 1.0);
                let cos_b = (1.0 - sin_b * sin_b).sqrt();
                let denom = 1.0 + self.sin_b1 * sin_b + self.cos_b1 * cos_b * cos_l;
                // The antipode of the projection centre has no image.
                if denom < 1e-12 {
                    return (f64::NAN, f64::NAN);
                }
                let b = self.a * self.rq * (2.0 / denom).sqrt();
                (
                    b * self.d * cos_b * sin_l,
                    (b / self.d) * (self.cos_b1 * sin_b - self.sin_b1 * cos_b * cos_l),
                )
            }
        };
        (
            self.false_easting + x / self.unit,
            self.false_northing + y / self.unit,
        )
    }

    /// Inverse Lambert Azimuthal Equal-Area projection: `(easting, northing)` in CRS linear units
    /// -> geodetic `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside the projected disk (`rho > 2 * rq`) or for
    /// non-finite inputs.
    pub fn inverse(&self, easting: f64, northing: f64) -> (f64, f64) {
        let x = (easting - self.false_easting) * self.unit / self.a;
        let y = (northing - self.false_northing) * self.unit / self.a;
        if self.pole != 0 {
            let rho2 = x * x + y * y;
            // Beyond the opposite pole there is nothing to invert.
            if rho2 > 2.0 * self.qp * (1.0 + 1e-12) {
                return (f64::NAN, f64::NAN);
            }
            let q = (self.pole as f64) * (self.qp - rho2);
            let lat = lat_from_authalic_q(self.e, self.e2, q, self.qp);
            let lon = if self.pole == 1 { x.atan2(-y) } else { x.atan2(y) };
            return (self.lon0 + lon, lat);
        }
        let xd = x / self.d;
        let yd = y * self.d;
        let rho = xd.hypot(yd);
        if rho < 1e-15 {
            return (self.lon0, self.lat0);
        }
        let half = 0.5 * rho / self.rq;
        if half > 1.0 {
            return (f64::NAN, f64::NAN);
        }
        let ce = 2.0 * half.asin();
        let (sin_ce, cos_ce) = ce.sin_cos();
        let sin_b = cos_ce * self.sin_b1 + yd * sin_ce * self.cos_b1 / rho;
        let lon = (xd * sin_ce).atan2(rho * self.cos_b1 * cos_ce - yd * self.sin_b1 * sin_ce);
        let lat = lat_from_authalic_q(self.e, self.e2, self.qp * sin_b, self.qp);
        (self.lon0 + lon, lat)
    }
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

/// Lambert Cylindrical Equal Area (EPSG method 9835 ellipsoidal / 9834 spherical).
///
/// Used by NSIDC EASE-Grid 2.0 Global (`EPSG:6933`, WGS84, `lat_ts = 30°`) and legacy
/// NSIDC EASE-Grid Global (`EPSG:3410`, sphere `R = 6,371,228 m`, `lat_ts = 30°`).
/// Completely separable in `(lon, lat)`: `x = f(lon)`, `y = g(lat)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylindricalEqualArea {
    pub a: f64,
    pub e: f64,
    pub e2: f64,
    pub lon0: f64,
    /// `k0 = cos(lat_ts) / sqrt(1 - e^2 sin^2(lat_ts))`
    pub k0: f64,
    /// Authalic `q` at the pole (`2.0` on a sphere).
    pub qp: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    /// Metres per CRS linear unit (1.0 for metres). False origins are in CRS units.
    pub unit: f64,
}

impl CylindricalEqualArea {
    pub fn new(
        ellip: Ellipsoid,
        lat_ts_deg: f64,
        lon0_deg: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let k0 = conformal_m(ellip.e2, lat_ts_deg.to_radians());
        let qp = authalic_q(ellip.e, ellip.e2, 1.0);
        Self {
            a: ellip.a,
            e: ellip.e,
            e2: ellip.e2,
            lon0: lon0_deg.to_radians(),
            k0,
            qp,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Forward Cylindrical Equal-Area easting from longitude `lon` in **radians** -> CRS linear units.
    #[inline(always)]
    pub fn forward_x(&self, lon: f64) -> f64 {
        let dlon = wrap_dlon(lon - self.lon0);
        self.false_easting + (self.a * self.k0 * dlon) / self.unit
    }

    /// Forward Cylindrical Equal-Area northing from latitude `lat` in **radians** -> CRS linear units.
    #[inline(always)]
    pub fn forward_y(&self, lat: f64) -> f64 {
        let q = authalic_q(self.e, self.e2, lat.sin());
        self.false_northing + (self.a * q / (2.0 * self.k0)) / self.unit
    }

    /// Forward Cylindrical Equal-Area projection: geodetic `(lon, lat)` in **radians** ->
    /// `(easting, northing)` in CRS linear units.
    ///
    /// Non-finite inputs produce non-finite outputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        (self.forward_x(lon), self.forward_y(lat))
    }

    /// Inverse Cylindrical Equal-Area projection: `(easting, northing)` in CRS linear units ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside `|Δlon| <= π` or `|sin β| <= 1`, or for non-finite
    /// inputs.
    pub fn inverse(&self, easting: f64, northing: f64) -> (f64, f64) {
        let x = (easting - self.false_easting) * self.unit;
        let y = (northing - self.false_northing) * self.unit;
        let dlon = x / (self.a * self.k0);
        if dlon.abs() > std::f64::consts::PI + 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let q = 2.0 * y * self.k0 / self.a;
        if q.abs() > self.qp * (1.0 + 1e-9) {
            return (f64::NAN, f64::NAN);
        }
        let lat = lat_from_authalic_q(self.e, self.e2, q.clamp(-self.qp, self.qp), self.qp);
        (self.lon0 + dlon, lat)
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

/// Equirectangular / Equidistant Cylindrical projection (PROJ `+proj=eqc`, EPSG method 1028,
/// GeoTIFF `CT_Equirectangular = 17`).
///
/// Covers `EPSG:32662` (Plate Carrée), `EPSG:32663`, `EPSG:4087` (World Equidistant Cylindrical),
/// and user-defined Equirectangular CRSes. Uses the ellipsoidal equations (meridional arc length
/// for northing and parallel radius `nu(lat_ts) * cos(lat_ts)` for easting) when `e^2 > 0`, and
/// reduces to the spherical equations when `e^2 == 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Equirectangular {
    pub a: f64,
    pub e2: f64,
    pub lon0: f64,
    pub lat0: f64,
    pub cos_lat_ts: f64,
    /// Radius of the parallel at `lat_ts`: `a * cos(lat_ts) / sqrt(1 - e^2 * sin^2(lat_ts))` (m).
    pub r_parallel: f64,
    /// Rectifying radius: meridian distance from equator is `rect_a * mu` (m).
    pub rect_a: f64,
    /// Meridional arc distance at `lat0` (m).
    pub m0: f64,
    /// Series taking geodetic latitude to rectifying latitude, and back.
    pub to_mu: [f64; 4],
    pub from_mu: [f64; 4],
    pub false_easting: f64,
    pub false_northing: f64,
    pub unit: f64,
}

impl Equirectangular {
    pub fn new(
        ellip: Ellipsoid,
        lat_ts_deg: f64,
        lat0_deg: f64,
        lon0_deg: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let lat_ts = lat_ts_deg.to_radians();
        let cos_ts = lat_ts.cos();
        let r_parallel = ellip.a * conformal_m(ellip.e2, lat_ts);
        let lat0 = lat0_deg.to_radians();
        let (rect_a, to_mu, from_mu) = meridional_arc_series(ellip);
        let m0 = if ellip.e2 == 0.0 {
            ellip.a * lat0
        } else {
            rect_a * eval_sin2_series(lat0, &to_mu)
        };
        Self {
            a: ellip.a,
            e2: ellip.e2,
            lon0: lon0_deg.to_radians(),
            lat0,
            cos_lat_ts: cos_ts,
            r_parallel,
            rect_a,
            m0,
            to_mu,
            from_mu,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    #[inline(always)]
    fn meridional_arc(&self, lat: f64) -> f64 {
        self.rect_a * eval_sin2_series(lat, &self.to_mu)
    }

    /// Forward Equirectangular easting from longitude `lon` in **radians** -> CRS linear units.
    #[inline(always)]
    pub fn forward_x(&self, lon: f64) -> f64 {
        (self.r_parallel * wrap_dlon(lon - self.lon0)) / self.unit + self.false_easting
    }

    /// Forward Equirectangular northing from latitude `lat` in **radians** -> CRS linear units.
    #[inline(always)]
    pub fn forward_y(&self, lat: f64) -> f64 {
        let dy = if self.e2 == 0.0 {
            self.a * (lat - self.lat0)
        } else {
            self.meridional_arc(lat) - self.m0
        };
        dy / self.unit + self.false_northing
    }

    /// Forward Equirectangular (Plate Carrée) projection: geodetic `(lon, lat)` in **radians** ->
    /// `(x, y)` in CRS linear units.
    ///
    /// Non-finite inputs produce non-finite outputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        (self.forward_x(lon), self.forward_y(lat))
    }

    /// Inverse Equirectangular projection: `(x, y)` in CRS linear units -> geodetic `(lon, lat)`
    /// in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside `|lat| <= π/2` or for non-finite inputs.
    #[inline(always)]
    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let dlon = (x - self.false_easting) * self.unit / self.r_parallel;
        if !dlon.is_finite() || dlon.abs() > std::f64::consts::PI + 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let lat = if self.e2 == 0.0 {
            let lat = self.lat0 + (y - self.false_northing) * self.unit / self.a;
            if !lat.is_finite() || lat.abs() > std::f64::consts::FRAC_PI_2 + 1e-9 {
                return (f64::NAN, f64::NAN);
            }
            lat
        } else {
            let mu = (self.m0 + (y - self.false_northing) * self.unit) / self.rect_a;
            if !mu.is_finite() || mu.abs() > std::f64::consts::FRAC_PI_2 + 1e-9 {
                return (f64::NAN, f64::NAN);
            }
            eval_sin2_series(mu, &self.from_mu)
        };
        (
            self.lon0 + dlon,
            lat.clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2),
        )
    }
}

/// Ellipsoidal / Spherical Mercator 1SP & 2SP projection (PROJ `+proj=merc`, GeoTIFF `CT_Mercator = 7`).
///
/// Covers `EPSG:3395`, `EPSG:3832` (PDC Mercator), `EPSG:3994` (Mercator 41), and user-defined Mercator CRSes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mercator {
    pub e: f64,
    pub lon0: f64,
    /// `a * k0` (metres)
    pub ak: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    pub unit: f64,
}

impl Mercator {
    pub fn new_1sp(
        ellip: Ellipsoid,
        lon0_deg: f64,
        k0: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        Self {
            e: ellip.e,
            lon0: lon0_deg.to_radians(),
            ak: ellip.a * k0,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    pub fn new_2sp(
        ellip: Ellipsoid,
        lat_ts_deg: f64,
        lon0_deg: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let k = conformal_m(ellip.e2, lat_ts_deg.to_radians());
        Self::new_1sp(ellip, lon0_deg, k, false_easting, false_northing)
    }

    /// Forward Mercator easting from longitude `lon` in **radians** -> CRS linear units.
    #[inline(always)]
    pub fn forward_x(&self, lon: f64) -> f64 {
        (self.ak * wrap_dlon(lon - self.lon0)) / self.unit + self.false_easting
    }

    /// Forward Mercator northing from latitude `lat` in **radians** -> CRS linear units.
    ///
    /// Returns `f64::NAN` at or beyond the poles (`|lat| >= π/2 - 1e-9`).
    #[inline(always)]
    pub fn forward_y(&self, lat: f64) -> f64 {
        if lat.abs() >= std::f64::consts::FRAC_PI_2 - 1e-9 {
            return f64::NAN;
        }
        let psi = lat.tan().asinh() - self.e * (self.e * lat.sin()).atanh();
        (self.ak * psi) / self.unit + self.false_northing
    }

    /// Forward ellipsoidal Mercator projection: geodetic `(lon, lat)` in **radians** ->
    /// `(x, y)` in CRS linear units.
    ///
    /// Returns non-finite coordinates at the poles or for non-finite inputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        (self.forward_x(lon), self.forward_y(lat))
    }

    /// Inverse ellipsoidal Mercator projection: `(x, y)` in CRS linear units -> geodetic
    /// `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside `|Δlon| <= π` or for non-finite `x`; infinite `y`
    /// clamps latitude to `±π/2` via `inverse_isometric_lat`.
    #[inline(always)]
    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let dlon = (x - self.false_easting) * self.unit / self.ak;
        if dlon.abs() > std::f64::consts::PI + 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let psi = (y - self.false_northing) * self.unit / self.ak;
        let lat = inverse_isometric_lat(psi, self.e);
        (self.lon0 + dlon, lat)
    }
}

/// Oblique Stereographic double projection (EPSG method 9809, PROJ `+proj=sterea`, GeoTIFF `CT_ObliqueStereographic = 16`).
///
/// Covers Dutch RD New (`EPSG:28992`), New Brunswick (`EPSG:2036`), Romania Stereo 70 (`EPSG:31700`), etc.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObliqueStereographic {
    pub e: f64,
    pub lon0: f64,
    pub k0: f64,
    pub r: f64,
    pub n: f64,
    pub c: f64,
    pub ln_c: f64,
    pub chi0: f64,
    pub sin_chi0: f64,
    pub cos_chi0: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    pub unit: f64,
}

impl ObliqueStereographic {
    pub fn new(
        ellip: Ellipsoid,
        lat0_deg: f64,
        lon0_deg: f64,
        k0: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let lat0 = lat0_deg.to_radians();
        let lon0 = lon0_deg.to_radians();
        let e = ellip.e;
        let e2 = ellip.e2;
        let sin0 = lat0.sin();
        let cos0 = lat0.cos();
        let one_minus_e2_sin2 = 1.0 - e2 * sin0 * sin0;
        let rho0 = ellip.a * (1.0 - e2) / one_minus_e2_sin2.powf(1.5);
        let nu0 = ellip.a / one_minus_e2_sin2.sqrt();
        let r = (rho0 * nu0).sqrt();
        let n = (1.0 + e2 * cos0.powi(4) / (1.0 - e2)).sqrt();
        let s1 = (1.0 + sin0) / (1.0 - sin0);
        let s2 = (1.0 - e * sin0) / (1.0 + e * sin0);
        let w1 = (s1 * s2.powf(e)).powf(n);
        let sin_chi0_init = (w1 - 1.0) / (w1 + 1.0);
        let c = (n + sin0) * (1.0 - sin_chi0_init) / ((n - sin0) * (1.0 + sin_chi0_init));
        let w2 = c * w1;
        let chi0 = 2.0 * w2.sqrt().atan() - std::f64::consts::FRAC_PI_2;
        Self {
            e,
            lon0,
            k0,
            r,
            n,
            c,
            ln_c: c.ln(),
            chi0,
            sin_chi0: chi0.sin(),
            cos_chi0: chi0.cos(),
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Forward Oblique Stereographic double projection: geodetic `(lon, lat)` in **radians** ->
    /// `(x, y)` in CRS linear units.
    ///
    /// Returns `(f64::NAN, f64::NAN)` at the poles, the antipode, or for non-finite inputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        if lat.abs() >= std::f64::consts::FRAC_PI_2 - 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let sin_lat = lat.sin();
        let sa = (1.0 + sin_lat) / (1.0 - sin_lat);
        let sb = (1.0 - self.e * sin_lat) / (1.0 + self.e * sin_lat);
        let w = self.c * (sa * sb.powf(self.e)).powf(self.n);
        let chi = 2.0 * w.sqrt().atan() - std::f64::consts::FRAC_PI_2;
        let lam = self.n * wrap_dlon(lon - self.lon0);
        let (sin_chi, cos_chi) = chi.sin_cos();
        let (sin_lam, cos_lam) = lam.sin_cos();
        let b = 1.0 + sin_chi * self.sin_chi0 + cos_chi * self.cos_chi0 * cos_lam;
        if b < 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let scale = 2.0 * self.r * self.k0 / (b * self.unit);
        let easting = self.false_easting + scale * cos_chi * sin_lam;
        let northing = self.false_northing
            + scale * (sin_chi * self.cos_chi0 - cos_chi * self.sin_chi0 * cos_lam);
        (easting, northing)
    }

    /// Inverse Oblique Stereographic double projection: `(x, y)` in CRS linear units ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Non-finite inputs produce non-finite outputs.
    #[inline(always)]
    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let dx = (x - self.false_easting) * self.unit;
        let dy = (y - self.false_northing) * self.unit;
        let rho = dx.hypot(dy);
        let (chi, lam) = if rho < 1e-12 {
            (self.chi0, 0.0)
        } else {
            let ce = 2.0 * (rho / (2.0 * self.r * self.k0)).atan();
            let (sin_ce, cos_ce) = ce.sin_cos();
            let chi = (cos_ce * self.sin_chi0 + dy * sin_ce * self.cos_chi0 / rho)
                .clamp(-1.0, 1.0)
                .asin();
            let lam = (dx * sin_ce).atan2(rho * self.cos_chi0 * cos_ce - dy * self.sin_chi0 * sin_ce);
            (chi, lam)
        };
        let lon = self.lon0 + lam / self.n;
        let psi_chi = 0.5 * ((1.0 + chi.sin()) / (1.0 - chi.sin())).ln();
        let iso = (psi_chi - 0.5 * self.ln_c) / self.n;
        let lat = inverse_isometric_lat(iso, self.e);
        (lon, lat)
    }
}

/// Swiss Oblique Cylindrical / Mercator projection (EPSG method 9815, PROJ `+proj=somerc`).
///
/// Covers Swiss CH1903+ / LV95 (`EPSG:2056`) and CH1903 / LV03 (`EPSG:21781`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwissObliqueMercator {
    pub e: f64,
    pub lon0: f64,
    pub alpha: f64,
    pub b0: f64,
    pub sin_b0: f64,
    pub cos_b0: f64,
    pub k: f64,
    pub r: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    pub unit: f64,
}

impl SwissObliqueMercator {
    pub fn new(
        ellip: Ellipsoid,
        lat0_deg: f64,
        lon0_deg: f64,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let lat0 = lat0_deg.to_radians();
        let lon0 = lon0_deg.to_radians();
        let e = ellip.e;
        let e2 = ellip.e2;
        let sin0 = lat0.sin();
        let cos0 = lat0.cos();
        let alpha = (1.0 + (e2 / (1.0 - e2)) * cos0.powi(4)).sqrt();
        let b0 = (sin0 / alpha).asin();
        let k = (std::f64::consts::FRAC_PI_4 + 0.5 * b0).tan().ln()
            - alpha * (std::f64::consts::FRAC_PI_4 + 0.5 * lat0).tan().ln()
            + alpha * e * 0.5 * ((1.0 + e * sin0) / (1.0 - e * sin0)).ln();
        let r = ellip.a * (1.0 - e2).sqrt() / (1.0 - e2 * sin0 * sin0);
        Self {
            e,
            lon0,
            alpha,
            b0,
            sin_b0: b0.sin(),
            cos_b0: b0.cos(),
            k,
            r,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Forward Swiss Oblique Mercator (`EPSG:2056` / `21781`) projection: geodetic `(lon, lat)`
    /// in **radians** -> `(x, y)` in CRS linear units.
    ///
    /// Returns `(f64::NAN, f64::NAN)` at the poles or for non-finite inputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        if lat.abs() >= std::f64::consts::FRAC_PI_2 - 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let sin_lat = lat.sin();
        let s = self.alpha * (std::f64::consts::FRAC_PI_4 + 0.5 * lat).tan().ln()
            - self.alpha * self.e * 0.5 * ((1.0 + self.e * sin_lat) / (1.0 - self.e * sin_lat)).ln()
            + self.k;
        let b = 2.0 * (s.exp().atan() - std::f64::consts::FRAC_PI_4);
        let l = self.alpha * wrap_dlon(lon - self.lon0);
        let (sin_l, cos_l) = l.sin_cos();
        let (sin_b, cos_b) = b.sin_cos();
        let l_rot = (cos_b * sin_l).atan2(self.sin_b0 * sin_b + self.cos_b0 * cos_b * cos_l);
        let sin_br = (self.cos_b0 * sin_b - self.sin_b0 * cos_b * cos_l).clamp(-1.0, 1.0);
        if (1.0 - sin_br.abs()) < 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let easting = self.false_easting + (self.r * l_rot) / self.unit;
        let northing = self.false_northing
            + (0.5 * self.r * ((1.0 + sin_br) / (1.0 - sin_br)).ln()) / self.unit;
        (easting, northing)
    }

    /// Inverse Swiss Oblique Mercator projection: `(x, y)` in CRS linear units -> geodetic
    /// `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` outside `|l_rot| <= π` or for non-finite inputs.
    #[inline(always)]
    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let l_rot = (x - self.false_easting) * self.unit / self.r;
        if l_rot.abs() > std::f64::consts::PI + 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let b_rot = 2.0 * (((y - self.false_northing) * self.unit / self.r).exp().atan()
            - std::f64::consts::FRAC_PI_4);
        let (sin_br, cos_br) = b_rot.sin_cos();
        let (sin_lr, cos_lr) = l_rot.sin_cos();
        let b = (self.cos_b0 * sin_br + self.sin_b0 * cos_br * cos_lr)
            .clamp(-1.0, 1.0)
            .asin();
        let l = (cos_br * sin_lr).atan2(self.cos_b0 * cos_br * cos_lr - self.sin_b0 * sin_br);
        let lon = self.lon0 + l / self.alpha;
        let iso = ((std::f64::consts::FRAC_PI_4 + 0.5 * b).tan().ln() - self.k) / self.alpha;
        let lat = inverse_isometric_lat(iso, self.e);
        (lon, lat)
    }
}

/// Scan sweep axis for Geostationary satellite projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepAxis {
    /// GOES-R ABI (`sweep="x"`).
    X,
    /// EUMETSAT Meteosat SEVIRI/FCI and JMA Himawari AHI (`sweep="y"`).
    Y,
}

/// Geostationary Satellite View (`+proj=geos`, CF `geostationary`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geostationary {
    pub a: f64,
    pub b: f64,
    pub e2: f64,
    pub ab2: f64,
    pub ba2: f64,
    /// Perspective point height above the ellipsoid equator (metres).
    pub h: f64,
    /// Orbital radius `a + h` (metres).
    pub big_h: f64,
    /// Sub-satellite longitude in radians.
    pub lon0: f64,
    pub sweep: SweepAxis,
    pub false_easting: f64,
    pub false_northing: f64,
    /// Linear unit in metres (`1.0` for metre coordinates; `h` for GOES-R radian scan angles).
    pub unit: f64,
}

impl Geostationary {
    pub fn new(
        ellip: Ellipsoid,
        h: f64,
        lon0_deg: f64,
        sweep: SweepAxis,
        false_easting: f64,
        false_northing: f64,
    ) -> Self {
        let b = ellip.a * (1.0 - ellip.f);
        let ab2 = (ellip.a / b) * (ellip.a / b);
        let ba2 = (b / ellip.a) * (b / ellip.a);
        Self {
            a: ellip.a,
            b,
            e2: ellip.e2,
            ab2,
            ba2,
            h,
            big_h: ellip.a + h,
            lon0: lon0_deg.to_radians(),
            sweep,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Maximum angular radius of the Earth disk in scan-angle radians (`asin(a / H)`).
    #[inline(always)]
    pub fn max_limb_angle_rad(&self) -> f64 {
        (self.a / self.big_h).min(1.0).asin()
    }

    /// Minimum angular radius of the Earth disk along the polar axis (`asin(b / H)`).
    #[inline(always)]
    pub fn min_limb_angle_rad(&self) -> f64 {
        (self.b / self.big_h).min(1.0).asin()
    }

    // On the tangent cone, u = tan(scan_x), v = tan(scan_y) satisfy
    // u² + (a/b)² v² + c u²v² = a²/(H²-a²), with c set by the sweep order.
    pub(crate) fn limb_half_span(&self, offset: f64, fixed_weight: f64, free_weight: f64) -> f64 {
        let angle = offset * self.unit / self.h;
        if angle.abs() >= std::f64::consts::FRAC_PI_2 {
            return f64::NAN;
        }
        let t2 = angle.tan().powi(2);
        let limit = self.a.powi(2) / ((self.big_h - self.a) * (self.big_h + self.a));
        let cross = match self.sweep {
            SweepAxis::X => 1.0,
            SweepAxis::Y => self.ab2,
        };
        let free_t2 = (limit - fixed_weight * t2) / (free_weight + cross * t2);
        free_t2.sqrt().atan() * self.h / self.unit
    }

    /// Forward Geostationary satellite projection: geodetic `(lon, lat)` in **radians** ->
    /// `(x, y)` in CRS linear units (scanning angle × orbital height `h`).
    ///
    /// Returns `(f64::NAN, f64::NAN)` for points on the far side of Earth (beyond the satellite
    /// horizon) or for non-finite inputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        if !lon.is_finite() || !lat.is_finite() || lat.abs() > std::f64::consts::FRAC_PI_2 + 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let dlon = wrap_dlon(lon - self.lon0);
        let phi_c = (self.ba2 * lat.tan()).atan();
        let (sin_pc, cos_pc) = phi_c.sin_cos();
        let r_c = self.b / (1.0 - self.e2 * cos_pc * cos_pc).sqrt();
        let (sin_dl, cos_dl) = dlon.sin_cos();
        let earth_x = r_c * cos_pc * cos_dl;
        if self.big_h * earth_x < self.a * self.a {
            return (f64::NAN, f64::NAN);
        }
        let sx = self.big_h - earth_x;
        let sy = -r_c * cos_pc * sin_dl;
        let sz = r_c * sin_pc;
        let rn = (sx * sx + sy * sy + sz * sz).sqrt();
        if rn <= 0.0 || !rn.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let (lam_s, phi_s) = match self.sweep {
            SweepAxis::X => ((-sy / rn).clamp(-1.0, 1.0).asin(), sz.atan2(sx)),
            SweepAxis::Y => ((-sy).atan2(sx), (sz / rn).clamp(-1.0, 1.0).asin()),
        };
        (
            self.false_easting + (self.h * lam_s) / self.unit,
            self.false_northing + (self.h * phi_s) / self.unit,
        )
    }

    /// Inverse Geostationary satellite projection: `(x, y)` in CRS linear units -> geodetic
    /// `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` for rays missing the Earth's ellipsoid (deep space) or for
    /// non-finite inputs.
    #[inline(always)]
    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        if !x.is_finite() || !y.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let lam_s = (x - self.false_easting) * self.unit / self.h;
        let phi_s = (y - self.false_northing) * self.unit / self.h;
        let (sin_ls, cos_ls) = lam_s.sin_cos();
        let (sin_ps, cos_ps) = phi_s.sin_cos();
        let (vx, vy, vz) = match self.sweep {
            SweepAxis::X => (cos_ls * cos_ps, sin_ls, cos_ls * sin_ps),
            SweepAxis::Y => (cos_ls * cos_ps, sin_ls * cos_ps, sin_ps),
        };
        if vx <= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        let big_a = vx * vx + vy * vy + self.ab2 * vz * vz;
        let axial = (self.a * vx).powi(2);
        let transverse =
            (self.big_h - self.a) * (self.big_h + self.a) * (vy * vy + self.ab2 * vz * vz);
        let disc = axial - transverse;
        // At a tangent the two terms agree to roundoff in the scan angles.
        let tolerance = 8.0 * f64::EPSILON * axial;
        if disc < -tolerance {
            return (f64::NAN, f64::NAN);
        }
        let root = if disc <= tolerance { 0.0 } else { disc.sqrt() };
        let s = (self.big_h * vx - root) / big_a;
        let (sx, sy, sz) = (s * vx, -s * vy, s * vz);
        let lon = self.lon0 + (-sy).atan2(self.big_h - sx);
        let lat = (self.ab2 * sz / (self.big_h - sx).hypot(sy)).atan();
        (lon, lat)
    }
}

/// Hotine Oblique Mercator (`+proj=omerc`, EPSG Variant A `no_uoff = true` & Variant B `no_uoff = false`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotineObliqueMercator {
    pub e: f64,
    pub big_a: f64,
    pub big_b: f64,
    pub big_e: f64,
    pub lon0: f64,
    pub gamma0: f64,
    pub sin_gamma0: f64,
    pub cos_gamma0: f64,
    pub alpha_c: f64,
    pub gamma_c: f64,
    pub sin_gamma_c: f64,
    pub cos_gamma_c: f64,
    pub u_c: f64,
    pub no_uoff: bool,
    pub false_easting: f64,
    pub false_northing: f64,
    pub unit: f64,
}

/// Parameters for constructing a [`HotineObliqueMercator`] projection.
#[derive(Debug, Clone, Copy)]
pub struct HotineObliqueMercatorParams {
    pub ellip: Ellipsoid,
    pub lat0_deg: f64,
    pub lonc_deg: f64,
    pub alpha_deg: f64,
    pub gamma_deg: f64,
    pub k0: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    pub no_uoff: bool,
}

impl HotineObliqueMercator {
    pub fn new(params: HotineObliqueMercatorParams) -> Self {
        let HotineObliqueMercatorParams {
            ellip,
            lat0_deg,
            lonc_deg,
            alpha_deg,
            gamma_deg,
            k0,
            false_easting,
            false_northing,
            no_uoff,
        } = params;
        let phi0 = lat0_deg.to_radians();
        let lam_c = lonc_deg.to_radians();
        let alpha_c = alpha_deg.to_radians();
        let gamma_c = gamma_deg.to_radians();
        let e = ellip.e;
        let e2 = ellip.e2;
        let (sin0, cos0) = phi0.sin_cos();
        let big_b = (1.0 + (e2 / (1.0 - e2)) * cos0.powi(4)).sqrt();
        let big_a = ellip.a * big_b * k0 * (1.0 - e2).sqrt() / (1.0 - e2 * sin0 * sin0);

        let (big_e, big_d, g, u_c) = if phi0.abs() < 1e-10 {
            (1.0, 1.0, 0.0, 0.0)
        } else {
            let t0 = (std::f64::consts::FRAC_PI_4 - 0.5 * phi0).tan()
                / ((1.0 - e * sin0) / (1.0 + e * sin0)).powf(0.5 * e);
            let big_d = (big_b * (1.0 - e2).sqrt() / (cos0 * (1.0 - e2 * sin0 * sin0).sqrt())).max(1.0);
            let sqrt_d2_m1 = (big_d * big_d - 1.0).max(0.0).sqrt();
            let big_f = big_d + sqrt_d2_m1.copysign(phi0);
            let big_e = big_f * t0.powf(big_b);
            let g = 0.5 * (big_f - 1.0 / big_f);
            let u_c = if no_uoff {
                0.0
            } else {
                ((big_a / big_b) * sqrt_d2_m1.atan2(alpha_c.cos().abs())).copysign(phi0)
            };
            (big_e, big_d, g, u_c)
        };
        let gamma0 = (alpha_c.sin() / big_d).clamp(-1.0, 1.0).asin();
        let lon0 = if g.abs() < 1e-14 {
            lam_c
        } else {
            lam_c - (g * gamma0.tan()).clamp(-1.0, 1.0).asin() / big_b
        };
        let (sin_gamma0, cos_gamma0) = gamma0.sin_cos();
        let (sin_gamma_c, cos_gamma_c) = gamma_c.sin_cos();
        Self {
            e,
            big_a,
            big_b,
            big_e,
            lon0,
            gamma0,
            sin_gamma0,
            cos_gamma0,
            alpha_c,
            gamma_c,
            sin_gamma_c,
            cos_gamma_c,
            u_c,
            no_uoff,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Forward Hotine Oblique Mercator projection: geodetic `(lon, lat)` in **radians** ->
    /// `(easting, northing)` in CRS linear units.
    ///
    /// Returns `(f64::NAN, f64::NAN)` at the poles, singularities, or for non-finite inputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        if !lon.is_finite() || !lat.is_finite() || lat.abs() >= std::f64::consts::FRAC_PI_2 - 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let s_lat = self.e * lat.sin();
        let t = (std::f64::consts::FRAC_PI_4 - 0.5 * lat).tan()
            / ((1.0 - s_lat) / (1.0 + s_lat)).powf(0.5 * self.e);
        if t <= 0.0 || !t.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let q = self.big_e / t.powf(self.big_b);
        let s = 0.5 * (q - 1.0 / q);
        let big_t = 0.5 * (q + 1.0 / q);
        let dl = self.big_b * wrap_dlon(lon - self.lon0);
        let v_sin = dl.sin();
        let big_u = (-v_sin * self.cos_gamma0 + s * self.sin_gamma0) / big_t;
        if big_u.abs() >= 1.0 - 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let v = (self.big_a / (2.0 * self.big_b)) * ((1.0 - big_u) / (1.0 + big_u)).ln();
        let u = (self.big_a / self.big_b)
            * (s * self.cos_gamma0 + v_sin * self.sin_gamma0).atan2(dl.cos())
            - self.u_c;
        (
            self.false_easting + (v * self.cos_gamma_c + u * self.sin_gamma_c) / self.unit,
            self.false_northing + (u * self.cos_gamma_c - v * self.sin_gamma_c) / self.unit,
        )
    }

    /// Inverse Hotine Oblique Mercator projection: `(easting, northing)` in CRS linear units ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` for non-finite inputs or out-of-domain coordinates.
    #[inline(always)]
    pub fn inverse(&self, easting: f64, northing: f64) -> (f64, f64) {
        if !easting.is_finite() || !northing.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let x = (easting - self.false_easting) * self.unit;
        let y = (northing - self.false_northing) * self.unit;
        let v = x * self.cos_gamma_c - y * self.sin_gamma_c;
        let u = y * self.cos_gamma_c + x * self.sin_gamma_c + self.u_c;
        let qp = (-self.big_b * v / self.big_a).exp();
        if !qp.is_finite() || qp <= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        let sp = 0.5 * (qp - 1.0 / qp);
        let tp = 0.5 * (qp + 1.0 / qp);
        let b_u_a = self.big_b * u / self.big_a;
        let vp = b_u_a.sin();
        let up = (vp * self.cos_gamma0 + sp * self.sin_gamma0) / tp;
        if up.abs() >= 1.0 - 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let t = (self.big_e / ((1.0 + up) / (1.0 - up)).sqrt()).powf(1.0 / self.big_b);
        if t <= 0.0 || !t.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let lat = inverse_isometric_lat(-t.ln(), self.e);
        let lon = self.lon0 - (sp * self.cos_gamma0 - vp * self.sin_gamma0).atan2(b_u_a.cos()) / self.big_b;
        (lon, lat)
    }
}

/// CF Rotated Latitude/Longitude (`+proj=ob_tran +o_proj=longlat`, `rotated_latitude_longitude`).
///
/// Projected coordinates `(x, y)` are `(rlon_deg, rlat_deg)` in degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotatedPole {
    pub grid_north_pole_lat: f64,
    pub grid_north_pole_lon: f64,
    pub north_pole_grid_lon: f64,
    sin_phi_p: f64,
    cos_phi_p: f64,
    lam_p: f64,
    lam_r0: f64,
}

impl RotatedPole {
    pub fn new(
        grid_north_pole_lat_deg: f64,
        grid_north_pole_lon_deg: f64,
        north_pole_grid_lon_deg: f64,
    ) -> Self {
        let phi_p = grid_north_pole_lat_deg.to_radians();
        let (sin_phi_p, cos_phi_p) = phi_p.sin_cos();
        Self {
            grid_north_pole_lat: grid_north_pole_lat_deg,
            grid_north_pole_lon: grid_north_pole_lon_deg,
            north_pole_grid_lon: north_pole_grid_lon_deg,
            sin_phi_p,
            cos_phi_p,
            lam_p: grid_north_pole_lon_deg.to_radians(),
            lam_r0: north_pole_grid_lon_deg.to_radians(),
        }
    }

    /// Forward CF Rotated Pole transform: geodetic `(lon, lat)` in **radians** -> rotated
    /// `(rlon_deg, rlat_deg)` in **degrees**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` for non-finite inputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let dl = lon - self.lam_p - std::f64::consts::PI;
        let (sin_phi, cos_phi) = lat.sin_cos();
        let (sin_dl, cos_dl) = dl.sin_cos();
        let phi_r = (self.sin_phi_p * sin_phi - self.cos_phi_p * cos_phi * cos_dl)
            .clamp(-1.0, 1.0)
            .asin();
        let lam_r = wrap_dlon(
            (cos_phi * sin_dl).atan2(self.sin_phi_p * cos_phi * cos_dl + self.cos_phi_p * sin_phi)
                + self.lam_r0,
        );
        (lam_r.to_degrees(), phi_r.to_degrees())
    }

    /// Inverse CF Rotated Pole transform: rotated `(rlon_deg, rlat_deg)` in **degrees** ->
    /// geodetic `(lon, lat)` in **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` for non-finite inputs.
    #[inline(always)]
    pub fn inverse(&self, rlon_deg: f64, rlat_deg: f64) -> (f64, f64) {
        if !rlon_deg.is_finite() || !rlat_deg.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let phi_r = rlat_deg.to_radians();
        let dlr = rlon_deg.to_radians() - self.lam_r0;
        let (sin_pr, cos_pr) = phi_r.sin_cos();
        let (sin_dlr, cos_dlr) = dlr.sin_cos();
        let phi = (self.sin_phi_p * sin_pr + self.cos_phi_p * cos_pr * cos_dlr)
            .clamp(-1.0, 1.0)
            .asin();
        let lam = wrap_dlon(
            self.lam_p
                + std::f64::consts::PI
                + (cos_pr * sin_dlr)
                    .atan2(self.sin_phi_p * cos_pr * cos_dlr - self.cos_phi_p * sin_pr),
        );
        (lam, phi)
    }
}

/// Krovak pseudo-oblique conformal conic (`EPSG:5514` East-North & `EPSG:5513` / `2065` / `5221`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Krovak {
    pub e: f64,
    pub lon0: f64,
    pub alpha: f64,
    pub sin_alpha_c: f64,
    pub cos_alpha_c: f64,
    pub s0: f64,
    pub ln_k: f64,
    pub n: f64,
    pub rho0: f64,
    pub east_north: bool,
    pub false_easting: f64,
    pub false_northing: f64,
    pub unit: f64,
}

/// Parameters for constructing a [`Krovak`] projection.
#[derive(Debug, Clone, Copy)]
pub struct KrovakParams {
    pub ellip: Ellipsoid,
    pub lat0_deg: f64,
    pub lon0_deg: f64,
    pub azimuth_deg: f64,
    pub pseudo_std_parallel_deg: f64,
    pub k0: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    pub east_north: bool,
}

impl Krovak {
    pub fn new(params: KrovakParams) -> Self {
        let KrovakParams {
            ellip,
            lat0_deg,
            lon0_deg,
            azimuth_deg,
            pseudo_std_parallel_deg,
            k0,
            false_easting,
            false_northing,
            east_north,
        } = params;
        let phi0 = lat0_deg.to_radians();
        let lon0 = lon0_deg.to_radians();
        let alpha_c = azimuth_deg.to_radians();
        let s0 = pseudo_std_parallel_deg.to_radians();
        let e = ellip.e;
        let e2 = ellip.e2;
        let (sin0, cos0) = phi0.sin_cos();
        let alpha = (1.0 + (e2 / (1.0 - e2)) * cos0.powi(4)).sqrt();
        let u0 = (sin0 / alpha).clamp(-1.0, 1.0).asin();
        let ln_k = (std::f64::consts::FRAC_PI_4 + 0.5 * u0).tan().ln()
            - alpha * (std::f64::consts::FRAC_PI_4 + 0.5 * phi0).tan().ln()
            + alpha * e * 0.5 * ((1.0 + e * sin0) / (1.0 - e * sin0)).ln();
        let n = s0.sin();
        let rho0 = k0 * ellip.a * (1.0 - e2).sqrt() / ((1.0 - e2 * sin0 * sin0) * s0.tan());
        let (sin_alpha_c, cos_alpha_c) = alpha_c.sin_cos();
        Self {
            e,
            lon0,
            alpha,
            sin_alpha_c,
            cos_alpha_c,
            s0,
            ln_k,
            n,
            rho0,
            east_north,
            false_easting,
            false_northing,
            unit: 1.0,
        }
    }

    /// Standard S-JTSK Krovak parameters on Bessel 1841 (`lat0=49.5°`, `lon0=24°50'E` of Greenwich).
    pub fn sjtsk(east_north: bool) -> Self {
        Self::new(KrovakParams {
            ellip: Ellipsoid::BESSEL_1841,
            lat0_deg: 49.5,
            lon0_deg: 24.0 + 50.0 / 60.0,
            azimuth_deg: 30.288_139_752_777_78,
            pseudo_std_parallel_deg: 78.5,
            k0: 0.9999,
            false_easting: 0.0,
            false_northing: 0.0,
            east_north,
        })
    }

    /// Forward Krovak pseudo-oblique conformal conic projection: geodetic `(lon, lat)` in
    /// **radians** -> `(x, y)` in CRS linear units.
    ///
    /// Returns `(f64::NAN, f64::NAN)` at the poles or for non-finite inputs.
    #[inline(always)]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        if !lon.is_finite() || !lat.is_finite() || lat.abs() >= std::f64::consts::FRAC_PI_2 - 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let sin_lat = lat.sin();
        let iso = (std::f64::consts::FRAC_PI_4 + 0.5 * lat).tan().ln()
            - 0.5 * self.e * ((1.0 + self.e * sin_lat) / (1.0 - self.e * sin_lat)).ln();
        let u = 2.0 * ((self.alpha * iso + self.ln_k).exp().atan() - std::f64::consts::FRAC_PI_4);
        let dv = self.alpha * wrap_dlon(self.lon0 - lon);
        let (sin_u, cos_u) = u.sin_cos();
        let (sin_dv, cos_dv) = dv.sin_cos();
        let sin_s = (self.cos_alpha_c * sin_u + self.sin_alpha_c * cos_u * cos_dv).clamp(-1.0, 1.0);
        let s = sin_s.asin();
        let cos_s = s.cos();
        if cos_s.abs() < 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let d = (cos_u * sin_dv / cos_s).clamp(-1.0, 1.0).asin();
        let eps = self.n * d;
        let tan_s = (std::f64::consts::FRAC_PI_4 + 0.5 * s).tan();
        if tan_s <= 0.0 || !tan_s.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let rho = self.rho0 * ((std::f64::consts::FRAC_PI_4 + 0.5 * self.s0).tan() / tan_s).powf(self.n);
        let (sin_eps, cos_eps) = eps.sin_cos();
        let xs = rho * cos_eps;
        let yw = rho * sin_eps;
        if self.east_north {
            (
                self.false_easting - yw / self.unit,
                self.false_northing - xs / self.unit,
            )
        } else {
            (
                self.false_easting + xs / self.unit,
                self.false_northing + yw / self.unit,
            )
        }
    }

    /// Inverse Krovak projection: `(x, y)` in CRS linear units -> geodetic `(lon, lat)` in
    /// **radians**.
    ///
    /// Returns `(f64::NAN, f64::NAN)` for non-finite inputs or out-of-domain coordinates.
    #[inline(always)]
    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        if !x.is_finite() || !y.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let (xs, yw) = if self.east_north {
            (-(y - self.false_northing) * self.unit, -(x - self.false_easting) * self.unit)
        } else {
            ((x - self.false_easting) * self.unit, (y - self.false_northing) * self.unit)
        };
        let rho = xs.hypot(yw);
        if rho <= 0.0 || !rho.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let eps = yw.atan2(xs);
        let d = eps / self.n;
        let s = 2.0
            * (((std::f64::consts::FRAC_PI_4 + 0.5 * self.s0).tan()
                * (self.rho0 / rho).powf(1.0 / self.n))
            .atan()
                - std::f64::consts::FRAC_PI_4);
        let (sin_s, cos_s) = s.sin_cos();
        let (sin_d, cos_d) = d.sin_cos();
        let sin_u = (self.cos_alpha_c * sin_s - self.sin_alpha_c * cos_s * cos_d).clamp(-1.0, 1.0);
        let u = sin_u.asin();
        let cos_u = u.cos();
        if cos_u.abs() < 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        let dv = (cos_s * sin_d / cos_u).clamp(-1.0, 1.0).asin();
        let lon = self.lon0 - dv / self.alpha;
        let iso = ((std::f64::consts::FRAC_PI_4 + 0.5 * u).tan().ln() - self.ln_k) / self.alpha;
        let lat = inverse_isometric_lat(iso, self.e);
        (lon, lat)
    }
}

/// 7-parameter Position Vector Helmert datum shift between a local ellipsoid datum and WGS84
/// (EPSG method 9606).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HelmertTransform {
    pub local_ellip: Ellipsoid,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    /// Rotation angles in radians (Position Vector convention, local → WGS84).
    pub rx: f64,
    pub ry: f64,
    pub rz: f64,
    /// Scale factor `1 + ds_ppm * 1e-6`.
    pub scale: f64,
}

impl HelmertTransform {
    /// Construct a 7-parameter Helmert datum shift using the Position Vector convention
    /// (`translation_m = [dx, dy, dz]` in metres, `rotation_arcsec = [rx, ry, rz]` in arc-seconds,
    /// `ds_ppm` in parts per million).
    pub const fn position_vector(
        local_ellip: Ellipsoid,
        translation_m: [f64; 3],
        rotation_arcsec: [f64; 3],
        ds_ppm: f64,
    ) -> Self {
        const ARCSEC_TO_RAD: f64 = std::f64::consts::PI / (180.0 * 3600.0);
        Self {
            local_ellip,
            dx: translation_m[0],
            dy: translation_m[1],
            dz: translation_m[2],
            rx: rotation_arcsec[0] * ARCSEC_TO_RAD,
            ry: rotation_arcsec[1] * ARCSEC_TO_RAD,
            rz: rotation_arcsec[2] * ARCSEC_TO_RAD,
            scale: 1.0 + ds_ppm * 1e-6,
        }
    }

    /// OSGB36 (Airy 1830) → WGS84 (EPSG:1314, British National Grid `EPSG:27700`).
    pub const OSGB36_TO_WGS84: Self = Self::position_vector(
        Ellipsoid::AIRY_1830,
        [446.448, -125.157, 542.060],
        [0.1502, 0.2470, 0.8421],
        -20.4894,
    );

    /// Amersfoort (Bessel 1841) → WGS84 (EPSG:15934, Dutch RD New `EPSG:28992`).
    pub const AMERSFOORT_TO_WGS84: Self = Self::position_vector(
        Ellipsoid::BESSEL_1841,
        [565.4171, 50.3319, 465.5524],
        [-0.398957, 0.343988, -1.87740],
        4.0725,
    );

    /// CH1903 / CH1903+ (Bessel 1841) → WGS84 (EPSG:1676, Swiss LV95 `EPSG:2056` & LV03 `EPSG:21781`).
    pub const CH1903_TO_WGS84: Self = Self::position_vector(
        Ellipsoid::BESSEL_1841,
        [674.374, 15.056, 405.346],
        [0.0, 0.0, 0.0],
        0.0,
    );

    /// NAD27 CONUS (Clarke 1866) → WGS84 (EPSG:1173, `EPSG:4267` & NAD27 UTM `EPSG:26701..=26723`).
    pub const NAD27_TO_WGS84: Self = Self::position_vector(
        Ellipsoid::CLARKE_1866,
        [-8.0, 160.0, 176.0],
        [0.0, 0.0, 0.0],
        0.0,
    );

    /// S-JTSK (Bessel 1841) → WGS84 (EPSG:1244 `S-JTSK to WGS 84 (3)`, `EPSG:5514`/`5513`/`2065`/`5221`).
    pub const SJTSK_TO_WGS84: Self = Self::position_vector(
        Ellipsoid::BESSEL_1841,
        [589.0, 76.0, 480.0],
        [0.0, 0.0, 0.0],
        0.0,
    );

    /// Kertau (RSO) (Everest 1830 RSO 1969) → WGS84 (EPSG:8659 / EPSG:1158, `EPSG:3168`).
    pub const KERTAU_TO_WGS84: Self = Self::position_vector(
        Ellipsoid::EVEREST_1830_RSO,
        [-11.0, 851.0, 5.0],
        [0.0, 0.0, 0.0],
        0.0,
    );

    /// Tananarive 1925 (International 1924) → WGS84 (EPSG:1857 `Tananarive to WGS 84 (2)`, `EPSG:29702`).
    pub const TANANARIVE_TO_WGS84: Self = Self::position_vector(
        Ellipsoid::INTL_1924,
        [-198.383, -240.517, -107.909],
        [0.0, 0.0, 0.0],
        0.0,
    );

    #[inline(always)]
    fn geodetic_to_ecef(ellip: Ellipsoid, lon: f64, lat: f64) -> (f64, f64, f64) {
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = lon.sin_cos();
        let nu = ellip.a / (1.0 - ellip.e2 * sin_lat * sin_lat).sqrt();
        (
            nu * cos_lat * cos_lon,
            nu * cos_lat * sin_lon,
            nu * (1.0 - ellip.e2) * sin_lat,
        )
    }

    #[inline(always)]
    fn ecef_to_geodetic(ellip: Ellipsoid, x: f64, y: f64, z: f64) -> (f64, f64) {
        let lon = y.atan2(x);
        let p = x.hypot(y);
        if p < 1e-12 {
            let lat = if z >= 0.0 {
                std::f64::consts::FRAC_PI_2
            } else {
                -std::f64::consts::FRAC_PI_2
            };
            return (lon, lat);
        }
        let mut lat = (z / (p * (1.0 - ellip.e2))).atan();
        for _ in 0..5 {
            let sin_lat = lat.sin();
            let nu = ellip.a / (1.0 - ellip.e2 * sin_lat * sin_lat).sqrt();
            let next = ((z + ellip.e2 * nu * sin_lat) / p).atan();
            if (next - lat).abs() < 1e-13 {
                lat = next;
                break;
            }
            lat = next;
        }
        (lon, lat)
    }

    /// Transform `(lon_deg, lat_deg)` from local datum to WGS84.
    #[inline(always)]
    pub fn datum_to_wgs84_deg(&self, lon_deg: f64, lat_deg: f64) -> (f64, f64) {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let (x, y, z) = Self::geodetic_to_ecef(
            self.local_ellip,
            lon_deg.to_radians(),
            lat_deg.to_radians(),
        );
        let xw = self.dx + self.scale * (x - self.rz * y + self.ry * z);
        let yw = self.dy + self.scale * (self.rz * x + y - self.rx * z);
        let zw = self.dz + self.scale * (-self.ry * x + self.rx * y + z);
        let (lon, lat) = Self::ecef_to_geodetic(Ellipsoid::WGS84, xw, yw, zw);
        (lon.to_degrees(), lat.to_degrees())
    }

    /// Transform `(lon_deg, lat_deg)` from WGS84 to local datum (exact algebraic inverse of `datum_to_wgs84_deg`).
    #[inline(always)]
    pub fn wgs84_to_datum_deg(&self, lon_deg: f64, lat_deg: f64) -> (f64, f64) {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let (xw, yw, zw) =
            Self::geodetic_to_ecef(Ellipsoid::WGS84, lon_deg.to_radians(), lat_deg.to_radians());
        let vx = (xw - self.dx) / self.scale;
        let vy = (yw - self.dy) / self.scale;
        let vz = (zw - self.dz) / self.scale;
        // Exact inverse of R = [[1, -rz, ry], [rz, 1, -rx], [-ry, rx, 1]]
        // det(R) = 1 + rx^2 + ry^2 + rz^2
        let (rx, ry, rz) = (self.rx, self.ry, self.rz);
        let inv_det = 1.0 / (1.0 + rx * rx + ry * ry + rz * rz);
        let x = ((1.0 + rx * rx) * vx + (rx * ry + rz) * vy + (rx * rz - ry) * vz) * inv_det;
        let y = ((rx * ry - rz) * vx + (1.0 + ry * ry) * vy + (ry * rz + rx) * vz) * inv_det;
        let z = ((rx * rz + ry) * vx + (ry * rz - rx) * vy + (1.0 + rz * rz) * vz) * inv_det;
        let (lon, lat) = Self::ecef_to_geodetic(self.local_ellip, x, y, z);
        (lon.to_degrees(), lat.to_degrees())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn const_eccentricity_matches_spherical_and_flattened_mercator() {
        const SPHERE: Ellipsoid = Ellipsoid::from_a_inv_f(6_378_137.0, f64::INFINITY);
        assert_eq!(SPHERE.e, 0.0);
        let y = Mercator::new_1sp(SPHERE, 0.0, 1.0, 0.0, 0.0).forward_y(45.0_f64.to_radians());
        assert!((y - 5_621_521.486).abs() < 0.001);
        let flat = Ellipsoid::from_a_inv_f(6_378_137.0, 2.0);
        assert!((flat.e - flat.e2.sqrt()).abs() < f64::EPSILON);
    }

    #[test]
    fn hotine_b_obtuse_azimuth_maps_centre_to_origin() {
        for lat0_deg in [40.0, -40.0] {
            let hom = HotineObliqueMercator::new(HotineObliqueMercatorParams {
                ellip: Ellipsoid::WGS84, lat0_deg, lonc_deg: 10.0, alpha_deg: 120.0,
                gamma_deg: 120.0, k0: 1.0, false_easting: 0.0, false_northing: 0.0, no_uoff: false,
            });
            let (x, y) = hom.forward(10.0_f64.to_radians(), lat0_deg.to_radians());
            assert!(x.hypot(y) < 1e-7, "({x}, {y})");
        }
    }

    #[test]
    fn polar_stereographic_true_scale_at_pole() {
        for sign in [-1.0, 1.0] {
            let ps = PolarStereographic::new(Ellipsoid::WGS84, sign * 90.0, 0.0, 0.0, 0.0);
            let (x, y) = ps.forward(0.0, sign * 80.0_f64.to_radians());
            assert_eq!(x, 0.0);
            assert!((y + sign * 1_119_669.152).abs() < 0.001);
        }
    }

    #[test]
    fn southern_lambert_conic_apex_inverts_to_pole() {
        let lcc = LambertConformalConic::new_2sp(Ellipsoid::WGS84, -18.0, -36.0, 0.0, 134.0, 0.0, 0.0);
        let pole = -std::f64::consts::FRAC_PI_2;
        let (x, y) = lcc.forward(134.0_f64.to_radians(), pole);
        assert!((y + 15_381_412.627).abs() < 0.001);
        assert_eq!(lcc.inverse(x, y), (lcc.lon0, pole));
    }

    #[test]
    fn polar_laea_rejects_antipode_at_every_longitude() {
        for (code, lat) in [(6931, -90.0), (6932, 90.0)] {
            let dst = crate::CrsModel::from_epsg(code).unwrap();
            for lon in [0.0, 90.0] {
                assert!(crate::CrsModel::Geographic.transform_point(&dst, lon, lat).is_none());
                assert!(crate::CrsModel::Geographic.transform_point(&dst, lon, lat * 0.999).is_some());
            }
        }
    }

    #[test]
    fn albers_inverse_returns_nan_inside_polar_hole() {
        // EPSG:3338 (NAD83 / Alaska Albers): lat1=55, lat2=65, lat0=50, lon0=-154
        let aea = AlbersEqualArea::new(Ellipsoid::GRS80, 55.0, 65.0, 50.0, -154.0, 0.0, 0.0);
        // Point well inside the polar hole (rho < rho_pole ~ 965 km)
        let (lon, lat) = aea.inverse(0.0, 3_935_540.0);
        assert!(lon.is_nan() && lat.is_nan(), "expected (NaN, NaN) inside Albers polar hole, got ({lon}, {lat})");
        // Valid point in Alaska round-trips accurately
        let (e, n) = aea.forward((-150.0_f64).to_radians(), 61.0_f64.to_radians());
        let (lon2, lat2) = aea.inverse(e, n);
        assert!((lon2.to_degrees() + 150.0).abs() < 1e-7);
        assert!((lat2.to_degrees() - 61.0).abs() < 1e-7);
    }

    #[test]
    fn opposite_poles_and_conic_wedge_return_nan() {
        // North Polar Stereographic (EPSG:3413) at South Pole must be NaN (not ~2e23 m)
        let nps = PolarStereographic::new(Ellipsoid::WGS84, 70.0, -45.0, 0.0, 0.0);
        let (x, y) = nps.forward(0.0, -std::f64::consts::FRAC_PI_2);
        assert!(x.is_nan() && y.is_nan(), "North Polar Stereo at -90 must be NaN, got ({x}, {y})");

        // South Polar Stereographic (EPSG:3031) at North Pole must be NaN
        let sps = PolarStereographic::new(Ellipsoid::WGS84, -71.0, 0.0, 0.0, 0.0);
        let (x, y) = sps.forward(0.0, std::f64::consts::FRAC_PI_2);
        assert!(x.is_nan() && y.is_nan(), "South Polar Stereo at +90 must be NaN, got ({x}, {y})");

        // Canadian NAD83 LCC (EPSG:3978): South Pole forward must be NaN, and unmapped cone wedge
        // inverse at (500_000, 15_000_000) must be NaN (not ghost Eurasia)
        let lcc = LambertConformalConic::new_2sp(
            Ellipsoid::GRS80,
            49.0,
            77.0,
            49.0,
            -95.0,
            0.0,
            0.0,
        );
        let (fx, fy) = lcc.forward(0.0, -std::f64::consts::FRAC_PI_2);
        assert!(fx.is_nan() && fy.is_nan(), "LCC at -90 must be NaN, got ({fx}, {fy})");
        let (ilo, ila) = lcc.inverse(500_000.0, 15_000_000.0);
        assert!(ilo.is_nan() && ila.is_nan(), "LCC unmapped cone wedge must be NaN, got ({ilo}, {ila})");

        // Albers Equal Area (EPSG:5070): unmapped cone wedge north of apex must be NaN
        let aea = AlbersEqualArea::new(Ellipsoid::GRS80, 29.5, 45.5, 23.0, -96.0, 0.0, 0.0);
        let (alo, ala) = aea.inverse(500_000.0, 10_000_000.0);
        assert!(alo.is_nan() && ala.is_nan(), "Albers unmapped cone wedge must be NaN, got ({alo}, {ala})");

        // Audit #70 #1: Sinusoidal out-of-lobe polar coordinates (x != 0 at y = +y_pole) must be NaN
        let sinu = Sinusoidal::new(Ellipsoid::sphere(6_371_007.181), 0.0, 0.0, 0.0);
        let y_pole = 6_371_007.181 * std::f64::consts::FRAC_PI_2;
        let (slo, sla) = sinu.inverse(-1_111_950.0, y_pole);
        assert!(slo.is_nan() && sla.is_nan(), "Sinusoidal off-lobe pole must be NaN, got ({slo}, {sla})");
        let (plo, pla) = sinu.inverse(0.0, y_pole);
        assert!(plo.abs() < 1e-12 && (pla - std::f64::consts::FRAC_PI_2).abs() < 1e-12);

        // Audit #70 #6: Southern Hemisphere LCC at South Pole must land on cone apex (rho == 0)
        let s_lcc = LambertConformalConic::new_2sp(
            Ellipsoid::WGS84,
            -5.0,
            -7.0,
            -6.0,
            0.0,
            0.0,
            0.0,
        );
        let (sx, sy) = s_lcc.forward(0.5, -std::f64::consts::FRAC_PI_2);
        assert!(sx.abs() < 1e-6, "Southern LCC South Pole X must be 0, got {sx}");
        assert!((sy - s_lcc.rho0).abs() < 1e-6, "Southern LCC South Pole Y must equal rho0, got {sy} vs {}", s_lcc.rho0);
    }

    #[test]
    fn oblique_stereographic_matches_epsg_gn7_2_amersfoort() {
        // EPSG Guidance Note 7-2 §1.3.13 worked example (EPSG:28992 Amersfoort / RD New):
        // lat = 53° N, lon = 6° E (on Bessel 1841) => E = 196105.283 m, N = 557057.739 m.
        let rd = ObliqueStereographic::new(
            Ellipsoid::BESSEL_1841,
            52.156_160_555_555_55,
            5.387_638_888_888_89,
            0.999_907_9,
            155_000.0,
            463_000.0,
        );
        let (e, n) = rd.forward(6.0_f64.to_radians(), 53.0_f64.to_radians());
        assert!((e - 196_105.283).abs() < 1e-2, "RD New easting {e}");
        assert!((n - 557_057.739).abs() < 1e-2, "RD New northing {n}");
        let (lon, lat) = rd.inverse(e, n);
        assert!((lon.to_degrees() - 6.0).abs() < 1e-9);
        assert!((lat.to_degrees() - 53.0).abs() < 1e-9);
    }

    #[test]
    fn swiss_oblique_mercator_matches_swisstopo_origin_and_roundtrips() {
        let lv95 = SwissObliqueMercator::new(
            Ellipsoid::BESSEL_1841,
            46.952_405_555_555_56,
            7.439_583_333_333_333,
            2_600_000.0,
            1_200_000.0,
        );
        // Bern origin maps to exact false easting/northing.
        let (e0, n0) = lv95.forward(
            7.439_583_333_333_333_f64.to_radians(),
            46.952_405_555_555_56_f64.to_radians(),
        );
        assert!((e0 - 2_600_000.0).abs() < 1e-3, "LV95 origin E={e0}");
        assert!((n0 - 1_200_000.0).abs() < 1e-3, "LV95 origin N={n0}");
        // Zurich (CH1903: 8.54°E, 47.37°N) round-trips to sub-nanometre.
        let (ez, nz) = lv95.forward(8.54_f64.to_radians(), 47.37_f64.to_radians());
        let (lon, lat) = lv95.inverse(ez, nz);
        assert!((lon.to_degrees() - 8.54).abs() < 1e-9);
        assert!((lat.to_degrees() - 47.37).abs() < 1e-9);
    }

    #[test]
    fn osgb36_bng_and_helmert_roundtrip() {
        // Caister Water Tower (OS Guide to Coordinate Systems):
        // OSGB36: 52°39'27.2531"N, 1°43'04.5177"E => BNG E = 651409.903 m, N = 313177.270 m
        let bng_tm = TransverseMercator::new(
            Ellipsoid::AIRY_1830,
            -2.0,
            49.0,
            0.999_601_271_7,
            400_000.0,
            -100_000.0,
        );
        let lat_osgb: f64 = 52.0 + 39.0 / 60.0 + 27.2531 / 3600.0;
        let lon_osgb: f64 = 1.0 + 43.0 / 60.0 + 4.5177 / 3600.0;
        let (e, n) = bng_tm.forward(lon_osgb.to_radians(), lat_osgb.to_radians());
        assert!((e - 651_409.903).abs() < 1e-2, "BNG E={e}");
        assert!((n - 313_177.270).abs() < 1e-2, "BNG N={n}");

        // Full EPSG:27700 via Helmert from WGS84 (52.657977°N, 1.716038°E) lands within ~2 m.
        let (dlon, dlat) = HelmertTransform::OSGB36_TO_WGS84.wgs84_to_datum_deg(1.716_038, 52.657_977);
        let (ew, nw) = bng_tm.forward(dlon.to_radians(), dlat.to_radians());
        assert!((ew - 651_409.9).abs() < 5.0, "WGS84->BNG E={ew}");
        assert!((nw - 313_177.3).abs() < 5.0, "WGS84->BNG N={nw}");

        // Exact algebraic inverse on all 4 built-in Helmert transforms.
        for (h, lon, lat) in [
            (HelmertTransform::OSGB36_TO_WGS84, -0.1276, 51.5072),
            (HelmertTransform::AMERSFOORT_TO_WGS84, 4.9041, 52.3676),
            (HelmertTransform::CH1903_TO_WGS84, 7.4474, 46.9480),
            (HelmertTransform::NAD27_TO_WGS84, -122.4194, 37.7749),
        ] {
            let (dlon, dlat) = h.wgs84_to_datum_deg(lon, lat);
            let (lon2, lat2) = h.datum_to_wgs84_deg(dlon, dlat);
            // 2D-only (h=0) round-trip across different ellipsoids has ~1 mm height-projection residual.
            assert!((lon2 - lon).abs() < 1e-7, "Helmert lon round-trip: {lon} -> {lon2}");
            assert!((lat2 - lat).abs() < 1e-7, "Helmert lat round-trip: {lat} -> {lat2}");
        }
    }

    #[test]
    fn equirectangular_and_mercator_roundtrip() {
        let eqc = Equirectangular::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (ex, ey) = eqc.forward((-122.4_f64).to_radians(), 37.8_f64.to_radians());
        let (elo, ela) = eqc.inverse(ex, ey);
        assert!((elo.to_degrees() + 122.4).abs() < 1e-10);
        assert!((ela.to_degrees() - 37.8).abs() < 1e-10);

        // EPSG:4087 at (25°E, 35°N) matches PROJ 9.8.1 ellipsoidal meridional arc (issue #1257).
        let (x35, y35) = eqc.forward(25.0_f64.to_radians(), 35.0_f64.to_radians());
        assert!((x35 - 2_782_987.269_832).abs() < 1e-3, "x35={x35}");
        assert!((y35 - 3_874_592.901_695).abs() < 1e-3, "y35={y35}");

        // Non-zero standard parallel + lat_0 + false origins on WGS84.
        let eqc_ts = Equirectangular::new(Ellipsoid::WGS84, 40.0, 10.0, 20.0, 500_000.0, 100_000.0);
        let (x_ts, y_ts) = eqc_ts.forward(30.0_f64.to_radians(), 45.0_f64.to_radians());
        assert!((x_ts - 1_353_938.569_586).abs() < 1e-3, "x_ts={x_ts}");
        assert!((y_ts - 3_979_089.544_743).abs() < 1e-3, "y_ts={y_ts}");
        let (lo_ts, la_ts) = eqc_ts.inverse(x_ts, y_ts);
        assert!((lo_ts.to_degrees() - 30.0).abs() < 1e-10);
        assert!((la_ts.to_degrees() - 45.0).abs() < 1e-10);

        // Spherical ellipsoid uses spherical equations.
        let eqc_sph = Equirectangular::new(Ellipsoid::sphere(6_371_000.0), 40.0, 0.0, 20.0, 0.0, 0.0);
        let (xs, ys) = eqc_sph.forward(25.0_f64.to_radians(), 35.0_f64.to_radians());
        assert!((xs - 425_901.278_295).abs() < 1e-3, "xs={xs}");
        assert!((ys - 3_891_822.432_560).abs() < 1e-3, "ys={ys}");
        let (los, las) = eqc_sph.inverse(xs, ys);
        assert!((los.to_degrees() - 25.0).abs() < 1e-10);
        assert!((las.to_degrees() - 35.0).abs() < 1e-10);

        // Out-of-domain and NaN inputs return (NaN, NaN).
        let (nan_lo, nan_la) = eqc.inverse(f64::NAN, 0.0);
        assert!(nan_lo.is_nan() && nan_la.is_nan());
        let (oob_lo, oob_la) = eqc.inverse(0.0, 20_000_000.0);
        assert!(oob_lo.is_nan() && oob_la.is_nan());

        let m2 = Mercator::new_2sp(Ellipsoid::WGS84, -41.0, 100.0, 0.0, 0.0);
        let (mx, my) = m2.forward(145.0_f64.to_radians(), (-37.8_f64).to_radians());
        let (mlo, mla) = m2.inverse(mx, my);
        assert!((mlo.to_degrees() - 145.0).abs() < 1e-10);
        assert!((mla.to_degrees() + 37.8).abs() < 1e-10);
    }

    #[test]
    fn wgs84_meters_per_degree_matches_geodetic_radii() {
        let (lon0, lat0) = Ellipsoid::WGS84.meters_per_degree(0.0);
        assert!((lon0 - 111_319.490_793).abs() < 1e-3, "lon0={lon0}");
        assert!((lat0 - 110_574.275_822).abs() < 1e-3, "lat0={lat0}");

        let (lon45, lat45) = Ellipsoid::WGS84.meters_per_degree(45.0);
        assert!((lon45 - 78_846.835_094).abs() < 1e-3, "lon45={lon45}");
        assert!((lat45 - 111_131.777_414).abs() < 1e-3, "lat45={lat45}");

        // Pole clamp keeps longitudinal scale strictly positive and finite.
        let (lon90, lat90) = Ellipsoid::WGS84.meters_per_degree(90.0);
        assert!(lon90.is_finite() && lon90 > 100.0);
        assert!(lat90.is_finite() && lat90 > 111_000.0);
    }

    #[test]
    fn geostationary_sweep_difference_and_horizon_nan() {
        let gx = Geostationary::new(Ellipsoid::GRS80, 35_786_023.0, -75.0, SweepAxis::X, 0.0, 0.0);
        let gy = Geostationary::new(Ellipsoid::GRS80, 35_786_023.0, -75.0, SweepAxis::Y, 0.0, 0.0);
        let (xx, xy) = gx.forward((-55.0_f64).to_radians(), 30.0_f64.to_radians());
        let (yx, yy) = gy.forward((-55.0_f64).to_radians(), 30.0_f64.to_radians());
        assert!((xx - yx).abs() > 6000.0 && (xy - yy).abs() > 3500.0);

        // Far hemisphere & poles must return (NaN, NaN).
        let (fx, fy) = gx.forward(105.0_f64.to_radians(), 0.0);
        assert!(fx.is_nan() && fy.is_nan());
        let (px, py) = gx.forward((-75.0_f64).to_radians(), std::f64::consts::FRAC_PI_2);
        assert!(px.is_nan() && py.is_nan());

        // Deep-space & anti-nadir rays must return (NaN, NaN).
        let (sx, sy) = gx.inverse(6_000_000.0, 6_000_000.0);
        assert!(sx.is_nan() && sy.is_nan());
        let (bx, by) = gx.inverse(std::f64::consts::PI * gx.h, 0.0);
        assert!(bx.is_nan() && by.is_nan());
    }

    #[test]
    fn sjtsk_kertau_tananarive_helmert_roundtrips() {
        for (h, lon, lat) in [
            (HelmertTransform::SJTSK_TO_WGS84, 14.42, 50.08),
            (HelmertTransform::KERTAU_TO_WGS84, 102.095, 3.965),
            (HelmertTransform::TANANARIVE_TO_WGS84, 46.87, -18.765),
        ] {
            let (dlon, dlat) = h.wgs84_to_datum_deg(lon, lat);
            let (lon2, lat2) = h.datum_to_wgs84_deg(dlon, dlat);
            assert!((lon2 - lon).abs() < 1e-7, "lon {lon} -> {lon2}");
            assert!((lat2 - lat).abs() < 1e-7, "lat {lat} -> {lat2}");
        }
    }

    #[test]
    fn hotine_oblique_mercator_variant_a_b_equatorial_and_domain_boundaries() {
        // Variant B (no_uoff = false): Alaska Zone 1-style oblique Mercator
        let hom_b = HotineObliqueMercator::new(HotineObliqueMercatorParams {
            ellip: Ellipsoid::WGS84,
            lat0_deg: 57.0,
            lonc_deg: -133.666_666_666_7,
            alpha_deg: -36.869_897_645_8,
            gamma_deg: -36.869_897_645_8,
            k0: 0.9999,
            false_easting: 5_000_000.0,
            false_northing: -5_000_000.0,
            no_uoff: false,
        });
        assert!(hom_b.u_c.abs() > 1.0, "Variant B must have non-zero u_c");

        // Variant A (no_uoff = true): Kertau RSO Malaya (EPSG:3168-style)
        let hom_a = HotineObliqueMercator::new(HotineObliqueMercatorParams {
            ellip: Ellipsoid::EVEREST_1830_RSO,
            lat0_deg: 4.0,
            lonc_deg: 102.25,
            alpha_deg: 323.025_796_466_666_65,
            gamma_deg: 323.130_102_361_111_1,
            k0: 0.999_84,
            false_easting: 804_671.0,
            false_northing: 0.0,
            no_uoff: true,
        });
        assert_eq!(hom_a.u_c, 0.0, "Variant A must have u_c == 0.0");

        // Equatorial origin branch (|lat0| < 1e-10)
        let hom_eq = HotineObliqueMercator::new(HotineObliqueMercatorParams {
            ellip: Ellipsoid::WGS84,
            lat0_deg: 0.0,
            lonc_deg: 15.0,
            alpha_deg: 30.0,
            gamma_deg: 30.0,
            k0: 0.9996,
            false_easting: 500_000.0,
            false_northing: 0.0,
            no_uoff: false,
        });
        assert_eq!(hom_eq.u_c, 0.0);

        for (proj, lon_deg, lat_deg) in [
            (&hom_b, -134.4197_f64, 58.3019_f64),
            (&hom_b, -131.6461, 55.3422),
            (&hom_a, 101.6869, 3.1390),
            (&hom_a, 103.8198, 1.3521),
            (&hom_eq, 16.5, 2.25),
            (&hom_eq, 13.5, -3.5),
        ] {
            let (e, n) = proj.forward(lon_deg.to_radians(), lat_deg.to_radians());
            assert!(e.is_finite() && n.is_finite(), "non-finite forward for ({lon_deg}, {lat_deg})");
            let (lon2, lat2) = proj.inverse(e, n);
            assert!(
                (lon2.to_degrees() - lon_deg).abs() < 1e-8,
                "HOM lon round-trip: {lon_deg} -> {}",
                lon2.to_degrees()
            );
            assert!(
                (lat2.to_degrees() - lat_deg).abs() < 1e-8,
                "HOM lat round-trip: {lat_deg} -> {}",
                lat2.to_degrees()
            );
        }

        // Domain boundaries: poles and non-finite inputs return (NaN, NaN)
        for &(lon, lat) in &[
            (0.0, std::f64::consts::FRAC_PI_2),
            (0.0, -std::f64::consts::FRAC_PI_2),
            (f64::NAN, 0.5),
            (0.5, f64::INFINITY),
        ] {
            let (x, y) = hom_b.forward(lon, lat);
            assert!(x.is_nan() && y.is_nan(), "expected NaN for ({lon}, {lat}), got ({x}, {y})");
        }
        let (ilon, ilat) = hom_b.inverse(f64::NAN, 0.0);
        assert!(ilon.is_nan() && ilat.is_nan());
        let (ilon2, ilat2) = hom_b.inverse(1e12, 0.0);
        assert!(ilon2.is_nan() && ilat2.is_nan());
    }

    #[test]
    fn krovak_east_north_and_south_west_roundtrip_and_domain_boundaries() {
        let k_en = Krovak::sjtsk(true);
        let k_sw = Krovak::sjtsk(false);

        for (lon_deg, lat_deg) in [(14.42076_f64, 50.08804_f64), (16.60684, 49.19506), (17.10775, 48.14859)]
        {
            let (x_en, y_en) = k_en.forward(lon_deg.to_radians(), lat_deg.to_radians());
            let (x_sw, y_sw) = k_sw.forward(lon_deg.to_radians(), lat_deg.to_radians());
            // East-North (EPSG:5514) is (-yw, -xs) of South-West (EPSG:5513) (xs, yw)
            assert!((x_en + y_sw).abs() < 1e-9, "x_en={x_en} vs -y_sw={}", -y_sw);
            assert!((y_en + x_sw).abs() < 1e-9, "y_en={y_en} vs -x_sw={}", -x_sw);

            let (lon_en, lat_en) = k_en.inverse(x_en, y_en);
            assert!((lon_en.to_degrees() - lon_deg).abs() < 1e-8);
            assert!((lat_en.to_degrees() - lat_deg).abs() < 1e-8);

            let (lon_sw, lat_sw) = k_sw.inverse(x_sw, y_sw);
            assert!((lon_sw.to_degrees() - lon_deg).abs() < 1e-8);
            assert!((lat_sw.to_degrees() - lat_deg).abs() < 1e-8);
        }

        // Domain boundaries: poles, non-finite inputs, and cone apex (rho == 0) return (NaN, NaN)
        for &(lon, lat) in &[
            (0.0, std::f64::consts::FRAC_PI_2),
            (0.0, -std::f64::consts::FRAC_PI_2),
            (f64::NAN, 0.8),
            (0.2, f64::NEG_INFINITY),
        ] {
            let (x, y) = k_en.forward(lon, lat);
            assert!(x.is_nan() && y.is_nan());
        }
        let (o_lon, o_lat) = k_en.inverse(0.0, 0.0);
        assert!(o_lon.is_nan() && o_lat.is_nan());
        let (n_lon, n_lat) = k_en.inverse(f64::NAN, -1_000_000.0);
        assert!(n_lon.is_nan() && n_lat.is_nan());
    }

    #[test]
    fn helmert_transform_identity_poles_and_non_finite() {
        let identity =
            HelmertTransform::position_vector(Ellipsoid::WGS84, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0);
        for &(lon, lat) in &[
            (0.0, 0.0),
            (-122.4194, 37.7749),
            (179.9, -45.0),
            (0.0, 90.0),
            (0.0, -90.0),
        ] {
            let (lon_w, lat_w) = identity.datum_to_wgs84_deg(lon, lat);
            assert!((lat_w - lat).abs() < 1e-10, "identity lat {lat} -> {lat_w}");
            if lat.abs() < 89.9 {
                assert!((lon_w - lon).abs() < 1e-10, "identity lon {lon} -> {lon_w}");
            }
            let (lon_d, lat_d) = identity.wgs84_to_datum_deg(lon_w, lat_w);
            assert!((lat_d - lat).abs() < 1e-10);
            if lat.abs() < 89.9 {
                assert!((lon_d - lon).abs() < 1e-10);
            }
        }

        // Non-finite inputs return (NaN, NaN) in both directions
        for &(lon, lat) in &[(f64::NAN, 10.0), (10.0, f64::INFINITY), (f64::NEG_INFINITY, 0.0)] {
            let (a, b) = HelmertTransform::OSGB36_TO_WGS84.datum_to_wgs84_deg(lon, lat);
            assert!(a.is_nan() && b.is_nan());
            let (c, d) = HelmertTransform::OSGB36_TO_WGS84.wgs84_to_datum_deg(lon, lat);
            assert!(c.is_nan() && d.is_nan());
        }
    }

    #[test]
    fn polar_stereographic_pole_scale_and_hemisphere_roundtrips() {
        // UPS North (EPSG:32661) and UPS South (EPSG:32761)
        let ups_n = PolarStereographic::new_pole_scale(
            Ellipsoid::WGS84,
            false,
            0.994,
            0.0,
            2_000_000.0,
            2_000_000.0,
        );
        let ups_s = PolarStereographic::new_pole_scale(
            Ellipsoid::WGS84,
            true,
            0.994,
            0.0,
            2_000_000.0,
            2_000_000.0,
        );

        // Exact poles map to (FE, FN) and invert back to ±90°
        let (nx, ny) = ups_n.forward(0.0, std::f64::consts::FRAC_PI_2);
        assert!((nx - 2_000_000.0).abs() < 1e-6 && (ny - 2_000_000.0).abs() < 1e-6);
        let (_, nlat) = ups_n.inverse(2_000_000.0, 2_000_000.0);
        assert!((nlat.to_degrees() - 90.0).abs() < 1e-9);

        let (sx, sy) = ups_s.forward(0.0, -std::f64::consts::FRAC_PI_2);
        assert!((sx - 2_000_000.0).abs() < 1e-6 && (sy - 2_000_000.0).abs() < 1e-6);
        let (_, slat) = ups_s.inverse(2_000_000.0, 2_000_000.0);
        assert!((slat.to_degrees() + 90.0).abs() < 1e-9);

        // Opposite poles return NaN
        let (ox, oy) = ups_n.forward(0.0, -std::f64::consts::FRAC_PI_2);
        assert!(ox.is_nan() && oy.is_nan());
        let (ox2, oy2) = ups_s.forward(0.0, std::f64::consts::FRAC_PI_2);
        assert!(ox2.is_nan() && oy2.is_nan());

        // High-latitude round-trips across all four quadrants
        for &(lon_deg, lat_deg) in &[(-135.0_f64, 84.5_f64), (45.0, 72.0), (179.5, 88.0)] {
            let (e, n) = ups_n.forward(lon_deg.to_radians(), lat_deg.to_radians());
            let (lon2, lat2) = ups_n.inverse(e, n);
            assert!((lon2.to_degrees() - lon_deg).abs() < 1e-8);
            assert!((lat2.to_degrees() - lat_deg).abs() < 1e-8);
        }
        for &(lon_deg, lat_deg) in &[(-60.0_f64, -82.0_f64), (120.0, -75.5), (-179.5, -88.0)] {
            let (e, n) = ups_s.forward(lon_deg.to_radians(), lat_deg.to_radians());
            let (lon2, lat2) = ups_s.inverse(e, n);
            assert!((lon2.to_degrees() - lon_deg).abs() < 1e-8);
            assert!((lat2.to_degrees() - lat_deg).abs() < 1e-8);
        }
    }

    #[test]
    fn utm_zones_north_south_antimeridian_and_domain_boundaries() {
        for (zone, south, lon_deg, lat_deg) in [
            (1u8, false, -177.0_f64, 0.0_f64),
            (1, true, -177.0, 0.0),
            (10, false, -122.4194, 37.7749),
            (31, false, 3.0, 48.8566),
            (56, true, 151.2093, -33.8688),
            (60, false, 177.0, 20.0),
            (60, true, 177.0, -20.0),
        ] {
            let utm = TransverseMercator::utm(Ellipsoid::WGS84, zone, south);
            let (e, n) = utm.forward(lon_deg.to_radians(), lat_deg.to_radians());
            assert!(e.is_finite() && n.is_finite());
            if (lon_deg - ((zone as f64) * 6.0 - 183.0)).abs() < 1e-12 && lat_deg == 0.0 {
                assert!((e - 500_000.0).abs() < 1e-6);
                let expected_n = if south { 10_000_000.0 } else { 0.0 };
                assert!((n - expected_n).abs() < 1e-6);
            }
            let (lon2, lat2) = utm.inverse(e, n);
            assert!((lon2.to_degrees() - lon_deg).abs() < 1e-8);
            assert!((lat2.to_degrees() - lat_deg).abs() < 1e-8);
        }

        // Antimeridian wrap: UTM zone 60 (lon0 = +177°) projecting point at -179° (+4° east of lon0)
        let utm60 = TransverseMercator::utm(Ellipsoid::WGS84, 60, false);
        let (e_am, n_am) = utm60.forward((-179.0_f64).to_radians(), 10.0_f64.to_radians());
        assert!(e_am > 500_000.0 && e_am < 1_000_000.0 && n_am.is_finite());

        // Outside Transverse Mercator domain (|dlon| > 1.32 rad or |lat| > 1.56 rad) returns NaN
        let utm31 = TransverseMercator::utm(Ellipsoid::WGS84, 31, false);
        let (x_far, y_far) = utm31.forward(100.0_f64.to_radians(), 0.0);
        assert!(x_far.is_nan() && y_far.is_nan());
        let (x_pole, y_pole) = utm31.forward(3.0_f64.to_radians(), 89.8_f64.to_radians());
        assert!(x_pole.is_nan() && y_pole.is_nan());
    }

    #[test]
    fn mercator_latitude_clamping_domain_boundaries_and_rotated_pole() {
        let m1 = Mercator::new_1sp(Ellipsoid::WGS84, 150.0, 1.0, 500_000.0, 100_000.0);
        let (x, y) = m1.forward(165.0_f64.to_radians(), (-33.8_f64).to_radians());
        let (lon, lat) = m1.inverse(x, y);
        assert!((lon.to_degrees() - 165.0).abs() < 1e-10);
        assert!((lat.to_degrees() + 33.8).abs() < 1e-10);

        // Poles return NaN for forward_y
        assert!(m1.forward_y(std::f64::consts::FRAC_PI_2).is_nan());
        assert!(m1.forward_y(-std::f64::consts::FRAC_PI_2).is_nan());
        assert!(m1.forward_y(std::f64::consts::FRAC_PI_2 - 1e-10).is_nan());

        // Inverse beyond |dlon| > pi returns (NaN, NaN)
        let (oob_lon, oob_lat) = m1.inverse(500_000.0 + m1.ak * 3.5, 100_000.0);
        assert!(oob_lon.is_nan() && oob_lat.is_nan());

        // Extreme |psi| > 35 and ±INFINITY clamp cleanly to ±pi/2; NaN stays NaN
        let (_, lat_hi) = m1.inverse(500_000.0, 100_000.0 + m1.ak * 40.0);
        assert!((lat_hi - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        let (_, lat_lo) = m1.inverse(500_000.0, 100_000.0 - m1.ak * 40.0);
        assert!((lat_lo + std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        let (_, lat_inf) = m1.inverse(500_000.0, f64::INFINITY);
        assert!((lat_inf - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        let (_, lat_nan) = m1.inverse(500_000.0, f64::NAN);
        assert!(lat_nan.is_nan());

        // RotatedPole round-trip and non-finite rejection
        let rp = RotatedPole::new(39.25, -162.0, 0.0);
        let (rlon, rlat) = rp.forward(10.0_f64.to_radians(), 50.0_f64.to_radians());
        let (glon, glat) = rp.inverse(rlon, rlat);
        assert!((glon.to_degrees() - 10.0).abs() < 1e-9);
        assert!((glat.to_degrees() - 50.0).abs() < 1e-9);
        let (nx, ny) = rp.forward(f64::NAN, 0.5);
        assert!(nx.is_nan() && ny.is_nan());
        let (ix, iy) = rp.inverse(0.0, f64::INFINITY);
        assert!(ix.is_nan() && iy.is_nan());
    }

    #[test]
    fn mollweide_forward_inverse_proj_reference_and_edges() {
        let moll = Mollweide::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0);

        // Exact PROJ reference values (`pyproj` ESRI:54009 / `+proj=moll +datum=WGS84 +units=m`).
        let proj_refs: &[(f64, f64, f64, f64)] = &[
            (0.0, 0.0, 0.0, 0.0),
            (90.0, 0.0, 9_020_047.848_073_646, 0.0),
            (180.0, 0.0, 18_040_095.696_147_293, 0.0),
            (-180.0, 0.0, -18_040_095.696_147_293, 0.0),
            (0.0, 45.0, 0.0, 5_340_244.911_544_235),
            (90.0, 45.0, 7_269_322.352_617_465, 5_340_244.911_544_235),
            (180.0, 45.0, 14_538_644.705_234_93, 5_340_244.911_544_235),
            (0.0, 89.9, 0.0, 9_018_990.687_123_366),
            (90.0, 89.9, 138_094.775_860_630_6, 9_018_990.687_123_366),
            (180.0, 89.9, 276_189.551_721_261_3, 9_018_990.687_123_366),
            (-122.4194, 37.7749, -10_602_433.557_909_9, 4_539_202.337_684_206),
            (139.6917, 35.6895, 12_305_263.289_015_248, 4_302_129.440_933_382),
        ];
        for &(lon_deg, lat_deg, exp_x, exp_y) in proj_refs {
            let (x, y) = moll.forward(lon_deg.to_radians(), lat_deg.to_radians());
            assert!(
                (x - exp_x).abs() < 1e-4 && (y - exp_y).abs() < 1e-4,
                "forward({lon_deg}, {lat_deg}): got ({x}, {y}), expected ({exp_x}, {exp_y})"
            );
            let (rlon, rlat) = moll.inverse(x, y);
            assert!(
                (rlon.to_degrees() - lon_deg).abs() < 1e-7
                    && (rlat.to_degrees() - lat_deg).abs() < 1e-7,
                "round-trip({lon_deg}, {lat_deg}): got ({}, {})",
                rlon.to_degrees(),
                rlat.to_degrees()
            );
        }

        // Exact poles: lat = ±90° -> x = 0, y = ±sqrt(2)*R; inverse recovers (lon0, ±90°).
        let y_pole = Ellipsoid::WGS84.a * std::f64::consts::SQRT_2;
        for &(lon_deg, lat_deg, sign) in &[
            (0.0_f64, 90.0_f64, 1.0_f64),
            (90.0, 90.0, 1.0),
            (0.0, -90.0, -1.0),
            (-135.0, -90.0, -1.0),
        ] {
            let (x, y) = moll.forward(lon_deg.to_radians(), lat_deg.to_radians());
            assert!(x.abs() < 1e-9, "pole x should be 0, got {x}");
            assert!((y - sign * y_pole).abs() < 1e-6, "pole y mismatch: {y}");
            let (rlon, rlat) = moll.inverse(x, y);
            assert!(rlon.abs() < 1e-12);
            assert!((rlat.to_degrees() - lat_deg).abs() < 1e-12);
        }

        // Non-zero central meridian, false easting/northing, and non-metre unit (ft).
        let shifted = Mollweide::new(Ellipsoid::WGS84, 15.0, 500_000.0, -200_000.0);
        let (sx, sy) = shifted.forward(30.0_f64.to_radians(), 45.0_f64.to_radians());
        assert!((sx - 1_711_553.725_436_244).abs() < 1e-4);
        assert!((sy - 5_140_244.911_544_235).abs() < 1e-4);
        let (slon, slat) = shifted.inverse(sx, sy);
        assert!((slon.to_degrees() - 30.0).abs() < 1e-9);
        assert!((slat.to_degrees() - 45.0).abs() < 1e-9);

        let mut in_feet = Mollweide::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0);
        in_feet.unit = 0.3048;
        let (fx, fy) = in_feet.forward(30.0_f64.to_radians(), 45.0_f64.to_radians());
        assert!((fx - 7_949_827.594_726_009).abs() < 1e-3);
        assert!((fy - 17_520_488.554_935_154).abs() < 1e-3);
        let (flon, flat) = in_feet.inverse(fx, fy);
        assert!((flon.to_degrees() - 30.0).abs() < 1e-9);
        assert!((flat.to_degrees() - 45.0).abs() < 1e-9);

        // Out-of-ellipse and non-finite coordinates return (NaN, NaN).
        let x_eq_max = 2.0 * std::f64::consts::SQRT_2 * Ellipsoid::WGS84.a;
        for &(bx, by) in &[
            (0.0, y_pole + 100.0),
            (0.0, -y_pole - 100.0),
            (x_eq_max + 100.0, 0.0),
            (-x_eq_max - 100.0, 0.0),
            (15_000_000.0, 6_000_000.0),
            (1_000.0, y_pole),
            (f64::NAN, 0.0),
            (0.0, f64::INFINITY),
        ] {
            let (lo, la) = moll.inverse(bx, by);
            assert!(
                lo.is_nan() && la.is_nan(),
                "expected NaN outside Mollweide ellipse for ({bx}, {by}), got ({lo}, {la})"
            );
        }
        let (nx, ny) = moll.forward(f64::NAN, 0.0);
        assert!(nx.is_nan() && ny.is_nan());

        // |lat| > 90° must be rejected as (NaN, NaN) rather than clamped to a pole.
        for &bad_lat in &[91.0_f64, -90.5_f64] {
            let (bx, by) = moll.forward(0.0, bad_lat.to_radians());
            assert!(
                bx.is_nan() && by.is_nan(),
                "expected NaN for lat={bad_lat}°, got ({bx}, {by})"
            );
        }

        // Near-pole precision: (180°, 89.9999999°) must preserve ~27.62 m easting.
        let (px, py) = moll.forward(180.0_f64.to_radians(), 89.999_999_9_f64.to_radians());
        assert!(
            (px - 27.6199).abs() < 0.05 && py.is_finite() && py < y_pole,
            "near-pole (180°, 89.9999999°) lost precision: ({px}, {py})"
        );
    }
}
