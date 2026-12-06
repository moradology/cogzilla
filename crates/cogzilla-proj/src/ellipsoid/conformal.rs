use super::{
    Ellipsoid, conformal_m, eval_sin2_series, inverse_isometric_lat, isometric_t,
    lat_from_isometric_t, wrap_dlon,
};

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
