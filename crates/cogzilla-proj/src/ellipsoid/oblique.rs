use super::{Ellipsoid, inverse_isometric_lat, wrap_dlon};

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
