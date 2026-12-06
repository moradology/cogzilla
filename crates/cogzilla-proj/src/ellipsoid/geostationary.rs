use super::{Ellipsoid, wrap_dlon};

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
