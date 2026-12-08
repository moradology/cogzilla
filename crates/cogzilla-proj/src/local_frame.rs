//! Local east/north frame of a CRS at a point: grid convergence, scale, and the grid → ground
//! Jacobian, from central finite differences of [`CrsModel::to_lonlat_deg`].

use crate::{CrsModel, Ellipsoid};

/// Local geometry of a CRS at one grid point.
///
/// Angles follow the surveying convention: [`Self::grid_convergence_rad`] is the clockwise angle
/// from true north to grid north (`+y`), positive east of the central meridian for northern
/// Transverse Mercator. Ground distances use WGS84 radii of curvature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalFrame {
    /// WGS84 longitude of the point, degrees.
    pub lon_deg: f64,
    /// WGS84 latitude of the point, degrees.
    pub lat_deg: f64,
    /// Clockwise angle from true north to the grid `+y` axis, radians.
    pub grid_convergence_rad: f64,
    /// Ground metres per CRS unit along grid `+x`.
    pub meters_per_unit_x: f64,
    /// Ground metres per CRS unit along grid `+y`.
    pub meters_per_unit_y: f64,
    /// Jacobian `[[dE/dx, dE/dy], [dN/dx, dN/dy]]` in ground metres per CRS unit (local east,
    /// north). Rotates and scales grid-space vectors into east/north for non-conformal CRSes too.
    pub enu_per_unit: [[f64; 2]; 2],
}

impl CrsModel {
    /// Local frame at grid point `(x, y)` (CRS native units).
    ///
    /// The step is relative (`1e-7 * max(1, |x|, |y|)`), so it suits degree and metre CRSes alike;
    /// longitude differences are wrapped across the antimeridian. Returns `None` if the point or
    /// a neighbour fails to project, or the Jacobian is degenerate (for example at a pole).
    pub fn local_frame(&self, x: f64, y: f64) -> Option<LocalFrame> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let ll = |x: f64, y: f64| {
            let (lon, lat) = self.to_lonlat_deg(x, y);
            (lon.is_finite() && lat.is_finite() && lat.abs() <= 90.0).then_some((lon, lat))
        };
        let (lon, lat) = ll(x, y)?;
        let h = if self.is_geographic() {
            1e-5_f64
        } else {
            (1e-6 * x.abs().max(y.abs())).max(1.0)
        };
        let diff = |a: (f64, f64), b: (f64, f64)| {
            (wrap_delta_lon_deg(a.0 - b.0) / (2.0 * h), (a.1 - b.1) / (2.0 * h))
        };
        let (dlon_dx, dlat_dx) = diff(ll(x + h, y)?, ll(x - h, y)?);
        let (dlon_dy, dlat_dy) = diff(ll(x, y + h)?, ll(x, y - h)?);

        let (m_lon, m_lat) = meters_per_degree_exact(Ellipsoid::WGS84, lat);
        let j = [
            [dlon_dx * m_lon, dlon_dy * m_lon],
            [dlat_dx * m_lat, dlat_dy * m_lat],
        ];
        let mx = j[0][0].hypot(j[1][0]);
        let my = j[0][1].hypot(j[1][1]);
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if !(mx.is_finite() && my.is_finite() && det.is_finite())
            || det.abs() <= 1e-9 * mx * my
            || mx == 0.0
            || my == 0.0
        {
            return None;
        }
        Some(LocalFrame {
            lon_deg: lon,
            lat_deg: lat,
            grid_convergence_rad: j[0][1].atan2(j[1][1]),
            meters_per_unit_x: mx,
            meters_per_unit_y: my,
            enu_per_unit: j,
        })
    }
}

/// Wrap a raw longitude difference in degrees into `(-180, 180]` without perturbing small
/// in-range deltas via `±180.0` rounding cancellation.
#[inline]
fn wrap_delta_lon_deg(d: f64) -> f64 {
    if d.abs() <= 180.0 {
        d
    } else {
        (d + 180.0).rem_euclid(360.0) - 180.0
    }
}

/// `(m/deg lon, m/deg lat)` without [`Ellipsoid::meters_per_degree`]'s ±89.9° clamp, so the
/// pole degenerates honestly instead of being nudged.
fn meters_per_degree_exact(e: Ellipsoid, lat_deg: f64) -> (f64, f64) {
    let (s, c) = lat_deg.to_radians().sin_cos();
    let w2 = 1.0 - e.e2 * s * s;
    let w = w2.sqrt();
    let k = std::f64::consts::PI / 180.0;
    (k * e.a * c / w, k * e.a * (1.0 - e.e2) / (w2 * w))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(epsg: u16, lon: f64, lat: f64) -> LocalFrame {
        let crs = CrsModel::from_epsg(epsg).unwrap();
        let (x, y) = crs.from_lonlat_deg(lon, lat);
        crs.local_frame(x, y).unwrap()
    }

    #[test]
    fn geographic_and_web_mercator_have_zero_convergence() {
        let f = frame(4326, 12.0, 47.0);
        assert!(f.grid_convergence_rad.abs() < 1e-9);
        let (m_lon, m_lat) = meters_per_degree_exact(Ellipsoid::WGS84, 47.0);
        assert!((f.meters_per_unit_x / m_lon - 1.0).abs() < 1e-6);
        assert!((f.meters_per_unit_y / m_lat - 1.0).abs() < 1e-6);
        let f = frame(3857, -122.0, 37.0);
        assert!(f.grid_convergence_rad.abs() < 1e-9);
        assert!((f.lon_deg + 122.0).abs() < 1e-9 && (f.lat_deg - 37.0).abs() < 1e-9);
        // Projected origin (0, 0) in EPSG:3857 must not lose precision on small deltas:
        // spherical Mercator has dE/dx = 1.0 and dN/dy = M(0)/a = 1 - e² on WGS84.
        let origin = CrsModel::Epsg3857.local_frame(0.0, 0.0).unwrap();
        assert!((origin.meters_per_unit_x - 1.0).abs() < 1e-7);
        assert!((origin.meters_per_unit_y - (1.0 - Ellipsoid::WGS84.e2)).abs() < 1e-7);
    }

    #[test]
    fn antimeridian_and_pole() {
        assert!((wrap_delta_lon_deg(-179.999 - 179.999) - 0.002).abs() < 1e-12);
        assert!((wrap_delta_lon_deg(179.999 - (-179.999)) + 0.002).abs() < 1e-12);
        let f = CrsModel::Geographic.local_frame(180.0, 10.0).unwrap();
        assert!(f.grid_convergence_rad.abs() < 1e-9 && f.meters_per_unit_x > 1e5);
        assert!(CrsModel::Geographic.local_frame(0.0, 90.0).is_none());
        assert!(CrsModel::Geographic.local_frame(f64::NAN, 0.0).is_none());
    }

    #[test]
    fn utm_matches_analytical_convergence() {
        // EPSG:32633, central meridian 15°E.
        for (lon, lat) in [(18.0, 45.0), (12.0, 60.0), (16.5, 10.0), (14.0, 0.0)] {
            let f = frame(32633, lon, lat);
            let dlon = (lon - 15.0_f64).to_radians();
            let lat_r = lat.to_radians();
            let expected = (dlon.tan() * lat_r.sin()).atan();
            assert!((f.grid_convergence_rad - expected).abs() < 1e-5, "{lon},{lat}: {} vs {expected}", f.grid_convergence_rad);
            assert!((f.meters_per_unit_x / f.meters_per_unit_y - 1.0).abs() < 1e-6); // conformal
        }
    }

    #[test]
    fn polar_stereographic_convergence_is_dlon() {
        // EPSG:3413 (north, lon0 = -45°) and EPSG:3031 (south, lon0 = 0°).
        for lon in [-170.0, -45.0, 0.0, 30.0, 120.0] {
            let f = frame(3413, lon, 75.0);
            let expected = (lon + 45.0_f64).to_radians().sin().atan2((lon + 45.0_f64).to_radians().cos());
            assert!((f.grid_convergence_rad - expected).abs() < 1e-5, "3413 {lon}");
            let f = frame(3031, lon, -75.0);
            let expected = -(lon.to_radians().sin().atan2(lon.to_radians().cos()));
            assert!((f.grid_convergence_rad - expected).abs() < 1e-5, "3031 {lon}");
        }
    }
}
