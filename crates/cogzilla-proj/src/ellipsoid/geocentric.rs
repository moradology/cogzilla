//! Geocentric (ECEF) helpers on [`Ellipsoid`]: radii of curvature, geodetic → ECEF, and the
//! Cesium-style horizon occlusion point used by quantized-mesh terrain.

use super::Ellipsoid;

impl Ellipsoid {
    /// Semi-minor axis `b = a * (1 - f)`.
    #[inline]
    pub fn b(&self) -> f64 {
        self.a * (1.0 - self.f)
    }

    /// Gaussian mean radius of curvature `R_g = sqrt(M * N) = a * sqrt(1 - e²) / (1 - e² sin² lat)`
    /// at geodetic latitude `lat_rad` (radians). Equals `b` at the equator and `a² / b` at the poles.
    #[inline]
    pub fn gaussian_radius(&self, lat_rad: f64) -> f64 {
        let s = lat_rad.sin();
        self.a * (1.0 - self.e2).sqrt() / (1.0 - self.e2 * s * s)
    }

    /// Geodetic `(lon_deg, lat_deg, height_m)` (ellipsoidal height in metres) to
    /// Earth-centred, Earth-fixed `[x, y, z]` in metres.
    #[inline]
    pub fn geodetic_to_ecef(&self, lon_deg: f64, lat_deg: f64, height_m: f64) -> [f64; 3] {
        self.geodetic_rad_to_ecef(lon_deg.to_radians(), lat_deg.to_radians(), height_m)
    }

    #[inline(always)]
    pub(crate) fn geodetic_rad_to_ecef(&self, lon: f64, lat: f64, h: f64) -> [f64; 3] {
        self.geodetic_sin_cos_to_ecef(lat.sin_cos(), lon.sin_cos(), h)
    }

    /// [`Self::geodetic_to_ecef`] from precomputed `(sin, cos)` of latitude and longitude (in
    /// that order), bit-identical to it, so lattices can evaluate the trigonometry once per row
    /// and column instead of once per point.
    #[inline(always)]
    pub fn geodetic_sin_cos_to_ecef(&self, (sin_lat, cos_lat): (f64, f64), (sin_lon, cos_lon): (f64, f64), h: f64) -> [f64; 3] {
        let nu = self.a / (1.0 - self.e2 * sin_lat * sin_lat).sqrt();
        [
            (nu + h) * cos_lat * cos_lon,
            (nu + h) * cos_lat * sin_lon,
            (nu * (1.0 - self.e2) + h) * sin_lat,
        ]
    }

    /// Horizon occlusion point for a set of ECEF vertices, as stored in a quantized-mesh header
    /// (Cesium `EllipsoidalOccluder.computeHorizonCullingPoint`).
    ///
    /// The result is in **ellipsoid-scaled space** (ECEF divided component-wise by `(a, a, b)`),
    /// lies on the ray through `center_ecef`, and is the nearest such point from which every
    /// vertex is at or above the horizon: if the point is below a viewer's horizon, so is the tile.
    ///
    /// Returns `None` when no finite point on the centre ray can occlude the vertex set (for
    /// example when a vertex lies more than 90° of horizon away from `center_ecef`, or when
    /// `vertices_ecef` has no finite vertices and `center_ecef` is degenerate), matching Cesium's
    /// `undefined` return so callers skip horizon culling instead of culling visible terrain.
    pub fn horizon_occlusion_point(
        &self,
        vertices_ecef: &[[f64; 3]],
        center_ecef: [f64; 3],
    ) -> Option<[f64; 3]> {
        let inv = [1.0 / self.a, 1.0 / self.a, 1.0 / self.b()];
        let scale = |p: [f64; 3]| [p[0] * inv[0], p[1] * inv[1], p[2] * inv[2]];
        let finite = |p: &[f64; 3]| p.iter().all(|c| c.is_finite());

        let mut n = 0usize;
        let mut sum = [0.0; 3];
        for v in vertices_ecef.iter().filter(|v| finite(v)) {
            n += 1;
            (0..3).for_each(|i| sum[i] += v[i]);
        }
        let center_ok = finite(&center_ecef) && norm(center_ecef) > 0.0;
        if n == 0 {
            return center_ok.then(|| scale(center_ecef));
        }
        let dir_src = if center_ok { center_ecef } else { sum.map(|s| s / n as f64) };
        let dir = normalize(scale(dir_src))?;

        let mut max_mag = 0.0_f64;
        for v in vertices_ecef.iter().filter(|v| finite(v)) {
            let p = scale(*v);
            let mag_sq = dot(p, p);
            let mag = mag_sq.sqrt();
            // `normalize(p)` without recomputing the norm; a vertex at the centre is never visible.
            if !(mag > 0.0 && mag.is_finite()) {
                continue;
            }
            let u = p.map(|c| c / mag);
            let (mag_sq, mag) = (mag_sq.max(1.0), mag.max(1.0));
            let cos_alpha = dot(u, dir);
            let sin_alpha = norm(cross(u, dir));
            let cos_beta = 1.0 / mag;
            let sin_beta = (mag_sq - 1.0).sqrt() * cos_beta;
            let denom = cos_alpha * cos_beta - sin_alpha * sin_beta;
            if denom <= 0.0 || !denom.is_finite() {
                return None;
            }
            let cand = 1.0 / denom;
            if !cand.is_finite() {
                return None;
            }
            max_mag = max_mag.max(cand);
        }
        let out = dir.map(|d| d * max_mag);
        out.iter().all(|c| c.is_finite()).then_some(out)
    }
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
fn normalize(a: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm(a);
    (n > 0.0 && n.is_finite()).then(|| a.map(|c| c / n))
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: Ellipsoid = Ellipsoid::WGS84;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn gaussian_radius_equator_pole_mid() {
        let b = W.b();
        assert!(close(W.gaussian_radius(0.0), b, 1e-6));
        let pole = W.a * W.a / b;
        assert!(close(W.gaussian_radius(90f64.to_radians()), pole, 1e-6));
        assert!(close(W.gaussian_radius(-90f64.to_radians()), pole, 1e-6));
        // sqrt(M * N) at 45°, computed from the radii of curvature directly.
        let s2 = 0.5;
        let w = (1.0 - W.e2 * s2).sqrt();
        let (m, nu) = (W.a * (1.0 - W.e2) / (w * w * w), W.a / w);
        assert!(close(W.gaussian_radius(45f64.to_radians()), (m * nu).sqrt(), 1e-6));
        assert!(close(W.gaussian_radius(45f64.to_radians()), 6_378_101.0, 1.0));
    }

    #[test]
    fn geodetic_to_ecef_known_points() {
        let p = W.geodetic_to_ecef(0.0, 0.0, 0.0);
        assert!(close(p[0], W.a, 1e-6) && close(p[1], 0.0, 1e-6) && close(p[2], 0.0, 1e-6));
        let p = W.geodetic_to_ecef(90.0, 0.0, 1000.0);
        assert!(close(p[0], 0.0, 1e-6) && close(p[1], W.a + 1000.0, 1e-6) && close(p[2], 0.0, 1e-6));
        let p = W.geodetic_to_ecef(0.0, 90.0, 0.0);
        assert!(close(p[0], 0.0, 1e-6) && close(p[1], 0.0, 1e-6) && close(p[2], W.b(), 1e-6));
        // 45°N 45°E, h = 0 (closed form, evaluated independently in Python).
        let p = W.geodetic_to_ecef(45.0, 45.0, 0.0);
        assert!(close(p[0], 3_194_419.145_060_575, 1e-3));
        assert!(close(p[1], 3_194_419.145_060_575, 1e-3));
        assert!(close(p[2], 4_487_348.408_865_919, 1e-3));
    }

    #[test]
    fn horizon_occlusion_point_patch() {
        let mut verts = Vec::new();
        for i in 0..=4 {
            for j in 0..=4 {
                let (lon, lat) = (10.0 + 0.25 * i as f64, 45.0 + 0.25 * j as f64);
                verts.push(W.geodetic_to_ecef(lon, lat, 500.0 * ((i + j) % 3) as f64));
            }
        }
        let center = W.geodetic_to_ecef(10.5, 45.5, 0.0);
        let p = W.horizon_occlusion_point(&verts, center).unwrap();
        assert!(p.iter().all(|c| c.is_finite()));
        let sc = [center[0] / W.a, center[1] / W.a, center[2] / W.b()];
        assert!(norm(p) >= norm(sc));
        // On the centre ray, and not absurdly far for a ~1° patch.
        assert!(norm(cross(normalize(p).unwrap(), normalize(sc).unwrap())) < 1e-12);
        assert!(norm(p) < 1.01);

        // Flat single-point and empty inputs stay finite.
        let flat = W.horizon_occlusion_point(&[center; 3], center).unwrap();
        assert!(flat.iter().all(|c| c.is_finite()) && close(norm(flat), 1.0, 1e-9));
        let empty = W.horizon_occlusion_point(&[], center).unwrap();
        assert!(empty.iter().all(|c| c.is_finite()));
        assert!(W.horizon_occlusion_point(&[], [0.0; 3]).is_none());
        let zero = W.horizon_occlusion_point(&verts, [0.0; 3]).unwrap();
        assert!(zero.iter().all(|c| c.is_finite()) && norm(zero) >= 1.0);
        // Antipodal vertices cannot be occluded by any finite point → returns None so callers skip culling.
        assert!(
            W.horizon_occlusion_point(&[W.geodetic_to_ecef(-169.5, -45.5, 0.0)], center)
                .is_none()
        );
    }
}
