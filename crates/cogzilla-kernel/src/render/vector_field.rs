//! Two-band `(U, V)` vector-field kernels: grid → earth rotation, spherical kinematics
//! (divergence, vorticity, shear strain), and `wind_png` RGBA packing.

/// Mean Earth radius (IUGG), metres, used by the spherical metric terms.
pub const EARTH_RADIUS_M: f64 = 6_371_008.8;

/// `wind_png` component range when `rescale=` is omitted: ±50 m/s covers almost all
/// tropospheric winds; pass `rescale=umin,umax&rescale=vmin,vmax` for anything else.
pub const DEFAULT_WIND_PNG_RANGE: (f32, f32) = (-50.0, 50.0);

/// A per-pixel derived product of a `(U, V)` vector field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorAlgorithm {
    /// Horizontal divergence `∇·V`, s⁻¹.
    Divergence,
    /// Relative vorticity `k·∇×V`, s⁻¹.
    Vorticity,
    /// Total deformation `sqrt(stretching² + shearing²)`, s⁻¹.
    ShearStrain,
    /// `U` packed into red and `V` into green of an RGBA8 PNG.
    WindPng,
    /// WMO wind barbs on a global pixel lattice, RGBA8.
    WindBarbs,
    /// Quiver arrows on a global pixel lattice, RGBA8.
    Quiver,
}

impl VectorAlgorithm {
    pub const ALL: [Self; 6] =
        [Self::Divergence, Self::Vorticity, Self::ShearStrain, Self::WindPng, Self::WindBarbs, Self::Quiver];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Divergence => "divergence",
            Self::Vorticity => "vorticity",
            Self::ShearStrain => "shear_strain",
            Self::WindPng => "wind_png",
            Self::WindBarbs => "wind_barbs",
            Self::Quiver => "quiver",
        }
    }

    /// Whether the kernel differentiates neighbours (and so wants a one-pixel halo around a tile).
    pub const fn needs_halo(self) -> bool {
        self.is_kinematic()
    }

    /// Divergence, vorticity, or shear strain: a derivative of the field.
    pub const fn is_kinematic(self) -> bool {
        matches!(self, Self::Divergence | Self::Vorticity | Self::ShearStrain)
    }

    /// The glyph a lattice algorithm draws.
    pub const fn glyph(self) -> Option<super::wind_glyph::GlyphKind> {
        match self {
            Self::WindBarbs => Some(super::wind_glyph::GlyphKind::WindBarbs),
            Self::Quiver => Some(super::wind_glyph::GlyphKind::Quiver),
            _ => None,
        }
    }
}

impl std::fmt::Display for VectorAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for VectorAlgorithm {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|a| a.as_str().eq_ignore_ascii_case(s.trim()))
            .ok_or_else(|| format!("unknown vector algorithm '{s}' (expected divergence, vorticity, shear_strain, wind_png, wind_barbs, or quiver)"))
    }
}

/// Which frame the `(U, V)` components are expressed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum UvFrame {
    /// Grid-relative on projected CRSes, earth-relative on geographic ones.
    #[default]
    Auto,
    /// Already true east / north components.
    Earth,
    /// Along the source grid's `+x` / `+y` axes.
    Grid,
}

impl UvFrame {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Earth => "earth",
            Self::Grid => "grid",
        }
    }

    /// Whether components must be rotated by the source grid convergence.
    pub const fn rotates(self, source_is_geographic: bool) -> bool {
        match self {
            Self::Auto => !source_is_geographic,
            Self::Earth => false,
            Self::Grid => true,
        }
    }
}

impl std::fmt::Display for UvFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for UvFrame {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "earth" => Ok(Self::Earth),
            "grid" => Ok(Self::Grid),
            _ => Err(format!("invalid uv_frame '{s}' (expected auto, earth, or grid)")),
        }
    }
}

/// Rotate grid-relative `(u, v)` to true `(east, north)`.
///
/// `grid_convergence_rad` is [`cogzilla_proj::LocalFrame::grid_convergence_rad`]: the clockwise
/// angle from true north to grid `+y`, so grid `+y` points along bearing `γ` and grid `+x` along
/// `γ + 90°`.
#[inline]
pub fn rotate_uv_grid_to_earth(u: f32, v: f32, grid_convergence_rad: f64) -> (f32, f32) {
    let (s, c) = grid_convergence_rad.sin_cos();
    let (u, v) = (f64::from(u), f64::from(v));
    ((u * c + v * s) as f32, (v * c - u * s) as f32)
}

/// Derivative along one axis at index `i` of `n`, reading `at(j)`; central inside, one-sided at
/// the ends, `NaN` if any value read is non-finite or `n < 2`.
#[inline]
fn deriv(i: usize, n: usize, step_m: f64, at: impl Fn(usize) -> f32) -> f64 {
    if n < 2 {
        return f64::NAN;
    }
    let (lo, hi) = (i.saturating_sub(1), (i + 1).min(n - 1));
    let (a, b) = (at(lo), at(hi));
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    (f64::from(b) - f64::from(a)) / ((hi - lo) as f64 * step_m)
}

/// Kinematic scalar of a row-major `width × height` `(u, v)` field (east, north components,
/// row 0 northernmost) on a grid aligned with east / north.
///
/// `dx_m[r]` / `dy_m[r]` are ground pixel spacings and `lat_rad_per_row[r]` the latitude of row
/// `r`. Derivatives are central inside and one-sided on borders; any non-finite neighbour makes
/// the pixel `NaN`. Spherical metric terms (`tan φ / R`) make the results exact on lat/lon and
/// Mercator grids. Non-kinematic algorithms yield the wind speed `|V|`.
#[allow(clippy::too_many_arguments)]
pub fn compute_kinematics(
    u: &[f32],
    v: &[f32],
    width: usize,
    height: usize,
    dx_m: &[f64],
    dy_m: &[f64],
    lat_rad_per_row: &[f64],
    alg: VectorAlgorithm,
) -> Vec<f32> {
    let n = width * height;
    assert!(u.len() >= n && v.len() >= n && dx_m.len() >= height && dy_m.len() >= height && lat_rad_per_row.len() >= height);
    let mut out = vec![f32::NAN; n];
    for r in 0..height {
        let metric = lat_rad_per_row[r].tan() / EARTH_RADIUS_M;
        for c in 0..width {
            let i = r * width + c;
            let (uc, vc) = (f64::from(u[i]), f64::from(v[i]));
            if !uc.is_finite() || !vc.is_finite() {
                continue;
            }
            if !alg.is_kinematic() {
                out[i] = uc.hypot(vc) as f32;
                continue;
            }
            let ddx = |f: &[f32]| deriv(c, width, dx_m[r], |j| f[r * width + j]);
            // Row index grows southwards, so +y (north) is the negated row derivative.
            let ddy = |f: &[f32]| -deriv(r, height, dy_m[r], |j| f[j * width + c]);
            let (du_dx, du_dy, dv_dx, dv_dy) = (ddx(u), ddy(u), ddx(v), ddy(v));
            let val = match alg {
                VectorAlgorithm::Divergence => du_dx + dv_dy - vc * metric,
                VectorAlgorithm::Vorticity => dv_dx - du_dy + uc * metric,
                // Stretching and shearing deformation with their spherical metric terms.
                VectorAlgorithm::ShearStrain => {
                    (du_dx - dv_dy - vc * metric).hypot(dv_dx + du_dy + uc * metric)
                }
                _ => unreachable!(),
            };
            out[i] = val as f32;
        }
    }
    out
}

#[inline]
fn quantize(x: f32, min: f32, max: f32) -> u8 {
    let span = max - min;
    if span.abs() <= f32::EPSILON {
        return 0;
    }
    ((x - min) / span * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Pack `(u, v)` into RGBA8: `u` → R and `v` → G linearly over their ranges (clamped), B = 0,
/// A = 255; a pixel with a non-finite component is `[0, 0, 0, 0]`.
pub fn pack_wind_png_rgba(u: &[f32], v: &[f32], min_u: f32, max_u: f32, min_v: f32, max_v: f32) -> Vec<u8> {
    u.iter()
        .zip(v)
        .flat_map(|(&a, &b)| {
            if a.is_finite() && b.is_finite() {
                [quantize(a, min_u, max_u), quantize(b, min_v, max_v), 0, 255]
            } else {
                [0; 4]
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_proj::CrsModel;

    const OMEGA: f64 = 7.292_115e-5;

    /// A lat/lon grid of `n × n` cells of `step_deg` with its top row at `lat0_deg`.
    fn latlon_grid(lat0_deg: f64, step_deg: f64, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let lats: Vec<f64> = (0..n).map(|r| (lat0_deg - r as f64 * step_deg).to_radians()).collect();
        let step = step_deg.to_radians() * EARTH_RADIUS_M;
        (lats.iter().map(|p| step * p.cos()).collect(), vec![step; n], lats)
    }

    fn field(lats: &[f64], n: usize, f: impl Fn(f64) -> (f64, f64)) -> (Vec<f32>, Vec<f32>) {
        lats.iter().flat_map(|&p| std::iter::repeat_n(f(p), n)).map(|(a, b)| (a as f32, b as f32)).unzip()
    }

    #[test]
    fn solid_body_rotation_has_vorticity_two_omega_sin_phi_and_no_divergence() {
        let n = 16;
        let (dx, dy, lats) = latlon_grid(50.0, 0.25, n);
        let (u, v) = field(&lats, n, |p| (OMEGA * EARTH_RADIUS_M * p.cos(), 0.0));
        let vort = compute_kinematics(&u, &v, n, n, &dx, &dy, &lats, VectorAlgorithm::Vorticity);
        let div = compute_kinematics(&u, &v, n, n, &dx, &dy, &lats, VectorAlgorithm::Divergence);
        for r in 1..n - 1 {
            let want = 2.0 * OMEGA * lats[r].sin();
            for c in 0..n {
                let got = f64::from(vort[r * n + c]);
                assert!((got - want).abs() < 1e-4 * want, "row {r}: {got} vs {want}");
                assert!(f64::from(div[r * n + c]).abs() < 1e-4 * want);
            }
        }
    }

    #[test]
    fn constant_meridional_wind_diverges_by_minus_v_tan_phi_over_r() {
        let (n, v0) = (8, 10.0);
        let (dx, dy, lats) = latlon_grid(60.0, 0.5, n);
        let (u, v) = field(&lats, n, |_| (0.0, v0));
        let div = compute_kinematics(&u, &v, n, n, &dx, &dy, &lats, VectorAlgorithm::Divergence);
        for (i, &d) in div.iter().enumerate() {
            let want = -v0 * lats[i / n].tan() / EARTH_RADIUS_M;
            assert!((f64::from(d) - want).abs() < 1e-4 * want.abs());
        }
    }

    #[test]
    fn non_finite_neighbour_poisons_stencil() {
        let mut u = vec![1.0f32; 9];
        u[1] = f32::NAN;
        let v = vec![0.0f32; 9];
        let out = compute_kinematics(&u, &v, 3, 3, &[1.0; 3], &[1.0; 3], &[0.0; 3], VectorAlgorithm::Divergence);
        assert!(out[0].is_nan() && out[2].is_nan() && out[4].is_finite());
    }

    #[test]
    fn polar_stereographic_grid_vector_rotates_to_east() {
        let crs = CrsModel::from_epsg(3413).unwrap();
        let (lon, lat) = (10.0, 70.0);
        let (x, y) = crs.from_lonlat_deg(lon, lat);
        let (xe, ye) = crs.from_lonlat_deg(lon + 1e-4, lat);
        let len = (xe - x).hypot(ye - y);
        // A unit east wind expressed along the grid axes.
        let (gu, gv) = (((xe - x) / len) as f32, ((ye - y) / len) as f32);
        let frame = crs.local_frame(x, y).unwrap();
        assert!(frame.grid_convergence_rad.abs() > 0.5);
        let (e, nth) = rotate_uv_grid_to_earth(gu, gv, frame.grid_convergence_rad);
        assert!((e - 1.0).abs() < 1e-5 && nth.abs() < 1e-5, "({e}, {nth})");
    }

    #[test]
    fn wind_png_quantizes_and_masks() {
        let rgba = pack_wind_png_rgba(&[-50.0, 0.0, 50.0, f32::NAN], &[50.0, 25.0, -60.0, 0.0], -50.0, 50.0, -50.0, 50.0);
        assert_eq!(rgba, [0, 255, 0, 255, 128, 191, 0, 255, 255, 0, 0, 255, 0, 0, 0, 0]);
    }
}
