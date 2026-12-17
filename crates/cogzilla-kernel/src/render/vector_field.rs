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
    pub const ALL: [Self; 6] = [
        Self::Divergence,
        Self::Vorticity,
        Self::ShearStrain,
        Self::WindPng,
        Self::WindBarbs,
        Self::Quiver,
    ];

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
            _ => Err(format!(
                "invalid uv_frame '{s}' (expected auto, earth, or grid)"
            )),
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
    rotate_uv_grid_to_earth_sin_cos(u, v, grid_convergence_rad.sin_cos())
}

/// [`rotate_uv_grid_to_earth`] from the convergence's `(sin, cos)`.
#[inline]
pub fn rotate_uv_grid_to_earth_sin_cos(u: f32, v: f32, (s, c): (f64, f64)) -> (f32, f32) {
    let (u, v) = (f64::from(u), f64::from(v));
    ((u * c + v * s) as f32, (v * c - u * s) as f32)
}

/// Central inside, one-sided at the ends: the `(lo, hi)` neighbours of index `i` of `n` and the
/// distance between them (`step_m` per index); `None` when `n < 2`.
#[inline]
fn stencil(i: usize, n: usize, step_m: f64) -> Option<(usize, usize, f64)> {
    let (lo, hi) = (i.saturating_sub(1), (i + 1).min(n.checked_sub(1)?));
    (lo != hi).then(|| (lo, hi, (hi - lo) as f64 * step_m))
}

/// Derivative from a stencil and the values at its ends; `NaN` without a stencil or with a
/// non-finite value.
#[inline(always)]
fn deriv(stencil: Option<(usize, usize, f64)>, at: impl Fn(usize) -> f32) -> f64 {
    let Some((lo, hi, den)) = stencil else {
        return f64::NAN;
    };
    let (a, b) = (at(lo), at(hi));
    if a.is_finite() && b.is_finite() {
        (f64::from(b) - f64::from(a)) / den
    } else {
        f64::NAN
    }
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
    assert!(
        u.len() >= n
            && v.len() >= n
            && dx_m.len() >= height
            && dy_m.len() >= height
            && lat_rad_per_row.len() >= height
    );
    // Monomorphise the per-pixel combination so the algorithm is chosen once, not per pixel.
    // Arguments: (du/dx, du/dy, dv/dx, dv/dy, u, v, tan φ / R).
    match alg {
        VectorAlgorithm::Divergence => kinematics(
            u,
            v,
            width,
            height,
            dx_m,
            dy_m,
            lat_rad_per_row,
            |ux, _, _, vy, _, v, m| (ux + vy - v * m) as f32,
        ),
        VectorAlgorithm::Vorticity => kinematics(
            u,
            v,
            width,
            height,
            dx_m,
            dy_m,
            lat_rad_per_row,
            |_, uy, vx, _, u, _, m| (vx - uy + u * m) as f32,
        ),
        // Stretching and shearing deformation with their spherical metric terms.
        VectorAlgorithm::ShearStrain => kinematics(
            u,
            v,
            width,
            height,
            dx_m,
            dy_m,
            lat_rad_per_row,
            |ux, uy, vx, vy, u, v, m| hypot_f32(ux - vy - v * m, vx + uy + u * m),
        ),
        _ => u[..n]
            .iter()
            .zip(&v[..n])
            .map(|(&a, &b)| {
                if a.is_finite() && b.is_finite() {
                    f64::from(a).hypot(f64::from(b)) as f32
                } else {
                    f32::NAN
                }
            })
            .collect(),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn kinematics(
    u: &[f32],
    v: &[f32],
    width: usize,
    height: usize,
    dx_m: &[f64],
    dy_m: &[f64],
    lat_rad_per_row: &[f64],
    combine: impl Fn(f64, f64, f64, f64, f64, f64, f64) -> f32,
) -> Vec<f32> {
    let mut out = vec![f32::NAN; width * height];
    let row = |r: usize| r * width..(r + 1) * width;
    for r in 0..height {
        let metric = lat_rad_per_row[r].tan() / EARTH_RADIUS_M;
        let sy = stencil(r, height, dy_m[r]);
        let (uc, vc) = (&u[row(r)], &v[row(r)]);
        let out = &mut out[row(r)];
        for c in 0..width {
            let (uv, vv) = (f64::from(uc[c]), f64::from(vc[c]));
            if !uv.is_finite() || !vv.is_finite() {
                continue;
            }
            let sx = stencil(c, width, dx_m[r]);
            // Row index grows southwards, so +y (north) is the negated row derivative.
            let (du_dx, du_dy) = (deriv(sx, |j| uc[j]), -deriv(sy, |j| u[j * width + c]));
            let (dv_dx, dv_dy) = (deriv(sx, |j| vc[j]), -deriv(sy, |j| v[j * width + c]));
            out[c] = combine(du_dx, du_dy, dv_dx, dv_dy, uv, vv, metric);
        }
    }
    out
}

/// `x.hypot(y) as f32`, mostly without libm's `hypot`.
///
/// `sqrt(x² + y²)` is within 1.5 ulp of the exact value and `hypot` within 1, so both round to
/// the same `f32` unless the exact value lies within a few `f64` ulps of a midpoint between two
/// `f32`s; those (about one in ten million), and anything outside the comfortably normal range,
/// take `hypot` itself.
#[inline]
fn hypot_f32(x: f64, y: f64) -> f32 {
    // The 29 mantissa bits `f32` drops, and their value at a rounding midpoint.
    const DROPPED: u64 = (1 << 29) - 1;
    const MIDPOINT: u64 = 1 << 28;
    let r = (x * x + y * y).sqrt();
    if r > 1e-30 && r < 1e30 && (r.to_bits() & DROPPED).abs_diff(MIDPOINT) > 16 {
        r as f32
    } else {
        x.hypot(y) as f32
    }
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
pub fn pack_wind_png_rgba(
    u: &[f32],
    v: &[f32],
    min_u: f32,
    max_u: f32,
    min_v: f32,
    max_v: f32,
) -> Vec<u8> {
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
        let lats: Vec<f64> = (0..n)
            .map(|r| (lat0_deg - r as f64 * step_deg).to_radians())
            .collect();
        let step = step_deg.to_radians() * EARTH_RADIUS_M;
        (
            lats.iter().map(|p| step * p.cos()).collect(),
            vec![step; n],
            lats,
        )
    }

    fn field(lats: &[f64], n: usize, f: impl Fn(f64) -> (f64, f64)) -> (Vec<f32>, Vec<f32>) {
        lats.iter()
            .flat_map(|&p| std::iter::repeat_n(f(p), n))
            .map(|(a, b)| (a as f32, b as f32))
            .unzip()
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
        let out = compute_kinematics(
            &u,
            &v,
            3,
            3,
            &[1.0; 3],
            &[1.0; 3],
            &[0.0; 3],
            VectorAlgorithm::Divergence,
        );
        assert!(out[0].is_nan() && out[2].is_nan() && out[4].is_finite());
    }

    #[test]
    fn row_stencils_match_the_per_pixel_derivative() {
        // The per-pixel formulation the row loop replaced.
        #[allow(clippy::too_many_arguments)]
        fn reference(
            u: &[f32],
            v: &[f32],
            w: usize,
            h: usize,
            dx: &[f64],
            dy: &[f64],
            lat: &[f64],
            alg: VectorAlgorithm,
        ) -> Vec<f32> {
            let deriv = |i: usize, n: usize, step: f64, at: &dyn Fn(usize) -> f32| {
                let (lo, hi) = (i.saturating_sub(1), (i + 1).min(n.max(1) - 1));
                let (a, b) = (at(lo), at(hi));
                if n < 2 || !a.is_finite() || !b.is_finite() {
                    f64::NAN
                } else {
                    (f64::from(b) - f64::from(a)) / ((hi - lo) as f64 * step)
                }
            };
            (0..w * h)
                .map(|i| {
                    let (r, c) = (i / w, i % w);
                    let (uc, vc, m) = (
                        f64::from(u[i]),
                        f64::from(v[i]),
                        lat[r].tan() / EARTH_RADIUS_M,
                    );
                    if !uc.is_finite() || !vc.is_finite() {
                        return f32::NAN;
                    }
                    let ddx = |f: &[f32]| deriv(c, w, dx[r], &|j| f[r * w + j]);
                    let ddy = |f: &[f32]| -deriv(r, h, dy[r], &|j| f[j * w + c]);
                    let (ux, uy, vx, vy) = (ddx(u), ddy(u), ddx(v), ddy(v));
                    (match alg {
                        VectorAlgorithm::Divergence => ux + vy - vc * m,
                        VectorAlgorithm::Vorticity => vx - uy + uc * m,
                        _ => (ux - vy - vc * m).hypot(vx + uy + uc * m),
                    }) as f32
                })
                .collect()
        }
        for (w, h) in [(9, 7), (1, 5), (6, 1)] {
            let (dx, dy, lat) = latlon_grid(40.0, 0.3, h);
            let u: Vec<f32> = (0..w * h)
                .map(|i| {
                    if i % 11 == 4 {
                        f32::NAN
                    } else {
                        (i as f32 * 0.7).sin() * 12.0
                    }
                })
                .collect();
            let v: Vec<f32> = (0..w * h)
                .map(|i| {
                    if i % 13 == 6 {
                        f32::INFINITY
                    } else {
                        (i as f32 * 0.3).cos() * 9.0
                    }
                })
                .collect();
            for alg in [
                VectorAlgorithm::Divergence,
                VectorAlgorithm::Vorticity,
                VectorAlgorithm::ShearStrain,
            ] {
                let bits = |x: Vec<f32>| x.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                assert_eq!(
                    bits(compute_kinematics(&u, &v, w, h, &dx, &dy, &lat, alg)),
                    bits(reference(&u, &v, w, h, &dx, &dy, &lat, alg)),
                    "{alg} {w}x{h}"
                );
            }
        }
    }

    #[test]
    fn hypot_f32_rounds_like_libm_hypot() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Random signs, mantissas and exponents over ±2^±64.
            f64::from_bits(
                (state & 0x800f_ffff_ffff_ffff) | ((1023 - 64 + (state >> 52) % 128) << 52),
            )
        };
        let edge = [
            0.0,
            -0.0,
            1e-200,
            1e200,
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::INFINITY,
            f64::NAN,
            3.0,
            4.0,
        ];
        let pairs = (0..1_000_000)
            .map(|_| (next(), next()))
            .chain(edge.iter().flat_map(|&a| edge.map(|b| (a, b))));
        for (x, y) in pairs {
            assert_eq!(
                hypot_f32(x, y).to_bits(),
                (x.hypot(y) as f32).to_bits(),
                "{x} {y}"
            );
        }
        // Near-midpoint results take the exact path: 1 + 2^-24 is halfway between two f32s.
        assert_eq!(hypot_f32(1.0 + f64::EPSILON * 2f64.powi(28), 0.0), 1.0);
    }

    #[test]
    fn polar_stereographic_grid_vector_rotates_to_east() {
        let crs = CrsModel::from_epsg(3413).unwrap();
        let (lon, lat) = (10.0, 70.0);
        let (x, y) = crs.from_lonlat_deg_raw(lon, lat);
        let (xe, ye) = crs.from_lonlat_deg_raw(lon + 1e-4, lat);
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
        let rgba = pack_wind_png_rgba(
            &[-50.0, 0.0, 50.0, f32::NAN],
            &[50.0, 25.0, -60.0, 0.0],
            -50.0,
            50.0,
            -50.0,
            50.0,
        );
        assert_eq!(
            rgba,
            [0, 255, 0, 255, 128, 191, 0, 255, 255, 0, 0, 255, 0, 0, 0, 0]
        );
    }
}
