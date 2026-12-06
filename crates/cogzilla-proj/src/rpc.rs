//! Pure-Rust RPC00B rational polynomial camera model (`#![forbid(unsafe_code)]`)
//! with analytic 2×2 Jacobian, damped Gauss-Newton inverse, and DEM elevation sampling hook.

mod bounds;

use cogzilla_raster::{Affine2D, RpcCoeffs};

/// Validate that all RPC00B coefficients and offsets are finite, all five scales are non-zero,
/// neither denominator polynomial is identically zero, and the nominal tangent affine is invertible.
#[inline]
pub fn rpc_is_valid(rpc: &RpcCoeffs) -> bool {
    rpc.is_valid()
}

/// Compute a 1st-order tangent [`Affine2D`] mapping IFD-0 pixel-corner `(col, row)` -> `(lon, lat)`
/// around `(LONG_OFF, LAT_OFF, HEIGHT_OFF)` for overview GSD estimation.
#[inline]
pub fn rpc_nominal_tangent_affine(rpc: &RpcCoeffs) -> Option<Affine2D> {
    rpc.nominal_tangent_affine()
}

/// Nominal full-resolution ground sample distance `(rx_deg, ry_deg)` in degrees/pixel.
#[inline]
pub fn rpc_nominal_deg_per_px(rpc: &RpcCoeffs) -> Option<(f64, f64)> {
    rpc.nominal_deg_per_px()
}

use crate::zoom::{
    CELL0_CRS84, CELL0_MERC, MAX_Z_CRS84, MAX_Z_MERC, walk_edge_bounds, warped_diagonal_res,
    zoom_range_from_res,
};
use crate::mercator::{ORIGIN_SHIFT, lonlat_deg_to_mercator};

/// Terrain elevation lookup interface for live DEM-assisted orthorectification.
pub trait ElevationSampler {
    /// Sample terrain height in metres at WGS84 `(lon_deg, lat_deg)`.
    /// Returns `None` if outside the DEM domain or nodata (caller falls back to default height).
    fn sample_lonlat(&self, lon_deg: f64, lat_deg: f64) -> Option<f64>;

    /// Optional hint that the DEM has fine spatial detail inside a single coarse grid cell
    /// (e.g. a 16×16 pixel tile cell spanning > 1 DEM pixel), used to tighten steep-relief checks.
    fn may_have_subcell_relief(&self) -> bool {
        false
    }
}

/// Blanket implementation for `Option<T>` or `&dyn ElevationSampler` usage convenience.
impl<T: ElevationSampler + ?Sized> ElevationSampler for &T {
    #[inline]
    fn sample_lonlat(&self, lon_deg: f64, lat_deg: f64) -> Option<f64> {
        (*self).sample_lonlat(lon_deg, lat_deg)
    }

    #[inline]
    fn may_have_subcell_relief(&self) -> bool {
        (*self).may_have_subcell_relief()
    }
}

/// Evaluate the 20-term RPC00B cubic monomial basis at normalized `(l, p, h)`:
/// `[1, L, P, H, LP, LH, PH, L², P², H², PLH, L³, LP², LH², L²P, P³, PH², L²H, P²H, H³]`.
#[inline(always)]
fn eval_rpc00b_basis(l: f64, p: f64, h: f64) -> [f64; 20] {
    let l2 = l * l;
    let p2 = p * p;
    let h2 = h * h;
    [
        1.0,
        l,
        p,
        h,
        l * p,
        l * h,
        p * h,
        l2,
        p2,
        h2,
        p * l * h,
        l2 * l,
        l * p2,
        l * h2,
        l2 * p,
        p2 * p,
        p * h2,
        l2 * h,
        p2 * h,
        h2 * h,
    ]
}

#[inline(always)]
fn eval_rpc00b_with_derivs(l: f64, p: f64, h: f64) -> ([f64; 20], [f64; 20], [f64; 20]) {
    let l2 = l * l;
    let p2 = p * p;
    let h2 = h * h;
    let lp = l * p;
    let lh = l * h;
    let ph = p * h;
    let basis = [
        1.0,
        l,
        p,
        h,
        lp,
        lh,
        ph,
        l2,
        p2,
        h2,
        p * lh,
        l2 * l,
        l * p2,
        l * h2,
        l2 * p,
        p2 * p,
        p * h2,
        l2 * h,
        p2 * h,
        h2 * h,
    ];
    let dl = [
        0.0,
        1.0,
        0.0,
        0.0,
        p,
        h,
        0.0,
        2.0 * l,
        0.0,
        0.0,
        ph,
        3.0 * l2,
        p2,
        h2,
        2.0 * lp,
        0.0,
        0.0,
        2.0 * lh,
        0.0,
        0.0,
    ];
    let dp = [
        0.0,
        0.0,
        1.0,
        0.0,
        l,
        0.0,
        h,
        0.0,
        2.0 * p,
        0.0,
        lh,
        0.0,
        2.0 * lp,
        0.0,
        l2,
        3.0 * p2,
        h2,
        0.0,
        2.0 * ph,
        0.0,
    ];
    (basis, dl, dp)
}

#[inline(always)]
fn dot20(c: &[f64; 20], b: &[f64; 20]) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    for i in (0..20).step_by(4) {
        s0 += c[i] * b[i];
        s1 += c[i + 1] * b[i + 1];
        s2 += c[i + 2] * b[i + 2];
        s3 += c[i + 3] * b[i + 3];
    }
    (s0 + s1) + (s2 + s3)
}

const INVERSE_ITERS: usize = 32;
const MAX_STEP: f64 = 0.5;
const INVERSE_PIXEL_TOL: f64 = 0.01;

/// Pure-Rust RPC00B sensor model wrapping [`RpcCoeffs`].
#[derive(Debug, Clone, PartialEq)]
pub struct RpcModel {
    coeffs: RpcCoeffs,
}

impl RpcModel {
    /// Construct a validated `RpcModel` from `RpcCoeffs`.
    pub fn new(coeffs: RpcCoeffs) -> Option<Self> {
        rpc_is_valid(&coeffs).then_some(Self { coeffs })
    }

    #[inline(always)]
    pub fn coeffs(&self) -> &RpcCoeffs {
        &self.coeffs
    }

    #[inline(always)]
    pub fn default_height(&self) -> f64 {
        self.coeffs.height_off
    }

    #[inline(always)]
    pub fn pixel_is_area(&self) -> bool {
        self.coeffs.pixel_is_area
    }

    /// Normalized sample and line, together with their denominators for the Jacobian.
    #[inline]
    fn ratios(&self, basis: &[f64; 20]) -> Option<[(f64, f64); 2]> {
        let ratio = |num, den: &[f64; 20]| {
            let d = dot20(den, basis);
            // Bound cancellation relative to the terms of the polynomial. A small,
            // resolved denominator can still give a perfectly ordinary quotient.
            let magnitude: f64 = den.iter().zip(basis).map(|(c, b)| (c * b).abs()).sum();
            if d.abs() <= 20.0 * f64::EPSILON * magnitude {
                return None;
            }
            let q = dot20(num, basis) / d;
            (d.is_finite() && q.is_finite()).then_some((q, d))
        };
        Some([
            ratio(&self.coeffs.samp_num_coeff, &self.coeffs.samp_den_coeff)?,
            ratio(&self.coeffs.line_num_coeff, &self.coeffs.line_den_coeff)?,
        ])
    }

    #[inline]
    fn forward_norm(&self, l: f64, p: f64, h: f64) -> Option<(f64, f64)> {
        let [(c, _), (r, _)] = self.ratios(&eval_rpc00b_basis(l, p, h))?;
        Some((c, r))
    }

    fn value_and_jacobian(&self, l: f64, p: f64, h: f64) -> Option<([f64; 2], [f64; 4])> {
        let (t, dl, dp) = eval_rpc00b_with_derivs(l, p, h);
        let [(c, sd), (r, ld)] = self.ratios(&t)?;
        let deriv = |num, den, q: f64, d: f64, dt| (dot20(num, dt) - q * dot20(den, dt)) / d;
        let sc = |dt| deriv(&self.coeffs.samp_num_coeff, &self.coeffs.samp_den_coeff, c, sd, dt);
        let ln = |dt| deriv(&self.coeffs.line_num_coeff, &self.coeffs.line_den_coeff, r, ld, dt);
        Some(([c, r], [sc(&dl), sc(&dp), ln(&dl), ln(&dp)]))
    }

    /// Forward RPC00B projection: WGS84 `(lon_deg, lat_deg, height_m) -> (samp, line)` in IFD-0
    /// RPC pixel coordinates (pixel center `(0, 0)` unless `pixel_is_area` is set).
    #[inline]
    pub fn forward_lonlat_h(&self, lon_deg: f64, lat_deg: f64, height_m: f64) -> (f64, f64) {
        if !lon_deg.is_finite() || !lat_deg.is_finite() || !height_m.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let l = crate::wrap_degrees(lon_deg - self.coeffs.long_off) / self.coeffs.long_scale;
        let p = (lat_deg - self.coeffs.lat_off) / self.coeffs.lat_scale;
        let h = (height_m - self.coeffs.height_off) / self.coeffs.height_scale;
        let Some((cn, rn)) = self.forward_norm(l, p, h) else {
            return (f64::NAN, f64::NAN);
        };
        let samp = cn * self.coeffs.samp_scale + self.coeffs.samp_off;
        let line = rn * self.coeffs.line_scale + self.coeffs.line_off;
        (samp, line)
    }

    /// Forward RPC00B projection converted directly to IFD `k` pixel-center `(u, v)` coordinates
    /// expected by [`crate::CoordPlan`] and `cogzilla-kernel` (`(0.0, 0.0)` = center of IFD pixel `(0, 0)`),
    /// applying exact `0.5 * (1 - 1/scale)` overview half-pixel alignment.
    #[inline]
    pub fn forward_to_ifd_uv(
        &self,
        lon_deg: f64,
        lat_deg: f64,
        height_m: f64,
        scale_x: f64,
        scale_y: f64,
    ) -> (f64, f64) {
        let (samp, line) = self.forward_lonlat_h(lon_deg, lat_deg, height_m);
        if !samp.is_finite() || !line.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let (u0, v0) = if self.coeffs.pixel_is_area {
            (samp - 0.5, line - 0.5)
        } else {
            (samp, line)
        };
        if scale_x == 1.0 && scale_y == 1.0 {
            (u0, v0)
        } else {
            (
                (u0 + 0.5) / scale_x - 0.5,
                (v0 + 0.5) / scale_y - 0.5,
            )
        }
    }

    /// Forward RPC00B projection converted to IFD `k` pixel-corner `(col_f, row_f)` coordinates
    /// expected by `point_batch` (`u = col_f - 0.5`, `v = row_f - 0.5`).
    #[inline]
    pub fn forward_to_ifd_corner(
        &self,
        lon_deg: f64,
        lat_deg: f64,
        height_m: f64,
        scale_x: f64,
        scale_y: f64,
    ) -> (f64, f64) {
        let (u, v) = self.forward_to_ifd_uv(lon_deg, lat_deg, height_m, scale_x, scale_y);
        (u + 0.5, v + 0.5)
    }

    /// Convert pixel-corner coordinates `(col_corner, row_corner)` in `[0..width, 0..height]`
    /// to RPC `(samp, line)` coordinates.
    #[inline]
    pub fn corner_to_rpc_samp_line(&self, col_corner: f64, row_corner: f64) -> (f64, f64) {
        if self.coeffs.pixel_is_area {
            (col_corner, row_corner)
        } else {
            (col_corner - 0.5, row_corner - 0.5)
        }
    }

    /// Inverse RPC00B projection via analytic-Jacobian damped Gauss-Newton:
    /// `(samp, line, height_m) -> (lon_deg, lat_deg)` in WGS84.
    pub fn inverse_pixel_h(&self, samp: f64, line: f64, height_m: f64) -> (f64, f64) {
        if !samp.is_finite() || !line.is_finite() || !height_m.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let c_target = (samp - self.coeffs.samp_off) / self.coeffs.samp_scale;
        let r_target = (line - self.coeffs.line_off) / self.coeffs.line_scale;
        let h = (height_m - self.coeffs.height_off) / self.coeffs.height_scale;

        let mut l = 0.0f64;
        let mut p = 0.0f64;

        for iter in 0..INVERSE_ITERS {
            let Some(([cn, rn], [j00, j01, j10, j11])) = self.value_and_jacobian(l, p, h) else {
                return (f64::NAN, f64::NAN);
            };
            let ec = cn - c_target;
            let er = rn - r_target;
            let err2 = ec * ec + er * er;
            if (ec * self.coeffs.samp_scale).abs() < 1e-9
                && (er * self.coeffs.line_scale).abs() < 1e-9
            {
                break;
            }

            let det = j00 * j11 - j01 * j10;
            let (mut step_l, mut step_p) = if det.is_finite() && det.abs() >= 1e-18 {
                (-(j11 * ec - j01 * er) / det, (j10 * ec - j00 * er) / det)
            } else if iter == 0 {
                // A height-dependent singularity can affect just the initial guess.
                // Take the first step toward the validated HEIGHT_OFF affine seed.
                let Some(affine) = self.coeffs.nominal_tangent_affine() else {
                    return (f64::NAN, f64::NAN);
                };
                let shift = if self.pixel_is_area() { 0.0 } else { 0.5 };
                let (lon, lat) = affine.forward(samp + shift, line + shift);
                (
                    (lon - self.coeffs.long_off) / self.coeffs.long_scale,
                    (lat - self.coeffs.lat_off) / self.coeffs.lat_scale,
                )
            } else {
                return (f64::NAN, f64::NAN);
            };
            if !step_l.is_finite() || !step_p.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            // Limit each step in normalized ground coordinates.
            let max_step = step_l.abs().max(step_p.abs());
            if max_step > MAX_STEP {
                let s = MAX_STEP / max_step;
                step_l *= s;
                step_p *= s;
            }

            let mut accepted = false;
            let mut alpha = 1.0f64;
            for _ in 0..8 {
                let nl = l + alpha * step_l;
                let np = p + alpha * step_p;
                if let Some((ncn, nrn)) = self.forward_norm(nl, np, h) {
                    let nec = ncn - c_target;
                    let ner = nrn - r_target;
                    if nec * nec + ner * ner <= err2 + 1e-24 {
                        l = nl;
                        p = np;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                alpha = 0.25;
                l += alpha * step_l;
                p += alpha * step_p;
            }
            let dl_deg = (alpha * step_l * self.coeffs.long_scale).abs();
            let dp_deg = (alpha * step_p * self.coeffs.lat_scale).abs();
            if dl_deg < 1e-10 && dp_deg < 1e-10 {
                break;
            }
        }

        let lon = crate::wrap_degrees(l * self.coeffs.long_scale + self.coeffs.long_off);
        let lat = p * self.coeffs.lat_scale + self.coeffs.lat_off;
        let (fc, fr) = self.forward_lonlat_h(lon, lat, height_m);
        let px_err = (fc - samp).hypot(fr - line);
        if !px_err.is_finite() || px_err > INVERSE_PIXEL_TOL || lat.abs() > 90.0 {
            return (f64::NAN, f64::NAN);
        }
        (lon, lat)
    }

    /// Estimate TiTiler-compatible `(minzoom, maxzoom)` in `WebMercatorQuad` for this RPC dataset.
    pub fn web_mercator_zoom_range(&self, width: u32, height: u32, height_m: f64) -> (u8, u8) {
        let wf = (width.max(1)) as f64;
        let hf = (height.max(1)) as f64;

        let to_merc = |col_c: f64, row_c: f64| -> Option<(f64, f64)> {
            let (s, l) = self.corner_to_rpc_samp_line(col_c, row_c);
            let (lon, lat) = self.inverse_pixel_h(s, l, height_m);
            if !lon.is_finite() || !lat.is_finite() {
                return None;
            }
            let (mx, my) = lonlat_deg_to_mercator(lon, lat);
            (mx.is_finite() && my.is_finite()).then_some((mx, my))
        };

        let acc = walk_edge_bounds(wf, hf, 16, ORIGIN_SHIFT, to_merc);
        let (res, warp_w, warp_h) = warped_diagonal_res(
            &acc,
            to_merc(0.0, 0.0),
            to_merc(wf, hf),
            wf,
            hf,
            1e-3,
        )
        .unwrap_or_else(|| {
            let (rx_deg, ry_deg) = self.deg_per_px_at_height(height_m).unwrap_or_else(|| {
                let [w, s, e, n] = self.wgs84_bounds(width, height, height_m);
                ((e - w) / wf, (n - s) / hf)
            });
            let lat_rad = self.coeffs.lat_off.clamp(-85.0, 85.0).to_radians();
            let meters_per_deg = (ORIGIN_SHIFT / 180.0) / lat_rad.cos().max(0.05);
            let res = (rx_deg.max(ry_deg) * meters_per_deg).max(1e-3);
            (res, wf, hf)
        });

        zoom_range_from_res(res, warp_w, warp_h, CELL0_MERC, MAX_Z_MERC)
    }

    /// Estimate TiTiler-compatible `(minzoom, maxzoom)` in `WorldCRS84Quad` for this RPC dataset.
    pub fn world_crs84_zoom_range(&self, width: u32, height: u32, height_m: f64) -> (u8, u8) {
        let wf = (width.max(1)) as f64;
        let hf = (height.max(1)) as f64;
        let [w, s, e, n] = self.wgs84_bounds(width, height, height_m);
        let (rx_deg, ry_deg) = self
            .deg_per_px_at_height(height_m)
            .unwrap_or(((e - w) / wf, (n - s) / hf));
        let res = rx_deg.max(ry_deg).max(1e-8);
        let ww = ((e - w) / res + 0.5).floor().max(1.0).min(wf * 4.0);
        let wh = ((n - s) / res + 0.5).floor().max(1.0).min(hf * 4.0);
        zoom_range_from_res(res, ww, wh, CELL0_CRS84, MAX_Z_CRS84)
    }

    fn deg_per_px_at_height(&self, height_m: f64) -> Option<(f64, f64)> {
        let c = &self.coeffs;
        let h = (height_m - c.height_off) / c.height_scale;
        let (_, [a, b, d, e]) = self.value_and_jacobian(0.0, 0.0, h)?;
        let det = a * e - b * d;
        let rx = (e * c.long_scale).hypot(d * c.lat_scale) / (det * c.samp_scale).abs();
        let ry = (b * c.long_scale).hypot(a * c.lat_scale) / (det * c.line_scale).abs();
        (rx.is_finite() && ry.is_finite()).then_some((rx, ry))
    }

    /// Nominal full-resolution ground sample distance `(rx_deg, ry_deg)` in degrees/pixel.
    pub fn nominal_deg_per_px(&self) -> (f64, f64) {
        rpc_nominal_deg_per_px(&self.coeffs).unwrap_or((1e-5, 1e-5))
    }
}

#[cfg(test)]
mod tests;

